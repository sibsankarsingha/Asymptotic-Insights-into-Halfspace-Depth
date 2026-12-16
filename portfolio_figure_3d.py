"""Figure 3 (portfolio illustration with three assets, Section 4.2), computed with the data-depth package.

For t > 0, HD(t*1, P_n) is the smallest fraction of days on which a fully invested portfolio
w = (w1, w2, 1 - w1 - w2) loses at least t, and the minimising halfspace
{y : <u, y> >= <u, t*1>} gives the best portfolio w = u / sum(u). This holds whenever
HD(t*1, P_n) < HD(0, P_n) (Section 4.2), which is verified below.

Both the depth and the minimising direction u are computed with data-depth:
    depth_approximation(t*1, L, "halfspace", solver="neldermead", NRandom=20000, option=2)

Data: daily value-weighted returns of the NoDur, HiTec and Telcm industry portfolios, Kenneth R.
French Data Library (data/10_Industry_Portfolios_Daily.csv). Losses are L = -returns, in the unit
of the data file (percent of the portfolio's value): t = 2 is a daily loss of 2% of the value.

Outputs: figures/portfolio3_weights.pdf (left panel),
         figures/portfolio3_tails.pdf   (right panel).
Run from this folder: python portfolio_figure_3d.py   (about 2 minutes).
Environment: data-depth 1.1.2.6, numpy 1.26.4, pandas 2.1.4, matplotlib 3.8.0.
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from depth.model.multivariate import depth_approximation

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "10_Industry_Portfolios_Daily.csv")
FIG = os.path.join(HERE, "figures")
NAMES = ["NoDur", "HiTec", "Telcm"]
T0 = 2.0                                       # threshold of the left panel
TS = np.round(np.arange(0.5, 8.001, 0.25), 2)  # thresholds of the right panel
K_MIN = 30                                     # show a curve only where >= 30 days exceed t
NRANDOM, NRANDOM_BOOT = 20000, 500             # Nelder-Mead random starts (curve, bootstrap)
B_BOOT, SEED = 100, 20261208                   # year-block bootstrap
T_REPORT = [1.0, 2.0, 3.0, 4.0]                # thresholds at which the best portfolio is printed
COL = {"best": "C0", "NoDur": "C1", "HiTec": "C2", "eq": "C3", "Telcm": "C4", "pair": "0.25"}


def load(path):
    """Value-weighted daily returns from the French data file, indexed by date."""
    lines = open(path).read().splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith(",NoDur"))
    e = next(i for i, l in enumerate(lines) if "Equal Weighted" in l)
    rows = [l.split(",") for l in lines[h + 1:e] if l.strip()]
    df = pd.DataFrame([[float(x) for x in r[1:]] for r in rows],
                      columns=[c.strip() for c in lines[h].split(",")[1:]],
                      index=pd.to_datetime([r[0].strip() for r in rows], format="%Y%m%d"))
    return df.replace([-99.99, -999.0], np.nan).dropna()


def hd_diagonal(X, ts, nrandom=NRANDOM):
    """HD(t*1, P_n) for t in ts, and the best portfolio w = u / sum(u) from the minimising direction u."""
    Z = np.outer(ts, np.ones(X.shape[1]))
    d, u = depth_approximation(Z, np.ascontiguousarray(X), "halfspace", solver="neldermead",
                               NRandom=nrandom, option=2)
    return d, u / u.sum(axis=1, keepdims=True)


df = load(DATA)
L = -df[NAMES].values
n = len(L)
years = df.index.year.values
print(f"n = {n} days, {df.index[0].date()} to {df.index[-1].date()}")

# ---------------------------------------------------------------- 1. HD along the diagonal
t_start = time.time()
hd_t, w_t = hd_diagonal(L, TS)
k_best = np.rint(hd_t * n).astype(int)                 # n * HD(t1, P_n), in days
curves = {a: np.array([(L[:, i] >= t).sum() for t in TS]) for i, a in enumerate(NAMES)}
curves["eq"] = np.array([(L.mean(axis=1) >= t).sum() for t in TS])
curves["best"] = k_best
keep = {k: v >= K_MIN for k, v in curves.items()}
# the portfolio given by the direction loses at least t on exactly n * HD(t1, P_n) days
k_w = np.array([(L @ w >= t).sum() for w, t in zip(w_t, TS)])
assert np.all(k_w[keep["best"]] == k_best[keep["best"]])
# condition HD(t1, P_n) < HD(0, P_n) of Section 4.2
hd0 = depth_approximation(np.zeros((1, 3)), np.ascontiguousarray(L), "halfspace", solver="neldermead",
                          NRandom=NRANDOM, option=1)[0]
assert hd_t[keep["best"]].max() < hd0
print(f"HD(0, P_n) = {hd0:.4f}; largest HD(t1, P_n) on the curve = {hd_t[keep['best']].max():.4f}")
print(f"HD(t1, P_n) at {len(TS)} thresholds: {time.time() - t_start:.1f} s")

j0 = int(np.flatnonzero(TS == T0)[0])
w0, k0 = w_t[j0], k_best[j0]
k_eq = curves["eq"][j0]
k_single = [curves[a][j0] for a in NAMES]
d_pair, w_pair = hd_diagonal(L[:, :2], [T0])           # best portfolio of NoDur and HiTec only
k_pair, lam_pair = int(round(d_pair[0] * n)), w_pair[0, 0]
print(f"\nt = {T0}: HD(t1, P_n) = {k0}/{n} = {100 * k0 / n:.2f}% of days; best portfolio "
      f"(NoDur, HiTec, Telcm) = {np.round(w0, 3)}")
print(f"  equal weights: {k_eq} days ({100 * k_eq / n:.2f}%);  alone: "
      + ", ".join(f"{a} {k} ({100 * k / n:.2f}%)" for a, k in zip(NAMES, k_single)))
print(f"  NoDur and HiTec only: HD((t,t), P_n) = {k_pair} days ({100 * k_pair / n:.2f}%), "
      f"weight {lam_pair:.3f} on NoDur")
print("best portfolio at other thresholds:")
for t in T_REPORT:
    j = int(np.flatnonzero(TS == t)[0])
    print(f"  t = {t:g}: {np.round(w_t[j], 3)}  ({k_best[j]} days)")

print("\nlog-log slope of the fraction of days with loss >= t, for t >= 2 (where >= 30 days exceed t):")
for k, v in curves.items():
    m = keep[k] & (TS >= 2)
    s = np.polyfit(np.log(TS[m]), np.log(v[m] / n), 1)[0]
    print(f"  {k:6s} slope {s:.2f}  (t from 2 to {TS[m].max():g})")
m = keep["best"] & (TS >= 2)
r = curves["eq"][m] / curves["best"][m]
print(f"equal weights / best portfolio, t >= 2: {r.min():.2f} to {r.max():.2f}")

# ---------------------------------------------------------------- 2. year-block bootstrap
# Calendar years are resampled with replacement and HD(t1, .) is recomputed on each resample.
t_start = time.time()
Tb = TS[keep["best"]]
blocks = [np.flatnonzero(years == y) for y in np.unique(years)]
rng = np.random.default_rng(SEED)
HDb = np.empty((B_BOOT, len(Tb)))
for b in range(B_BOOT):
    idx = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
    HDb[b] = hd_diagonal(L[idx], Tb, NRANDOM_BOOT)[0]
lo, hi = np.percentile(HDb, [5, 95], axis=0)
print(f"\nbootstrap ({B_BOOT} resamples of the {len(blocks)} years): {time.time() - t_start:.0f} s")

# ---------------------------------------------------------------- 3. figures
plt.rcParams.update({"font.size": 12})
os.makedirs(FIG, exist_ok=True)

# Left panel: for each portfolio (w1, w2), the fraction of days on which it loses at least T0.
# This is only evaluated on a grid to draw the picture; the star is the portfolio found above.
x = np.arange(-0.35, 1.40001, 0.005)
y = np.arange(-0.65, 1.10001, 0.005)
X, Y = np.meshgrid(x, y)
W = np.column_stack([X.ravel(), Y.ravel(), 1 - X.ravel() - Y.ravel()]).astype(np.float32)
L32 = L.astype(np.float32)
F = np.concatenate([(L32 @ W[c:c + 4000].T >= T0).sum(0) for c in range(0, len(W), 4000)])
F = 100 * F.reshape(X.shape) / n
lev = [1.4, 1.6, 1.8, 2, 2.5, 3, 4, 5, 6, 8, 10]
cmap = plt.get_cmap("Greys")
cmap = cmap.from_list("g", cmap(np.linspace(0.04, 0.62, 256)))
fig, ax = plt.subplots(figsize=(5.6, 5), constrained_layout=True)
cf = ax.contourf(X, Y, F, levels=lev, cmap=cmap, norm=BoundaryNorm(lev, cmap.N))
cs = ax.contour(X, Y, F, levels=[1.6, 2, 3, 5], colors="0.35", linewidths=0.7)
ax.clabel(cs, fmt=lambda v: f"{v:g}%", fontsize=8.5, inline_spacing=2)
cbar = fig.colorbar(cf, ax=ax, shrink=0.82, ticks=[1.4, 2, 3, 5, 10])
cbar.ax.set_yticklabels(["1.4", "2", "3", "5", "10"])
cbar.set_label(rf"% of days with loss $\geq {T0:g}$")
ax.plot([1, 0, 0, 1], [0, 1, 0, 0], color="0.2", lw=0.8, ls="--")     # no short positions
ax.plot([1.6, -0.6], [-0.6, 1.6], color=COL["pair"], lw=0.8, ls=":")  # weight 0 on Telcm
for a, (px, py), off in [("NoDur", (1, 0), (0.05, 0.05)), ("HiTec", (0, 1), (-0.33, -0.17)),
                         ("Telcm", (0, 0), (-0.33, -0.17))]:
    ax.plot(px, py, "s", color=COL[a], ms=7, mec="k", mew=0.6, zorder=5)
    ax.text(px + off[0], py + off[1], f"{a} alone\n{k_single[NAMES.index(a)]:,} days", fontsize=8.5)
ax.plot(1 / 3, 1 / 3, "o", color=COL["eq"], ms=8, mec="k", mew=0.6, zorder=5,
        label=f"1/3 each: {k_eq} days ({100 * k_eq / n:.1f}%)")
ax.plot(lam_pair, 1 - lam_pair, "D", color=COL["pair"], ms=6.5, mec="k", mew=0.6, zorder=5,
        label=f"best NoDur/HiTec: {k_pair} days ({100 * k_pair / n:.1f}%)")
ax.plot(w0[0], w0[1], "*", color=COL["best"], ms=15, mec="k", mew=0.6, zorder=6,
        label=f"best (HD): {k0} days ({100 * k0 / n:.1f}%)")
ax.set_xlim(x[0], x[-1])
ax.set_ylim(y[0], y[-1])
ax.set_aspect("equal")
ax.set_xlabel("weight on NoDur")
ax.set_ylabel("weight on HiTec")
ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
fig.savefig(os.path.join(FIG, "portfolio3_weights.pdf"))

# Right panel: fraction of days with loss >= t, on log-log axes.
fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
ax.fill_between(Tb, lo, hi, color=COL["best"], alpha=0.25, lw=0)
lab = {"NoDur": "NoDur alone", "HiTec": "HiTec alone", "Telcm": "Telcm alone", "eq": "1/3 each",
       "best": r"best mix $=HD(t\mathbf{1},\mathbb{P}_n)$"}
sty = {"NoDur": "--", "HiTec": "-.", "Telcm": (0, (5, 1.5, 1, 1.5, 1, 1.5)), "eq": ":", "best": "-"}
for k in ["HiTec", "Telcm", "NoDur", "eq", "best"]:
    m = keep[k]
    ax.plot(TS[m], curves[k][m] / n, ls=sty[k], color=COL[k], lw=2.2 if k == "best" else 1.6,
            label=lab[k])
tt = np.array([3.0, 6.0])
ax.plot(tt, 0.12 * (tt / 3.0) ** -3, color="0.3", lw=1)
ax.text(4.4, 0.06, "slope $-3$", fontsize=10, color="0.3")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([0.5, 1, 2, 4, 8])
ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
ax.set_xlabel(r"threshold $t$ (daily loss)")
ax.set_ylabel(r"fraction of days with loss $\geq t$")
ax.legend(fontsize=9.5, loc="lower left")
fig.savefig(os.path.join(FIG, "portfolio3_tails.pdf"))
print("figures written to", os.path.abspath(FIG))

