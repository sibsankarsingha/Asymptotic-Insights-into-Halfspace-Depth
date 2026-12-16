"""Figure 2 (left and middle panels) and Table 2 of the paper (Section 4.1).

Reads output/mc_hd.npz (sim_mc.py) and output/population_hd.csv (sim_population.py).
Writes figures/simulated_HDrate_MC.pdf          (Figure 2, left),
       figures/simulated_HDrate_population.pdf  (Figure 2, middle),
       output/admissible_tn.csv                 (Table 2, also printed).

Left: y = log(1 / HD(t e_i, P_N)) / t for a sample of fixed size N, at the admissible
t (N HD(t e_i, P_N) >= K, Proposition 3.9): median and 5%-95% band over the replications
in which t is admissible, shown where t is admissible in at least 90% of the replications;
dashed: population value log(1 / HD(t e_i, P)) / t.
Middle: population value on a longer range of t.
Table 2: largest t with HD(t e_i, P) > gamma_n, by log-linear interpolation of the
population depth on the grid of t.
Usage: python sim_figure_paper.py   (a few seconds)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
FIG = os.path.join(HERE, "figures")
SHARE = 0.9                 # show t if it is admissible in at least SHARE of the replications
COL = ["C0", "C1", "C2"]
plt.rcParams.update({"font.size": 12})
os.makedirs(FIG, exist_ok=True)

mc = np.load(os.path.join(OUT, "mc_hd.npz"))
HD, T, N, K = mc["HD"], mc["t"], int(mc["N"]), int(mc["K"])
admissible = np.rint(N * HD) >= K          # N HD = number of points in the minimising halfspace
pop = pd.read_csv(os.path.join(OUT, "population_hd.csv"))
pop = pop[pop.HD_pop > 1e-30]              # smaller values are below the integration accuracy

# ---- Figure 2, left
with np.errstate(divide="ignore", invalid="ignore"):
    y = np.log(1 / HD) / T[None, :, None]
y[~admissible] = np.nan

fig, ax = plt.subplots(figsize=(5, 5.4), constrained_layout=True)
for i in range(3):
    keep = admissible[:, :, i].mean(0) >= SHARE
    med = np.nanmedian(y[:, keep, i], 0)
    lo, hi = np.nanpercentile(y[:, keep, i], [5, 95], 0)
    ax.plot(T[keep], med, color=COL[i], label=rf"$x=e_{i + 1}$")
    ax.fill_between(T[keep], lo, hi, color=COL[i], alpha=0.25, lw=0)
    p = pop[(pop.direction == i + 1) & (pop.t <= T[keep].max() + 0.5)]
    ax.plot(p.t, p.y_pop, "--", color=COL[i], lw=1.2)
    t_hat = np.array([T[a].max() for a in admissible[:, :, i]])   # end of the admissible range
    print(f"e{i + 1}: t shown in [{T[keep].min():.1f}, {T[keep].max():.1f}]; largest admissible t: "
          f"median {np.median(t_hat):.1f}, range [{t_hat.min():.1f}, {t_hat.max():.1f}]")
ax.plot([], [], "k--", lw=1.2, label="population")
ax.set_xlabel(r"$t_n$")
ax.set_ylabel(r"$\frac{1}{t_n}\log(HD(t_n x,\mathbb{P}_N)^{-1})$")
ax.legend()
fig.savefig(os.path.join(FIG, "simulated_HDrate_MC.pdf"))

# ---- Figure 2, middle
fig, ax = plt.subplots(figsize=(5, 5.4), constrained_layout=True)
for i in range(3):
    p = pop[pop.direction == i + 1]
    ax.plot(p.t, p.y_pop, "o-", color=COL[i], ms=3, label=rf"$x=e_{i + 1}$")
ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$\frac{1}{t}\log(HD(t x,\mathbb{P})^{-1})$")
ax.legend()
fig.savefig(os.path.join(FIG, "simulated_HDrate_population.pdf"))

# ---- Table 2
def t_max(i, gamma):
    """Largest t with HD(t e_i, P) > gamma (HD decreases in t)."""
    p = pop[pop.direction == i + 1].sort_values("t")
    return np.interp(np.log(gamma), np.log(p.HD_pop.values[::-1]), p.t.values[::-1])

GAMMAS = {"n^-1/2": lambda n: n ** -0.5,
          "n^-0.8": lambda n: n ** -0.8,
          "(log n)^2/n": lambda n: np.log(n) ** 2 / n}
rows = []
for n in [1e4, 1e5, 1e6, 1e8]:
    row = {"n": f"{n:.0e}"}
    for name, gamma in GAMMAS.items():
        for i in range(3):
            row[f"{name} e{i + 1}"] = round(t_max(i, gamma(n)), 1)
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT, "admissible_tn.csv"), index=False)
print("\nTable 2: largest t with HD(t e_i, P) > gamma_n")
print(table.to_string(index=False))
