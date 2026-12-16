"""Figure 2 (right panel): QQ-plot of the marginals against the standard Laplace distribution.

One sample of size N = 10^5 is drawn from the model of sim_common.py (the sample of the
first replication of sim_mc.py). Each sorted marginal X_i = <X, e_i>, i = 1, 2, 3, is
plotted against the quantiles F^{-1}((j - 0.5) / N), j = 1, ..., N, of the standard
Laplace distribution (density exp(-|x|) / 2).

Output: figures/simulated_QQplot.pdf
Usage: python sim_qqplot.py   (a few seconds)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sim_common import sample_X

N = 10 ** 5
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
COL = ["C0", "C1", "C2"]
plt.rcParams.update({"font.size": 12})

seed = np.random.SeedSequence(20260401).spawn(1)[0]   # seed of replication 1 of sim_mc.py
X = sample_X(N, np.random.default_rng(seed))
q = stats.laplace.ppf((np.arange(1, N + 1) - 0.5) / N)  # standard Laplace quantiles

fig, ax = plt.subplots(figsize=(5, 5.4), constrained_layout=True)
for i in range(3):
    ax.scatter(q, np.sort(X[:, i]), s=1, color=COL[i], rasterized=True,
               label=rf"$X_{i + 1}=\langle {{\bf X}},e_{i + 1}\rangle$")
ax.plot([q[0], q[-1]], [q[0], q[-1]], color="k", lw=0.5, label="$y=x$")
ax.set_xlabel("standard Laplace quantiles")
ax.set_ylabel("sample quantiles of $X_i$")
ax.legend(markerscale=6)
os.makedirs(FIG, exist_ok=True)
fig.savefig(os.path.join(FIG, "simulated_QQplot.pdf"), dpi=300)
