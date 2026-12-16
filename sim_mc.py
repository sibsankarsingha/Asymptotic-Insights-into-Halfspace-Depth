"""Monte Carlo simulation for Figure 2 (left), Section 4.1.

In each replication, a sample of fixed size N = 10^5 is drawn from the model of
sim_common.py, and the empirical depth HD(t e_i, P_N) is computed along e_1, e_2 and
e_3 on the grid t = 1.0, 1.1, 1.2, ..., with the data-depth package (Nelder-Mead
solver, NRandom = 1000).

The range of t is read from the sample, as in Proposition 3.9: t is admissible if the
halfspace attaining the empirical depth contains at least K = 30 sample points, that
is, N HD(t e_i, P_N) >= K. The admissible values of t form an interval (the depth
regions are convex), so the computation along e_i stops at the first t that is not
admissible.

Output: output/mc_hd.npz, with t (the grid), N, K and HD[r, j, i] = HD(t_j e_i, P_N)
in replication r (NaN beyond the first non-admissible t).
Usage: python sim_mc.py [R] [workers]   (defaults: R = 100, workers = 4;
about 1 hour in total with the defaults)
"""
import os
import sys
import numpy as np
from multiprocessing import Pool
from depth.model.multivariate import depth_approximation
from sim_common import sample_X

N = 10 ** 5                                       # sample size
K = 30                                            # minimal number of points in the halfspace
T_GRID = np.round(np.arange(1.0, 10.0001, 0.1), 1)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def one_replication(seed):
    X = sample_X(N, np.random.default_rng(seed))
    hd = np.full((len(T_GRID), 3), np.nan)
    for i in range(3):
        for j, t in enumerate(T_GRID):
            z = np.zeros(3)
            z[i] = t
            hd[j, i] = depth_approximation(z, X, "halfspace", solver="neldermead",
                                           NRandom=1000, option=1)[0]
            if np.rint(N * hd[j, i]) < K:         # first t outside the admissible range
                break
    return hd


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    seeds = np.random.SeedSequence(20260401).spawn(R)    # one seed per replication
    HD = []
    with Pool(workers) as pool:
        for r, hd in enumerate(pool.imap(one_replication, seeds)):
            HD.append(hd)
            print(f"replication {r + 1}/{R} done", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "mc_hd.npz"), HD=np.array(HD), t=T_GRID, N=N, K=K)
