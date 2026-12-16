"""Population depth HD(t e_i, P), i = 1, 2, 3, on a grid of t (Section 4.1).

Used for the dashed curves of Figure 2 (left), for Figure 2 (middle) and for Table 2.
Output: output/population_hd.csv, with columns direction (i), t, HD_pop = HD(t e_i, P)
and y_pop = log(1 / HD_pop) / t.
Usage: python sim_population.py   (about 10 min with 4 processes)
"""
import os
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sim_common import population_hd

T_GRID = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def hd_on_axis(task):
    i, t = task
    z = np.zeros(3)
    z[i] = t
    return i + 1, t, population_hd(z)


if __name__ == "__main__":
    tasks = [(i, t) for i in range(3) for t in T_GRID]
    with Pool(4) as pool:
        rows = pool.map(hd_on_axis, tasks)
    df = pd.DataFrame(rows, columns=["direction", "t", "HD_pop"])
    df["y_pop"] = np.log(1 / df.HD_pop) / df.t
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "population_hd.csv"), index=False)
    print(df.to_string(index=False))
