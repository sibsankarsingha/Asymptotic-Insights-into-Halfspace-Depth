# Code for "From Depth to Tails: Asymptotic Insights into Halfspace Depth"

This folder contains the code for Figures 1, 2 and 3 and Table 2 of the paper.
Run all scripts from this folder. Figures are written to `figures/`, which contains
the figures of the paper as produced by these scripts.

## Software

- Python 3.11.7 with numpy 1.26.4, scipy 1.11.4, pandas 2.1.4, matplotlib 3.8.0 and
  data-depth 1.1.2.6 (listed in `requirements.txt`; the depth functions are imported from
  `depth.model.multivariate`). To install them in a virtual environment:

  ```
  python3.11 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

  Then run a script with, e.g., `python sim_figure_paper.py`.
- R 4.6.1 with the package TukeyRegion 0.1.6.3. TukeyRegion has been archived on CRAN;
  installation instructions are at the top of `tukey_contours.R`.

## Scripts

| Script | Paper | What it does | Time |
|---|---|---|---|
| `tukey_contours.R` | Figure 1 | Empirical and population Tukey depth regions for n = 1000 points from N(0, diag(1, 100)). Run with `Rscript tukey_contours.R`. | 2 s |
| `sim_common.py` | Figure 2, Table 2 | Module imported by the scripts below: simulation model X = AY of Section 4.1 and its population halfspace depth. | - |
| `sim_population.py` | Figure 2, Table 2 | Population depth HD(t e_i, P) on a grid of t; writes `output/population_hd.csv`. | 10 min (4 processes) |
| `sim_mc.py` | Figure 2 (left) | 100 samples of size N = 1e5; empirical depth HD(t e_i, P_N) for t = 1, 1.1, 1.2, ..., as long as N HD(t e_i, P_N) >= 30 (Proposition 3.9); writes `output/mc_hd.npz`. Optional arguments: number of samples and of processes (default 100 and 4). | 1 hour (4 processes) |
| `sim_figure_paper.py` | Figure 2 (left, middle), Table 2 | Reads the two files above; writes `simulated_HDrate_MC.pdf`, `simulated_HDrate_population.pdf` and `output/admissible_tn.csv`. | seconds |
| `sim_qqplot.py` | Figure 2 (right) | QQ-plot of the coordinates of X against the standard Laplace quantiles, for the first sample of `sim_mc.py`; writes `simulated_QQplot.pdf`. | seconds |
| `portfolio_figure_3d.py` | Figure 3 | Portfolio illustration of Section 4.2 (NoDur, HiTec, Telcm): HD(t1, P_n) and the best portfolio, with a year-block bootstrap band; writes `portfolio3_weights.pdf` and `portfolio3_tails.pdf`. | 2 min |

Order: `sim_population.py` and `sim_mc.py` (in any order) before `sim_figure_paper.py`.
The outputs of these two scripts are included in `output/`, so that `sim_figure_paper.py`
can be run directly.

All random seeds are fixed, so the outputs can be reproduced exactly.

Folders: `data/` (input data), `output/` (saved results of the simulations),
`figures/` (figures of the paper).

## Data

`data/10_Industry_Portfolios_Daily.csv`: Kenneth R. French Data Library,
"10 Industry Portfolios [Daily]" (built from the CRSP 202609 database), downloaded on
2 December 2026 from
<https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_daily_CSV.zip>.
The value-weighted returns from 1 July 1926 to 30 September 2026 (26,338 days) are used.
