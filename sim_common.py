"""Simulation model of Section 4.1 and its population halfspace depth.

Model: X = A Y, where Y = (Y1, Y2, Y3) has independent components
Y1 ~ N(0, 1), Y2 ~ Laplace(0, 1) and Y3 ~ Student t with 3 degrees of freedom,
and A is the rotation matrix given in Section 4.1.

Population depth: for a unit vector h, <h, X> = b1 Y1 + b2 Y2 + b3 Y3 with
b = A^T h, and HD(z, P) is the minimum over h of P(<h, X> >= <h, z>).
This probability is exact for b1 Y1 + b2 Y2 (normal-Laplace distribution) and
is integrated numerically over Y3. The minimum over h is found by a grid search
on the unit sphere, refined by Nelder-Mead.
"""
import numpy as np
from scipy import integrate, optimize, special, stats

A = np.array([[0.3536, -0.4189, 0.8364],
              [0.3536, 0.8876, 0.2952],
              [-0.8660, 0.1913, 0.4619]])


def sample_X(n, rng):
    """n independent copies of X = A Y, one per row."""
    Y = np.column_stack([rng.normal(size=n), rng.laplace(size=n),
                         rng.standard_t(3, size=n)])
    return Y @ A.T


def surv_normal_laplace(x, s, c):
    """P(s N + c L >= x), with N ~ N(0, 1) and L ~ Laplace(0, 1) independent."""
    s, c = abs(s), abs(c)
    if c < 1e-12:                                  # Gaussian part only
        return special.ndtr(-x / s)
    if s < 1e-12:                                  # Laplace part only
        return 0.5 * np.exp(-x / c) if x >= 0 else 1 - 0.5 * np.exp(x / c)
    u, r = x / s, s / c
    t1 = np.exp(special.log_ndtr(u - r) + r * r / 2 - u * r)
    t2 = np.exp(special.log_ndtr(-(u + r)) + r * r / 2 + u * r)
    return special.ndtr(-u) + 0.5 * (t1 - t2)


def surv_projection(b, x):
    """P(b1 Y1 + b2 Y2 + b3 Y3 >= x), by numerical integration over Y3."""
    b1, b2, b3 = b
    if abs(b3) < 1e-12:
        return surv_normal_laplace(x, b1, b2)
    f = lambda y3: stats.t.pdf(y3, 3) * surv_normal_laplace(x - b3 * y3, b1, b2)
    return integrate.quad(f, -np.inf, np.inf, epsabs=0, epsrel=1e-8, limit=400)[0]


def unit_vector(angles):
    """Unit vector of R^3 with spherical angles (theta, phi)."""
    th, ph = angles
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def sphere_grid(m):
    """m nearly uniform points on the unit sphere (Fibonacci lattice)."""
    i = np.arange(m) + 0.5
    phi = np.arccos(1 - 2 * i / m)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def population_hd(z, n_grid=700, n_starts=3):
    """HD(z, P) for the model above."""
    z = np.asarray(z, float)
    prob = lambda h: surv_projection(A.T @ h, h @ z)     # P(<h, X> >= <h, z>)
    H = sphere_grid(n_grid)
    H = H[H @ z > 0]                    # directions h with <h, z> > 0 suffice
    vals = [prob(h) for h in H]
    best = min(vals)
    for j in np.argsort(vals)[:n_starts]:                # refine the best grid points
        a0 = [np.arccos(np.clip(H[j, 2], -1, 1)), np.arctan2(H[j, 1], H[j, 0])]
        res = optimize.minimize(lambda a: prob(unit_vector(a)), a0, method="Nelder-Mead",
                                options=dict(xatol=1e-6, fatol=0, maxiter=400))
        best = min(best, res.fun)
    return best
