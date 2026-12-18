# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Shared functions for the review. float64 throughout."""

import numpy as np
from scipy import optimize, special, stats

PULL = "/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-13_hydranet_695_rehearsal/leg3/forecasting_datafactory_df.parquet"
TYPES = (("lr_sb_best", "state-based"), ("lr_ns_best", "non-state"), ("lr_os_best", "one-sided"))


def load():
    import pandas as pd
    from datafactory_query import regions

    df = pd.read_parquet(PULL).reset_index()
    return df[df.priogrid_id.isin(regions.load_region_pgids("land_gaul"))]


def L(x, m, s):
    """log S(x) = log P(Z >= x); x may be 0 (-> 0)."""
    x = np.asarray(x, float)
    with np.errstate(divide="ignore"):
        return special.log_ndtr(-(np.log(x) - m) / s)


def logdiff(La, Lb):
    return La + np.log1p(-np.exp(Lb - La))


# ---- log pmf / log density of each form, for whole-number y >= 1
def lp_A_int(y, m, s):  # page Form A
    return logdiff(L(y, m, s), L(y + 1, m, s)) - special.log_ndtr(m / s)


def lp_A_pt(y, m, s):  # continuous lognormal cut at 1, density at y
    u = (np.log(y) - m) / s
    return -0.5 * u * u - np.log(s) - np.log(y) - 0.5 * np.log(2 * np.pi) - special.log_ndtr(m / s)


def lp_B(y, m, s):  # page Form B: S(y-1)-S(y)
    return logdiff(L(y - 1, m, s), L(y, m, s))


def lp_C_pt(y, m, s):  # plain lognormal density at y
    u = (np.log(y) - m) / s
    return -0.5 * u * u - np.log(s) - np.log(y) - 0.5 * np.log(2 * np.pi)


def lp_C_int(
    y, m, s
):  # plain lognormal, probability of [y, y+1), no cut (mass below 1 is not removed)
    return logdiff(L(y, m, s), L(y + 1, m, s))


def lp_C_mid(y, m, s):  # plain lognormal, probability of [y-1/2, y+1/2)
    return logdiff(L(y - 0.5, m, s), L(y + 0.5, m, s))


def lp_Ahalf(y, m, s):  # round to nearest, cut at 1/2:  [S(y-1/2)-S(y+1/2)]/S(1/2)
    return logdiff(L(y - 0.5, m, s), L(y + 0.5, m, s)) - L(0.5, m, s)


def fit(
    lp,
    vals,
    cnts,
    starts=((1.0, 0.0), (0.0, 0.7), (-3.0, 1.2), (-10.0, 1.8), (-20.0, 2.0), (0.5, 0.3)),
):
    """Maximum likelihood in (m, log s); several starts; Nelder-Mead then BFGS polish. Returns m, s, nll, all runs."""

    def nll(p):
        v = -(cnts * lp(vals, p[0], np.exp(p[1]))).sum()
        return v if np.isfinite(v) else 1e300

    runs = []
    for x0 in starts:
        r = optimize.minimize(
            nll,
            x0,
            method="Nelder-Mead",
            options=dict(xatol=1e-9, fatol=1e-10, maxiter=20000, maxfev=40000),
        )
        r2 = optimize.minimize(nll, r.x, method="BFGS", options=dict(gtol=1e-8))
        runs.append(r2 if r2.fun < r.fun else r)
    b = min(runs, key=lambda r: r.fun)
    return (
        b.x[0],
        float(np.exp(b.x[1])),
        b.fun,
        [(r.x[0], float(np.exp(r.x[1])), r.fun) for r in runs],
    )


def sum_S_from1(m, s, K=400_000):
    """sum_{k>=1} S(k): exact to K, Euler-Maclaurin above."""
    k = np.arange(1, K + 1, dtype=float)
    head = np.exp(L(k, m, s)).sum()
    SK = float(np.exp(L(K, m, s)))
    I = np.exp(m + s * s / 2) * stats.norm.cdf((m + s * s - np.log(K)) / s) - K * SK
    g = stats.norm.pdf((np.log(K) - m) / s) / (s * K)
    return head + I - SK / 2 + g / 12


def mean_A_int(m, s):
    return sum_S_from1(m, s) / stats.norm.cdf(m / s)


def mean_A_cont(m, s):
    return np.exp(m + s * s / 2 + special.log_ndtr(m / s + s) - special.log_ndtr(m / s))


def mean_B(m, s):
    return 1 + sum_S_from1(m, s)


def mean_C(m, s):
    return np.exp(m + s * s / 2)


def sf_A(t, m, s):
    return np.exp(
        L(t, m, s) - special.log_ndtr(m / s)
    )  # P(y>=t), int and continuous alike for whole t


def sf_B(t, m, s):
    return np.exp(L(t - 1, m, s))


def sf_C(t, m, s):
    return np.exp(L(t, m, s))


def num_hess(f, x, h=None):
    x = np.asarray(x, float)
    n = len(x)
    h = np.maximum(1e-4 * np.abs(x), 1e-5) if h is None else h
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei = np.zeros(n)
            ej = np.zeros(n)
            ei[i] = h[i]
            ej[j] = h[j]
            H[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (
                4 * h[i] * h[j]
            )
    return H
