# ruff: noqa: E501  (analysis script, read only)
"""Story #801: the two lognormal bodies in numpy (float64), for fits on recorded data.

Body T, "cut at 1":  P(y = k) = [S(k) - S(k+1)] / S(1),  S(x) = P(Z >= x),  ln Z ~ Normal(m, s^2).
Body P, "plain":     P(y = k) = S(k-1) - S(k),  S(0) = 1.
Formulas: `../2026-12-18_forecast_level_check/LOGNORMAL_SIZE_PART_math.md`, section 2.
"""

import numpy as np
from scipy import special, stats

SQ2 = np.sqrt(2.0)


def softplus(r):
    return np.logaddexp(0.0, r)


def lam(a):
    """phi(a) / Phi(a), stable for very negative a."""
    return np.sqrt(2.0 / np.pi) / special.erfcx(-a / SQ2)


def a_from_ratio(r, iters=60):
    """Solve a + lam(a) = r for a, r > 0.  (tau/s = m/s + lam(m/s); the left side is increasing in a.)

    r >= 0.03: Newton from a = r. The function is increasing and convex in a, so Newton from the
    right of the root comes down monotonically.
    r < 0.03 (a below about -33): the slope 1 - lam*(a + lam) is a difference of two numbers that
    agree to 1 part in 1,000 or better, and Newton loses it (found by the review of 2026-12-19: NaN
    at r = 1e-4). There a + lam(a) = 1/t - 2/t^3 + O(t^-5) with t = -a, so t = 1/r - 2r, with a
    relative error below 1e-5.
    """
    r = np.asarray(r, float)
    small = r < 0.03
    a = np.where(small, 0.03, r)
    target = np.where(small, 0.03, r)
    for _ in range(iters):
        la = lam(a)
        g = a + la - target
        dg = 1.0 - la * (a + la)
        a = a - g / np.maximum(dg, 1e-300)
    return np.where(small, -(1.0 / np.maximum(r, 1e-300) - 2.0 * r), a)


def log_interval_T(y, m, s):
    """log P(y) for Body T, y whole >= 1."""
    ua, ub = (np.log(y) - m) / s, (np.log(y + 1.0) - m) / s
    la, lb = stats.norm.logsf(ua), stats.norm.logsf(ub)
    return la + np.log1p(-np.exp(np.minimum(lb - la, -1e-15))) - stats.norm.logsf(-m / s)


def log_interval_P(y, m, s):
    """log P(y) for Body P, y whole >= 1:  S(y-1) - S(y), S(0) = 1."""
    ub = (np.log(y) - m) / s
    first = y == 1
    with np.errstate(divide="ignore"):
        ua = np.where(first, -np.inf, (np.log(np.maximum(y - 1.0, 1e-300)) - m) / s)
    la, lb = stats.norm.logsf(ua), stats.norm.logsf(ub)
    return np.where(
        first, stats.norm.logcdf(ub), la + np.log1p(-np.exp(np.minimum(lb - la, -1e-15)))
    )


def mean_and_sf(body, m, s, ts=(10, 100, 1000), K=20_000):
    """Mean of the whole-number value and P(y >= t), for arrays m, s."""
    m, s = np.atleast_1d(m).astype(float), np.atleast_1d(s).astype(float)
    k = np.arange(1, K + 1, dtype=float)[None, :]
    out_mean = np.empty(len(m))
    for i in range(0, len(m), 500):
        mm, ss = m[i : i + 500], s[i : i + 500]
        head = stats.norm.sf((np.log(k) - mm[:, None]) / ss[:, None]).sum(1)  # sum_{k=1..K} S(k)
        with np.errstate(over="ignore"):
            tail = np.exp(mm + ss**2 / 2) * stats.norm.cdf(
                (mm + ss**2 - np.log(K)) / ss
            ) - K * stats.norm.sf((np.log(K) - mm) / ss)
        if body == "T":  # E[floor Z | Z >= 1] = sum_{k>=1} S(k) / S(1)
            out_mean[i : i + 500] = (head + tail) / stats.norm.sf(-mm / ss)
        else:  # E[ceil Z] = sum_{k>=0} S(k) = 1 + sum_{k>=1} S(k)
            out_mean[i : i + 500] = 1.0 + head + tail
    if body == "T":
        sf = {t: stats.norm.sf((np.log(t) - m) / s) / stats.norm.sf(-m / s) for t in ts}
    else:
        sf = {t: stats.norm.sf((np.log(t - 1.0) - m) / s) for t in ts}
    return out_mean, sf


def log_sf_T(t, m, s):
    """log P(Z >= t | Z >= 1), Body T, continuous draw."""
    return stats.norm.logsf((np.log(t) - m) / s) - stats.norm.logsf(-m / s)


def log_sf_P(t, m, s):
    return stats.norm.logsf((np.log(t) - m) / s)
