# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Sampler written in (alpha, c): solve H(t) = E, E ~ Exp(1), H(t) = -log P(ln Z >= t | Z >= 1), by Newton from t0 = E/alpha1. Compare with the exact inverse."""

import numpy as np
from scipy import special, stats

rng = np.random.default_rng(5)


def H(t, al, c):
    return (
        (al * t + c * t * t / 2)
        - np.log(special.erfcx((np.sqrt(c) * t + al / np.sqrt(c)) / np.sqrt(2)))
        + np.log(special.erfcx(al / np.sqrt(2 * c)))
    )


def h(
    t, al, c
):  # H'(t) = sqrt(c) * phi(w)/Phibar(w), w = sqrt(c) t + alpha/sqrt(c);  phi/Phibar = sqrt(2/pi)/erfcx(w/sqrt2)
    w = np.sqrt(c) * t + al / np.sqrt(c)
    return np.sqrt(c) * np.sqrt(2 / np.pi) / special.erfcx(w / np.sqrt(2))


for m, s in ((-2.6703, 2.8573), (-18.045, 4.8927), (-2000.0, 50.0), (-2e6, 1500.0)):
    al, c = -m / s**2, 1 / s**2
    E = rng.exponential(size=2_000_000)
    t = E / h(0.0, al, c)
    hist = []
    for it in range(8):
        tn = t - (H(t, al, c) - E) / h(t, al, c)
        hist.append(np.max(np.abs(tn - t)))
        t = tn
    # exact inverse through the normal quantile (only where S(1) does not underflow)
    logV = -E + special.log_ndtr(m / s)
    with np.errstate(all="ignore"):
        t_ref = m - s * special.ndtri_exp(logV)
    ok = np.isfinite(t_ref)
    print(
        f" m={m} s={s} (alpha={al:.4f}, c={c:.3g}, S(1)={stats.norm.cdf(m / s):.3g}): Newton step sizes {['%.1e' % v for v in hist]}; min t = {t.min():.3e}; n(t<0) = {(t < 0).sum()};"
        f" max |t - exact| = {np.max(np.abs(t[ok] - t_ref[ok])):.2e} (exact form min t = {t_ref[ok].min():.3e}, n<0: {(t_ref[ok] < 0).sum()}); P(z>=100): Newton {(t >= np.log(100)).mean():.5f}, formula {np.exp(-H(np.log(100.0), al, c)):.5f}"
    )
