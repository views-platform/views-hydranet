# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
import numpy as np
from scipy import stats, special
import lib

# share of the Form A mean that lies above the quantile with upper-tail probability 2^-24 (largest finite draw of a 24-bit uniform)
for name, m, s in (
    ("state-based", -2.6703, 2.8573),
    ("non-state", -2.6543, 2.6266),
    ("one-sided", -18.045, 4.8927),
):
    p = 2.0**-24
    w = -special.ndtri(p * stats.norm.cdf(m / s))
    x = np.exp(m + s * w)
    # E[Z; Z>=x | Z>=1] = exp(m+s^2/2) Phi((m+s^2-ln x)/s)/Phi(m/s)
    part = (
        np.exp(m + s * s / 2) * stats.norm.cdf((m + s * s - np.log(x)) / s) / stats.norm.cdf(m / s)
    )
    tot = lib.mean_A_cont(m, s)
    print(
        f"{name}: value at upper-tail probability 2^-24 = {x:.3e}; share of E[Z|Z>=1] above it = {part / tot:.4f}"
    )
