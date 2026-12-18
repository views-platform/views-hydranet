# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Per-draw chance that a size draw exceeds R times the largest training value M (R = 1000)."""

import numpy as np
from scipy.special import log_ndtr


def pA(m, s, x):  # Form A: P(y > x) ~ S(x)/S(1)
    return np.exp(log_ndtr(-(np.log(x) - m) / s) - log_ndtr(m / s))


print("pooled Form A numbers from the page; chance per draw of a value above 1000*M")
for name, m, s in (
    ("state-based", -2.67, 2.86),
    ("non-state", -2.65, 2.63),
    ("one-sided", -18.05, 4.89),
):
    print(
        f"  {name:12s}",
        "  ".join(
            f"M={M:>7d}: {pA(m, s, 1000.0 * M):.1e}" for M in (3000, 10000, 30000, 100000, 300000)
        ),
    )
print("\nper-cell centre near the cell's own level: chance per draw = 1 - Phi((ln(1000*M) - m)/s)")
print("  rows: m = ln(median deaths in the cell); columns: s.  M = 30,000")
M = 30000.0
ss = (0.75, 1.0, 1.5, 2.0, 2.5, 3.0)
print("  median    " + "  ".join(f"s={s:<5}" for s in ss))
for med in (10, 100, 1000, 10000):
    print(
        f"  {med:6d}    "
        + "  ".join(f"{np.exp(log_ndtr(-(np.log(1000 * M) - np.log(med)) / s)):.1e}" for s in ss)
    )
print(
    "\nnumber of draws in one forecast: cells open x 36 steps x draws per cell-step (D*K) x kinds; refusal chance = 1 - exp(-sum of per-draw chances)"
)
for chance in (1e-12, 1e-10, 1e-8, 1e-6, 1e-5):
    print(
        f"  per-draw chance {chance:.0e}: "
        + "  ".join(f"{n:.0e} draws -> {1 - np.exp(-chance * n):.2g}" for n in (1e5, 1e7, 1e9))
    )
