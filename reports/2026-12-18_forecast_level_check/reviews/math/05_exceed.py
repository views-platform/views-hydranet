# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Section 8 item 5: chance per draw of a value above 1000 x the largest training value. Plus where the largest values sit, and a float32 uniform check."""

import mpmath as mp
import numpy as np
from scipy import special, stats
import lib

mp.mp.dps = 30


def q_A(T, m, s):  # P(y > T) for Form A, T whole: S(T+1)/S(1)
    return float(mp.ncdf(-(mp.log(T + 1) - m) / s) / mp.ncdf(mp.mpf(m) / s))


def q_Acont(T, m, s):
    return float(mp.ncdf(-(mp.log(T) - m) / s) / mp.ncdf(mp.mpf(m) / s))


def q_B(T, m, s):  # P(y > T) = P(1+floor Z >= T+1) = S(T)
    return float(mp.ncdf(-(mp.log(T) - m) / s))


df = lib.load()
for tg, name in lib.TYPES:
    top = df.nlargest(4, tg)[["month_id", "priogrid_id", tg]]
    print(
        f"{name}: largest recorded values (land_gaul, months 121-562): "
        + "; ".join(f"{v:,.0f} (month {mo})" for mo, v in zip(top.month_id, top[tg]))
    )
    for hi in (444, 456, 492, 504, 516, 528, 540, 562):
        print(
            f"    largest in months 121-{hi}: {df.loc[df.month_id <= hi, tg].max():,.0f}", end=""
        )
    print()

page = {
    "state-based": dict(M=35767, A=(-2.67, 2.86), B=(0.86, 1.95)),
    "one-sided": dict(M=212017, A=(-18.05, 4.89), B=(0.26, 1.91)),
    "non-state": dict(M=None, A=(-2.65, 2.63), B=(0.63, 1.85)),
}
mine = {
    "state-based": dict(A=(-2.6703, 2.8573), B=(0.8613, 1.9466), C=(1.3682, 1.4034)),
    "non-state": dict(A=(-2.6543, 2.6266), B=(0.6310, 1.8507), C=(1.1907, 1.2728)),
    "one-sided": dict(A=(-18.0450, 4.8927), B=(0.2574, 1.9122), C=(0.9810, 1.2179)),
}
print("\nchance per draw of a value above 1000 x M")
for name in ("state-based", "non-state", "one-sided"):
    Ms = [page[name]["M"]] if page[name]["M"] else []
    Ms.append(int(df[dict((b, a) for a, b in lib.TYPES)[name]].max()))
    for M in Ms:
        T = 1000 * M
        print(
            f"  {name}, M = {M:,}: Form A page numbers {q_A(T, *page[name]['A']):.3e} ; Form A my fit {q_A(T, *mine[name]['A']):.3e} ; continuous A (same numbers) {q_Acont(T, *mine[name]['A']):.3e} ;"
            f" Form B my fit {q_B(T, *mine[name]['B']):.3e} ; Form C (point fit) {q_B(T, *mine[name]['C']):.3e}"
        )
# sensitivity along the ridge: +-2 se of s with m re-fitted (values from 04_ridge profile)
print(
    "\nsensitivity of the Form A chance to the fitted pair (pairs on the ridge, from the profile in 04_ridge.py):"
)
for name, M, pairs in (
    ("state-based", 35767, ((-2.178, 2.714), (-2.670, 2.857), (-3.192, 3.000))),
    ("one-sided", 212017, ((-18.045, 4.8927),)),
):
    for pr in pairs:
        print(f"  {name} {pr}: {q_A(1000 * M, *pr):.3e}")
# what (m,s) would make the chance material: median count exp(m)=q, spread s, no cut needed (m>0)
print(
    "\nper-draw chance for a cell with a high centre (Form A/C, cut irrelevant): rows = median count exp(m), columns s = 1.5, 2, 2.5, 3, 4"
)
for M, nm in ((35767, "state-based"), (212017, "one-sided")):
    for med in (10, 100, 1000, 10000):
        print(
            f"  {nm} median {med:6d}: "
            + "  ".join(f"{q_A(1000 * M, np.log(med), s):.2e}" for s in (1.5, 2, 2.5, 3, 4))
        )

import torch

g = torch.Generator().manual_seed(0)
zeros = 0
mn = 1.0
N = 0
mxn = 0.0
for _ in range(100):
    u = torch.rand(20_000_000, generator=g, dtype=torch.float32)
    zeros += int((u == 0).sum())
    N += u.numel()
    nz = u[u > 0].min().item()
    mn = min(mn, nz)
for _ in range(25):
    e = torch.randn(20_000_000, generator=g, dtype=torch.float32)
    mxn = max(mxn, e.abs().max().item())
print(
    f"\nfloat32 torch.rand: {N:.2e} draws, exact zeros {zeros} (expected at 2^-24 per draw: {N * 2**-24:.0f}); smallest non-zero {mn:.3e} (2^-24 = {2**-24:.3e})"
)
print(
    f"float32 torch.randn: largest |e| in 5e8 draws {mxn:.3f} (expected for an untruncated normal: about {stats.norm.isf(1 / (2 * 5e8)):.2f})"
)
u64 = torch.rand(20_000_000, generator=g, dtype=torch.float64)
print(f"float64 torch.rand: smallest in 2e7 draws {u64.min().item():.3e}")
