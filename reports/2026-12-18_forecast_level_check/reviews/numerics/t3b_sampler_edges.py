# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 3b: the edges of the form A sampler. Exhaustive in float32, targeted in float64."""

import math
import numpy as np, torch, mpmath as mp
import lnproto as L, ref

SETS = [(0.9, 1.9), (-2.7, 2.9), (-18.0, 4.9), (5.0, 0.3), (-40.0, 6.0), (8.0, 3.0)]
ndtri, log_ndtr = torch.special.ndtri, torch.special.log_ndtr


def page_z(m, s, U, linear):
    dt = U.dtype
    m, s = torch.tensor(m, dtype=dt), torch.tensor(s, dtype=dt)
    V = U * torch.special.ndtr(m / s) if linear else torch.exp(torch.log(U) + log_ndtr(m / s))
    return torch.exp(m - s * ndtri(V))


def stable_z(m, s, E):
    m, s = torch.tensor(m, dtype=torch.float64), torch.tensor(s, dtype=torch.float64)
    return torch.exp(s * L.excess_A(m, s, E)), L.excess_A(m, s, E)


print(
    "[1] page sampler, float32, EVERY value torch.rand can return (k * 2^-24, k = 0 .. 2^24 - 1)."
)
print(
    "    columns: draws below 1 (floor would give 0) | draws not finite | chance per draw of a value below 1"
)
U32 = torch.arange(0, 2**24, dtype=torch.float64).mul_(2.0**-24).float()
for linear in (False, True):
    print(
        f"  {'section 4 form  V = U * S(1)' if linear else 'section 5 form  V = exp(log U + log S(1))'}"
    )
    for m, s in SETS:
        zz = page_z(m, s, U32, linear)
        below, nf = int((zz < 1).sum()), int((~torch.isfinite(zz)).sum())
        print(
            f"    ({m:6.1f},{s:4.1f}): below 1: {below:7d} | not finite: {nf} (U = 0 gives {float(zz[0])}) | {below / 2**24:.2e} per draw"
            f" | smallest draw {float(zz.min()):.9f} | largest finite draw {float(zz[torch.isfinite(zz)].max()) if nf < zz.numel() else float('nan'):.4g}"
        )

print(
    "\n[2] page sampler, float64: the 2^24 values of U nearest to 1 (1 - j * 2^-53), and 2^24 evenly spread values"
)
j = torch.arange(1, 2**24 + 1, dtype=torch.float64)
Unear = 1.0 - j * 2.0**-53
Ugrid = torch.arange(1, 2**24, dtype=torch.float64) * 2.0**-24
for linear in (False, True):
    print(f"  {'section 4 form' if linear else 'section 5 form'}")
    for m, s in SETS:
        zn, zg = page_z(m, s, Unear, linear), page_z(m, s, Ugrid, linear)
        bn, bg = int((zn < 1).sum()), int((zg < 1).sum())
        z0 = float(page_z(m, s, torch.zeros(1, dtype=torch.float64), linear))
        print(
            f"    ({m:6.1f},{s:4.1f}): below 1 among the 2^24 nearest to 1: {bn:8d} -> at least {bn * 2.0**-53:.1e} per draw; among spread values: {bg}; U = 0 gives {z0}"
        )

print("\n[3] stable sampler (float64): z = exp(s * d).  E = -log1p(-U).")
Usmall = torch.arange(0, 2**24, dtype=torch.float64) * 2.0**-53  # the 2^24 smallest U, including 0
for label, U in (
    ("2^24 smallest U (incl. 0)", Usmall),
    ("2^24 evenly spread U", torch.arange(0, 2**24, dtype=torch.float64) * 2.0**-24),
    ("2^24 largest U", 1.0 - torch.arange(1, 2**24 + 1, dtype=torch.float64) * 2.0**-53),
):
    E = -torch.log1p(-U)
    for m, s in SETS + [(-40.0, 1.0), (-4.0, 0.1), (-100.0, 0.5), (8.0, 0.2), (50.0, 0.5)]:
        zz, d = stable_z(m, s, E)
        order = torch.argsort(E)
        dd = d[order]
        dec = int((dd[1:] < dd[:-1]).sum())
        print(
            f"    {label:26s} ({m:6.1f},{s:4.1f}): below 1: {int((zz < 1).sum())} | d < 0: {int((d < 0).sum())} | not finite: {int((~torch.isfinite(zz)).sum())}"
            f" | places where d decreases as E grows: {dec} | smallest z {float(zz.min()):.17g} largest z {float(zz.max()):.4g}"
        )

print(
    "\n[4] stable sampler accuracy: error in ln z = s*d against the exact quantile (mpmath), for E on a grid"
)
Es = [
    0.0,
    1e-18,
    1e-15,
    1e-12,
    1e-9,
    1e-7,
    1e-6,
    3e-6,
    1e-5,
    3e-5,
    1e-4,
    1e-3,
    1e-2,
    0.1,
    0.7,
    2.0,
    5.0,
    10.0,
    20.0,
    36.0,
]
for m, s in SETS + [
    (-40.0, 1.0),
    (-4.0, 0.1),
    (-100.0, 0.5),
    (-1000.0, 1.0),
    (8.0, 0.2),
    (50.0, 0.5),
]:
    Et = torch.tensor(Es, dtype=torch.float64)
    zz, d = stable_z(m, s, Et)
    u1 = -mp.mpf(m) / mp.mpf(s)
    worst_abs, worst_rel = 0.0, 0.0
    for e, dv in zip(Es, d.tolist()):
        if e == 0.0:
            continue  # E = 0 cannot come out of open_uniform; checked separately in [3]
        dt_ = ref.upper_quantile(mp.log(ref.SN(u1)) - mp.mpf(e)) - u1
        worst_abs = max(worst_abs, float(abs(mp.mpf(dv) - dt_) * mp.mpf(s)))
        worst_rel = max(worst_rel, float(abs(mp.mpf(dv) - dt_) / dt_))
    print(
        f"    ({m:7.1f},{s:4.1f}) u1 = {-m / s:7.2f}: worst abs error of ln z {worst_abs:.1e}; worst relative error of d {worst_rel:.1e}; all finite: {bool(torch.isfinite(zz).all())}"
    )

print("\n[5] page sampler when the cut is deep in the tail (tail probability underflows)")
for dt, cases in (
    (torch.float32, [(-12.0, 1.0), (-13.0, 1.0), (-14.0, 1.0), (-15.0, 1.0)]),
    (torch.float64, [(-36.0, 1.0), (-37.0, 1.0), (-38.0, 1.0), (-39.0, 1.0), (-4.0, 0.1)]),
):
    for m, s in cases:
        g = torch.Generator().manual_seed(5)
        zz = L.page_sample_A(
            torch.full((1_000_000,), m, dtype=dt), torch.full((1_000_000,), s, dtype=dt), 1, g
        )
        g = torch.Generator().manual_seed(5)
        zs = L.stable_sample_A(
            torch.full((1_000_000,), m, dtype=dt), torch.full((1_000_000,), s, dtype=dt), 1, g
        )
        print(
            f"    {str(dt).split('.')[1]} (m, s) = ({m}, {s}), S(1) = {mp.nstr(ref.SN(-mp.mpf(m) / mp.mpf(s)), 3)}: page: not finite {int((~torch.isfinite(zz)).sum())} of 1e6, below 1: {int((zz < 1).sum())}"
            f" | stable: not finite {int((~torch.isfinite(zs)).sum())}, below 1: {int((zs < 1).sum())}, share with floor = 1: {float((torch.floor(zs) == 1).double().mean()):.6f}"
            f" (exact {float(mp.exp(ref.logf('A', m, s, 1))):.6f})"
        )

print("\n[6] the same seed gives the same draws")
mm = torch.tensor([[0.9, -2.7, -18.0], [5.0, -40.0, 8.0]])
ss = torch.tensor([[1.9, 2.9, 4.9], [0.3, 6.0, 3.0]])
for name, fn in (
    ("page A", L.page_sample_A),
    ("page B", L.page_sample_B),
    ("stable A", L.stable_sample_A),
    ("stable B", L.stable_sample_B),
):
    a = fn(mm, ss, 1000, torch.Generator().manual_seed(77))
    b = fn(mm, ss, 1000, torch.Generator().manual_seed(77))
    c = fn(mm, ss, 1000, torch.Generator().manual_seed(78))
    print(
        f"    {name:8s}: shape {tuple(a.shape)}; same seed identical: {bool(torch.equal(a, b))}; other seed identical: {bool(torch.equal(a, c))}"
    )
a = L.page_sample_A(mm, ss, 1, torch.Generator().manual_seed(77))
b = L.page_sample_A(mm, ss, 4, torch.Generator().manual_seed(77))
print(
    f"    page A, same seed, k=1 against the first of k=4: identical {bool(torch.equal(a[..., 0], b[..., 0]))} (the stream is consumed cell by cell, so k changes every cell's draw)"
)
a32 = L.page_sample_A(mm, ss, 4, torch.Generator().manual_seed(77))
a64 = L.page_sample_A(mm.double(), ss.double(), 4, torch.Generator().manual_seed(77))
print(
    f"    page A, same seed, float32 against float64 parameters: max relative difference {float(((a32.double() - a64) / a64).abs().max()):.2e}"
)

print("\n[7] open_uniform: 1e8 values, smallest, largest, mean")
g = torch.Generator().manual_seed(9)
u = L.open_uniform((100_000_000,), g)
print(
    f"    min {float(u.min()):.3e} (> 0: {bool((u > 0).all())}), max {float(u.max())!r} (< 1: {bool((u < 1).all())}), mean {float(u.mean()):.6f}; grid ends: {0.5 * 2.0**-52:.3e}, {1 - 0.5 * 2.0**-52!r}"
)
print(
    f"    E at the grid ends: {-math.log1p(-(0.5 * 2.0**-52)):.3e} and {-math.log1p(-(1 - 0.5 * 2.0**-52)):.3f}"
)
