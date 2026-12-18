# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 0: what torch.special.log_ndtr / ndtri / erfcx, torch.rand and torch.randn do at the extremes."""

import math, time
import numpy as np, torch, mpmath as mp
import ref

mp.mp.dps = 60
import sys

SKIP = len(sys.argv) > 1
print("[a] log_ndtr(x): value and autograd derivative, relative error against mpmath")
xs = [
    -1e8,
    -1e6,
    -1e4,
    -3e3,
    -1e3,
    -300.0,
    -100.0,
    -40.0,
    -38.0,
    -10.0,
    -1.0,
    0.0,
    1.0,
    5.0,
    8.0,
    10.0,
    20.0,
    38.0,
    40.0,
]
for dt in (torch.float64, torch.float32):
    print(f"  {str(dt).split('.')[1]}")
    for x in xs:
        xt = torch.tensor(x, dtype=dt, requires_grad=True)
        v = torch.special.log_ndtr(xt)
        (g,) = torch.autograd.grad(v, xt)
        xm = mp.mpf(float(xt))
        tv = mp.log(ref.SN(-xm)) if xm < 5 else mp.log1p(-ref.SN(xm))
        tg = ref.phi(xm) / ref.SN(-xm)
        ev = (
            float(abs(mp.mpf(float(v)) - tv) / abs(tv))
            if math.isfinite(float(v))
            else float("nan")
        )
        eg = (
            float(abs(mp.mpf(float(g)) - tg) / abs(tg))
            if math.isfinite(float(g))
            else float("nan")
        )
        print(
            f"    x={x:9.3g}: value {float(v):12.5e} (true {mp.nstr(tv, 6):>14s}, rel err {ev:8.1e}) | derivative {float(g):11.4e} (true {mp.nstr(tg, 6):>12s}, rel err {eg:8.1e})"
        )

print(
    "[b] the erfcx route  log S(u) = -u^2/2 + log(erfcx(u/sqrt2)/2): autograd derivative, relative error"
)
import lnproto as L

for dt in (torch.float64, torch.float32):
    row = []
    for u in (2.0, 10.0, 100.0, 1e3, 1e4, 1e6, 1e8):
        ut = torch.tensor(u, dtype=dt, requires_grad=True)
        v = L.log_sf(ut)
        (g,) = torch.autograd.grad(v, ut)
        um = mp.mpf(float(ut))
        tg = -ref.phi(um) / ref.SN(um)
        tv = mp.log(ref.SN(um))
        row.append(
            f"u={u:g}: val {float(abs(mp.mpf(float(v)) - tv) / abs(tv)):.0e} der {float(abs(mp.mpf(float(g)) - tg) / abs(tg)):.0e}"
        )
    print(f"  {str(dt).split('.')[1]}: " + " | ".join(row))

print("[c] ndtri(p) for very small p: value, and absolute error against mpmath")
ps = [
    1e-3,
    1e-7,
    1e-10,
    1e-20,
    1e-30,
    1e-38,
    1e-40,
    1e-44,
    1e-45,
    1e-46,
    1e-100,
    1e-300,
    1e-308,
    1e-310,
    1e-320,
    5e-324,
    0.0,
]
for dt in (torch.float64, torch.float32):
    print(f"  {str(dt).split('.')[1]}")
    for p in ps:
        pt = torch.tensor(p, dtype=dt)
        v = float(torch.special.ndtri(pt))
        pf = float(pt)
        if pf == 0.0:
            print(f"    p={p:8.0e} (stored as 0): ndtri = {v}")
            continue
        tv = -ref.upper_quantile(mp.log(mp.mpf(pf)))  # Phi^-1(p)
        print(
            f"    p={p:8.0e} (stored {pf:.3e}): ndtri = {v:12.6f}, true {mp.nstr(tv, 9):>12s}, abs err {float(abs(mp.mpf(v) - tv)) if math.isfinite(v) else float('nan'):.1e}"
        )
    one = torch.tensor(1.0, dtype=dt)
    eps = torch.finfo(dt).eps
    print(
        f"    ndtri(1 - eps/2) = {float(torch.special.ndtri(one - eps / 2)):.4f}; ndtri(1) = {float(torch.special.ndtri(one))}"
    )

print("[d] torch.rand: how often exactly 0, and the smallest non-zero value")
g = torch.Generator().manual_seed(1)
zeros, n, mn, mx = 0, 0, 1.0, 0.0
for _ in range(20):
    u = torch.rand(100_000_000, generator=g, dtype=torch.float32)
    zeros += int((u == 0).sum())
    n += u.numel()
    nz = u[u > 0]
    mn = min(mn, float(nz.min()))
    mx = max(mx, float(u.max()))
print(
    f"    float32: {zeros} exact zeros in {n:.1e} draws (expected at 2^-24 per draw: {n * 2**-24:.0f}); smallest non-zero {mn:.3e} (2^-24 = {2**-24:.3e}); largest {mx!r}"
)
zeros, n, mn = 0, 0, 1.0
for _ in range(3):
    u = torch.rand(100_000_000, generator=g, dtype=torch.float64)
    zeros += int((u == 0).sum())
    n += u.numel()
    mn = min(mn, float(u.min()))
print(
    f"    float64: {zeros} exact zeros in {n:.1e} draws; smallest seen {mn:.3e} (grid 2^-53 = {2**-53:.3e})"
)

print("[e] torch.randn: largest |e| reachable")
for dt, reps in ((torch.float32, 20), (torch.float64, 10)):
    mx, n, c5, c55, c6 = 0.0, 0, 0, 0, 0
    for _ in range(reps):
        e = torch.randn(100_000_000, generator=g, dtype=dt)
        a = e.abs()
        mx = max(mx, float(a.max()))
        n += e.numel()
        c5 += int((a > 5).sum())
        c55 += int((a > 5.5).sum())
        c6 += int((a > 6).sum())
    ex = lambda t: n * 2 * float(ref.SN(mp.mpf(t)))
    print(
        f"    {str(dt).split('.')[1]}: {n:.1e} draws, max |e| = {mx:.4f}; |e|>5: {c5} (exact expectation {ex(5):.0f}); |e|>5.5: {c55} ({ex(5.5):.1f}); |e|>6: {c6} ({ex(6):.2f})"
    )
print(
    f"    Box-Muller limits: sqrt(-2 ln 2^-24) = {math.sqrt(-2 * math.log(2**-24)):.4f}, sqrt(-2 ln 2^-53) = {math.sqrt(-2 * math.log(2**-53)):.4f}"
)
