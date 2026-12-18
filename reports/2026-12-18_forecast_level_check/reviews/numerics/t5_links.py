# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 5: link functions, starting bias, overflow of the draw, and what the loss does on tied whole numbers."""

import math
import numpy as np, torch, mpmath as mp
import lnproto as L, ref

torch.set_default_dtype(torch.float64)
F = torch.nn.functional


def inv_sp(s):
    return s + math.log1p(-math.exp(-s))


print("[1] softplus as the link for s")
for dt in (torch.float32, torch.float64):
    r = torch.tensor(
        [-110.0, -104.0, -103.0, -50.0, -20.0, -10.0, -5.0, 0.0, 5.0, 20.0, 21.0, 100.0, 1e4],
        dtype=dt,
    )
    print(
        f"    {str(dt).split('.')[1]}: raw -> s: "
        + ", ".join(f"{a:g} -> {b:.4g}" for a, b in zip(r.tolist(), F.softplus(r).tolist()))
    )
print("    raw = 0 (a zero bias) gives s = softplus(0) = 0.6931")

print(
    "\n[2] starting values: mean loss and mean |gradient| per cell with y >= 1, on 200,000 values drawn from the pooled fits on the page"
)
print(
    "    (data: form A at (-2.7, 2.9) for the form-A loss, form B at (0.9, 1.9) for the form-B loss)"
)
g = torch.Generator().manual_seed(3)
n = 200_000
yA = torch.floor(
    L.stable_sample_A(torch.full((n,), -2.7), torch.full((n,), 2.9), 1, g).squeeze(-1)
)
yB = 1 + torch.floor(
    L.stable_sample_B(torch.full((n,), 0.9), torch.full((n,), 1.9), 1, g).squeeze(-1)
)
for form, fn, y, truth in (
    ("A", L.stable_logpmf_A, yA, (-2.7, 2.9)),
    ("B", L.stable_logpmf_B, yB, (0.9, 1.9)),
):
    for label, (m0, s0) in (
        ("zero bias (m 0, s 0.693)", (0.0, math.log(2))),
        ("m 0, s 1", (0.0, 1.0)),
        ("m 0, s 2", (0.0, 2.0)),
        ("m 1, s 2", (1.0, 2.0)),
        ("pooled fit", truth),
        ("m 0, s 0.1", (0.0, 0.1)),
        ("m 0, s 0.01", (0.0, 0.01)),
    ):
        raw = torch.tensor([m0, inv_sp(s0)]).repeat(n, 1).requires_grad_(True)
        p = L.activate(raw)
        per = -fn(p[:, 0], p[:, 1], y)
        (gr,) = torch.autograd.grad(per.sum(), raw)
        print(
            f"    form {form}, start {label:26s}: mean loss {float(per.mean()):10.3f} | largest single-cell loss {float(per.max()):12.1f} | mean |d/dm| {float(gr[:, 0].abs().mean()):9.3f}"
            f" | mean |d/draw_s| {float(gr[:, 1].abs().mean()):10.3f} | largest |d/draw_s| {float(gr[:, 1].abs().max()):12.1f}"
        )

print(
    "\n[3] when is a draw infinite? chance per draw that exp(m + s*e) exceeds the largest float (3.4e38 float32, 1.8e308 float64), m = 0"
)
for s in (3.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 50.0):
    p32 = ref.SN(mp.mpf(math.log(3.4028235e38)) / s)
    p64 = ref.SN(mp.mpf(math.log(1.7976931348623157e308)) / s)
    pint = ref.SN(mp.mpf(math.log(2**24)) / s)
    print(
        f"    s = {s:5.1f}: float32 {mp.nstr(p32, 3):>10s} | float64 {mp.nstr(p64, 3):>10s} | chance of a draw above 2^24 (float32 no longer holds every whole number) {mp.nstr(pint, 3)}"
    )
print("    softplus is unbounded above, so nothing in activate() keeps s below these values.")

print("\n[4] the loss on a cell whose recorded value is always 1 (the most common positive value)")
print(
    "    whole-number forms are probabilities (loss >= 0); density forms have no lower limit when values are tied"
)
y1 = torch.tensor(1.0)
rows = [
    (0.0, 1.0),
    (0.0, 0.1),
    (0.0, 1e-3),
    (0.0, 1e-6),
    (-5.0, 1.0),
    (-50.0, 1.0),
    (-500.0, 1.0),
    (-5000.0, 1.0),
    (0.3, 1e-3),
    (0.3, 1e-6),
]
print("    (m, s)            form A      form B      form C (density)   continuous A (density)")
for m, s in rows:
    mt, st = torch.tensor(m), torch.tensor(s)
    print(
        f"    ({m:7.1f}, {s:6.0e})  {-float(L.stable_logpmf_A(mt, st, y1)):10.4g}  {-float(L.stable_logpmf_B(mt, st, y1)):10.4g}  {-float(L.logpdf_C(mt, st, y1)):12.4f}  {-float(L.stable_logpdf_Acont(mt, st, y1)):16.4f}"
    )
print("    form C at y = 1, m = 0: loss = log s + 0.919 -> minus infinity as s -> 0.")
print(
    "    continuous A at y = 1: loss ~ log(s^2 / -m) for m/s very negative -> minus infinity as m -> minus infinity."
)
