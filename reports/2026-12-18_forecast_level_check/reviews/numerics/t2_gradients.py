# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 2: autograd gradients of loss = -log f  w.r.t. m and raw_s (s = softplus(raw_s)).

Reference: analytic gradient evaluated in mpmath (80 digits); that analytic formula is itself
checked against a central finite difference of the mpmath log-probability (step 1e-40).
"""

import math
import numpy as np, torch, mpmath as mp
import lnproto as L, ref

SETS = [(0.9, 1.9), (-2.7, 2.9), (-18.0, 4.9), (5.0, 0.3), (-40.0, 6.0), (8.0, 3.0)]
YS = [1, 2, 5, 10, 100, 1e3, 1e4, 1e5, 3e5]
METHODS = {
    "A": [("page", L.page_logpmf_A), ("stable", L.stable_logpmf_A)],
    "B": [("page", L.page_logpmf_B), ("stable", L.stable_logpmf_B)],
    "C": [("plain", L.logpdf_C)],
    "Acont": [("page", L.page_logpdf_Acont), ("stable", L.stable_logpdf_Acont)],
}


def inv_softplus(s):
    return float(mp.log(mp.expm1(mp.mpf(s))))


def autograd(fn, dt, m, raw_s, y):
    mt = torch.tensor(m, dtype=dt, requires_grad=True)
    rt = torch.tensor(raw_s, dtype=dt, requires_grad=True)
    st = torch.nn.functional.softplus(rt)
    loss = -fn(mt, st, torch.tensor(float(y), dtype=dt))
    gm, gr = torch.autograd.grad(loss, (mt, rt))
    return float(loss), float(gm), float(gr), float(mt), float(st.detach()), float(rt)


def reference(form, m_f, s_f, raw_f, y):
    gm, gs = ref.grad(form, m_f, s_f, y)
    sig = 1 / (1 + mp.exp(-mp.mpf(raw_f)))
    return -gm, -gs * sig


def relerr(got, r):
    if math.isnan(got):
        return "   NaN "
    if math.isinf(got):
        return "   inf "
    if r == 0:
        return f"{abs(got):7.0e}"
    e = float(abs(mp.mpf(got) - r) / abs(r))
    if got == 0.0 and abs(r) > 0:
        return "  ZERO "
    return f"{e:7.0e}"


# -- 0. the analytic reference agrees with finite differences of the high-precision log-probability
worst = 0
hh = mp.mpf(10) ** -40
for form in METHODS:
    for m, s in SETS:
        for y in YS:
            gm, gs = ref.grad(form, m, s, int(y))
            fm = (
                ref.logf(form, mp.mpf(m) + hh, s, int(y))
                - ref.logf(form, mp.mpf(m) - hh, s, int(y))
            ) / (2 * hh)
            fs = (
                ref.logf(form, m, mp.mpf(s) + hh, int(y))
                - ref.logf(form, m, mp.mpf(s) - hh, int(y))
            ) / (2 * hh)
            worst = max(worst, float(abs(fm - gm) / abs(gm)), float(abs(fs - gs) / abs(gs)))
print(
    f"[0] analytic reference gradient vs finite difference (mpmath, step 1e-40): worst relative gap {worst:.1e}\n"
)

# -- 1. the grid
print(
    "[1] RELATIVE error of the autograd gradient. Two lines per (m,s): d loss/d m, then d loss/d raw_s."
)
for form in METHODS:
    for name, fn in METHODS[form]:
        for dt in (torch.float64, torch.float32):
            print(f"--- form {form}, {name} formula, {str(dt).split('.')[1]}")
            print("  (m, s)           " + "".join(f"{'y=%g' % y:>9s}" for y in YS))
            for m, s in SETS:
                rows = ["", ""]
                for y in YS:
                    _, gm, gr, mf, sf, rf = autograd(fn, dt, m, inv_softplus(s), y)
                    rm, rr = reference(form, mf, sf, rf, int(y))
                    rows[0] += "  " + relerr(gm, rm)
                    rows[1] += "  " + relerr(gr, rr)
                print(f"  ({m:6.1f},{s:4.1f}) dm  {rows[0]}")
                print(f"  {'':13s} draw{rows[1]}")
            print()

# -- 2. finite-difference check of the stable formulas in float64 (independent of mpmath)
print(
    "[2] float64 autograd vs central finite difference of the SAME torch function (step 1e-6), stable formulas"
)
for form in METHODS:
    name, fn = METHODS[form][-1]
    worst = 0.0
    for m, s in SETS:
        for y in YS:
            raw = inv_softplus(s)
            _, gm, gr, *_ = autograd(fn, torch.float64, m, raw, y)

            def f(mm, rr):
                return -float(
                    fn(
                        torch.tensor(mm, dtype=torch.float64),
                        torch.nn.functional.softplus(torch.tensor(rr, dtype=torch.float64)),
                        torch.tensor(float(y), dtype=torch.float64),
                    )
                )

            e = 1e-6
            fm = (f(m + e, raw) - f(m - e, raw)) / (2 * e)
            fr = (f(m, raw + e) - f(m, raw - e)) / (2 * e)
            g = max(abs(fm - gm) / max(abs(gm), 1e-12), abs(fr - gr) / max(abs(gr), 1e-12))
            if g > worst:
                worst, where = g, (m, s, y)
    print(f"   form {form:5s} {name}: worst relative gap {worst:.1e} at (m, s, y) = {where}")
print()

# -- 3. extremes
print(
    "[3] extremes: m = 0.9 with raw_s in {-3,-5,-10,-20,-40} (s from 0.049 down to 4e-18), raw_s in {50, 1e3, 1e6};"
)
print(
    "    m in {-100, 100, -1e4, 1e4} with s = 1.9; y in {1, 2, 100, 3e5}. Full table: t2_ext.out"
)
EXT = []
for raw in (-3.0, -5.0, -10.0, -20.0, -40.0):
    for y in (1, 2, 100, 3e5):
        EXT.append((0.9, raw, y))
for raw in (50.0, 1e3, 1e6):
    for y in (1, 2, 100, 3e5):
        EXT.append((0.9, raw, y))
for m in (-100.0, 100.0, -1e4, 1e4):
    for y in (1, 2, 100, 3e5):
        EXT.append((m, inv_softplus(1.9), y))
full = open("t2_ext.out", "w")
for form in METHODS:
    for name, fn in METHODS[form]:
        for dt in (torch.float64, torch.float32):
            head = f"--- form {form}, {name} formula, {str(dt).split('.')[1]}"
            full.write(head + "\n")
            nonfin_loss, nonfin_grad, wrong, examples = 0, 0, 0, []
            for m, raw, y in EXT:
                loss, gm, gr, mf, sf, rf = autograd(fn, dt, m, raw, y)
                rl = -ref.logf(form, mf, sf, int(y))
                rm, rr = reference(form, mf, sf, rf, int(y))
                line = (
                    f"  m={m:8.1f} raw_s={raw:9.1f} (s={sf:8.2e}) y={y:<8g} loss {loss:10.3e} dm {gm:10.3e} ({relerr(gm, rm)}) draw {gr:10.3e} ({relerr(gr, rr)})"
                    f"   true: {mp.nstr(rl, 4)} {mp.nstr(rm, 4)} {mp.nstr(rr, 4)}"
                )
                full.write(line + "\n")
                true_fits = all(
                    abs(v) < (1e300 if dt == torch.float64 else 1e37) for v in (rl, rm, rr)
                )
                bad = None
                if not math.isfinite(loss) and true_fits:
                    nonfin_loss += 1
                    bad = "loss not finite"
                if (not math.isfinite(gm) or not math.isfinite(gr)) and true_fits:
                    nonfin_grad += 1
                    bad = (bad + ", " if bad else "") + "gradient not finite"
                elif math.isfinite(gm) and math.isfinite(gr):
                    es = [
                        float(abs(mp.mpf(g) - r) / abs(r))
                        for g, r in ((gm, rm), (gr, rr))
                        if abs(r) > 1e-30
                    ]
                    if es and max(es) > 1e-3:
                        wrong += 1
                        bad = f"gradient finite but wrong (rel err {max(es):.0e})"
                if bad:
                    examples.append(
                        f"       m={m:g} s={sf:.2e} y={y:g}: {bad}; loss {loss:.3e} (true {mp.nstr(rl, 4)}), dm {gm:.3e} (true {mp.nstr(rm, 4)}), draw_s {gr:.3e} (true {mp.nstr(rr, 4)})"
                    )
            print(
                f"{head}: of {len(EXT)} cases, loss not finite {nonfin_loss}, gradient not finite {nonfin_grad}, gradient finite but wrong by >1e-3 {wrong}"
            )
            for e in examples[:40]:
                print(e)
full.close()
print()
for dt in (torch.float64, torch.float32):
    r = torch.tensor([-30.0, -50.0, -90.0, -100.0, -104.0, -110.0, -700.0, -750.0], dtype=dt)
    print(
        f"    softplus(raw) {str(dt).split('.')[1]} for raw = {r.tolist()}: {torch.nn.functional.softplus(r).tolist()}"
    )
print()

# -- 4. zero cells and empty batches through the nll
print("[4] nll with zero cells in the batch (target = log1p(y), y = [0, 0, 3, 120, 0])")
tgt = torch.log1p(torch.tensor([0.0, 0.0, 3.0, 120.0, 0.0]))
for form, pfn, sfn in (
    ("A", L.page_logpmf_A, L.stable_logpmf_A),
    ("B", L.page_logpmf_B, L.stable_logpmf_B),
):
    for dt in (torch.float64, torch.float32):
        raw = torch.tensor([[0.9, 1.7]] * 5, dtype=dt, requires_grad=True)
        p = L.activate(raw)
        loss = L.page_nll(pfn, p[..., 0], p[..., 1], tgt.to(dt))
        (g,) = torch.autograd.grad(loss, raw)
        print(
            f"   form {form} page nll   {str(dt).split('.')[1]}: loss {float(loss):.6f}  grad rows (m, raw_s): {g.tolist()}"
        )
    raw = torch.tensor([[0.9, 1.7]] * 5, dtype=torch.float32, requires_grad=True)
    loss = L.stable_nll(sfn, L.activate(raw), tgt)
    (g,) = torch.autograd.grad(loss, raw)
    print(
        f"   form {form} stable nll (float32 in, float64 inside): loss {float(loss):.6f}  grad rows: {g.tolist()}"
    )
print("   batch with NO cell >= 1:")
tgt0 = torch.zeros(4)
raw = torch.tensor([[0.9, 1.7]] * 4, requires_grad=True)
p = L.activate(raw)
print("   page  :", float(L.page_nll(L.page_logpmf_A, p[..., 0], p[..., 1], tgt0)))
l = L.stable_nll(L.stable_logpmf_A, p, tgt0)
(g,) = torch.autograd.grad(l, raw)
print("   stable:", float(l), "grad", g.abs().max().item())

# -- 5. does round(expm1(log1p(y))) give y back, when the target is stored in float32?
print("[5] round(expm1(float32 log1p(y))) == y ?")
for hi in (1e5, 3e5, 1e6, 3e6, 1e7, 1.6e7):
    y = torch.arange(1, int(hi) + 1, dtype=torch.float64)
    t32 = torch.log1p(y).float()
    back32 = torch.round(torch.expm1(t32))
    back64 = torch.round(torch.expm1(t32.double()))
    b32 = back32.double() != y
    b64 = back64 != y
    print(
        f"   y = 1..{hi:.0e}: wrong when expm1 is done in float32: {int(b32.sum())} (first y = {int(y[b32][0]) if b32.any() else '-'}); in float64: {int(b64.sum())} (first y = {int(y[b64][0]) if b64.any() else '-'})"
    )
