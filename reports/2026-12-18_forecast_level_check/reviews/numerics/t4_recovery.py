# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 4: parameter recovery. 200,000 draws at known (m, s); minimise the loss with Adam through
activate() (m identity, s softplus); compare with a precise minimiser (L-BFGS) and with the truth."""

import math, sys
import numpy as np, torch, mpmath as mp
import lnproto as L, ref, exact

torch.set_default_dtype(torch.float64)
N = 200_000
REAL = [(0.9, 1.9), (-2.7, 2.9), (-18.0, 4.9)]
LOGPMF = {
    "A": L.stable_logpmf_A,
    "B": L.stable_logpmf_B,
    "C": L.logpdf_C,
    "Acont": L.stable_logpdf_Acont,
}


def draw(form, m, s, seed, n=N):
    g = torch.Generator().manual_seed(seed)
    mm, ss = torch.full((n,), m), torch.full((n,), s)
    if form == "A":
        return torch.floor(L.stable_sample_A(mm, ss, 1, g).squeeze(-1))
    if form == "Acont":
        return L.stable_sample_A(mm, ss, 1, g).squeeze(-1)
    return 1.0 + torch.floor(L.stable_sample_B(mm, ss, 1, g).squeeze(-1))


def compress(y):
    v, c = torch.unique(y, return_counts=True)
    return v, c.double()


def nll(form, raw, v, c, dtype=torch.float64):
    p = L.activate(raw)
    lp = LOGPMF[form](p[0].to(dtype).expand_as(v), p[1].to(dtype).expand_as(v), v.to(dtype))
    return -(lp * c.to(dtype)).sum() / c.sum().to(dtype)


def inv_sp(s):
    return s + math.log1p(-math.exp(-s))


def fit_adam(form, v, c, init=(0.0, 1.0), steps=5000, lr=0.05, dtype=torch.float64, trace=()):
    raw = torch.tensor([init[0], inv_sp(init[1])], dtype=dtype, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=lr)
    tr = {}
    for i in range(1, steps + 1):
        opt.zero_grad()
        loss = nll(form, raw, v, c, dtype)
        loss.backward()
        opt.step()
        if i in trace:
            p = L.activate(raw.detach())
            tr[i] = (float(p[0]), float(p[1]), float(loss))
    p = L.activate(raw.detach())
    return (
        float(p[0]),
        float(p[1]),
        float(nll(form, raw.detach(), v, c, dtype)),
        float(raw.grad.abs().max()),
        tr,
    )


def fit_lbfgs(form, v, c, init):
    raw = torch.tensor([init[0], inv_sp(init[1])], requires_grad=True)
    opt = torch.optim.LBFGS(
        [raw],
        lr=1.0,
        max_iter=2000,
        tolerance_grad=1e-13,
        tolerance_change=1e-16,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        l = nll(form, raw, v, c)
        l.backward()
        return l

    opt.step(closure)
    p = L.activate(raw.detach())
    return float(p[0]), float(p[1]), float(nll(form, raw.detach(), v, c))


def implied(form, m, s):
    """(mean, expected number above 1000 in N draws) of the fitted distribution."""
    if form in ("A", "B"):
        e = exact.stats(form, m, s)
        return e["mean"], N * e["gt"][1000]
    m_, s_ = mp.mpf(m), mp.mpf(s)
    S = lambda x: ref.SN(ref.u_of(mp.mpf(x), m_, s_))
    if form == "C":
        return float(mp.exp(m_ + s_ * s_ / 2)), float(N * S(1000))
    S1 = ref.SN(-m_ / s_)
    return float(mp.exp(m_ + s_ * s_ / 2) * ref.SN(-m_ / s_ - s_) / S1), float(N * S(1000) / S1)


def hessian_cov(form, m, s, v, c):
    raw = torch.tensor([m, s], requires_grad=True)  # natural (m, s) here, not raw

    def f(q):
        lp = LOGPMF[form](q[0].expand_as(v), q[1].expand_as(v), v)
        return -(lp * c).sum()

    H = torch.autograd.functional.hessian(f, raw)
    return torch.linalg.inv(H), H


print(
    f"[1] data drawn from the form itself, n = {N}. Adam: lr 0.05, 5000 full-batch steps, start (m, s) = (0, 1)."
)
print(
    "    'mean' = implied E[y]; '>1000' = expected number of values above 1,000 among 200,000.\n"
)
for form in ("A", "B"):
    for m, s in REAL:
        y = draw(form, m, s, seed=11)
        v, c = compress(y)
        tm, tn = implied(form, m, s)
        am, as_, al, ag, _ = fit_adam(form, v, c)
        lm, ls, ll = fit_lbfgs(form, v, c, (am, as_))
        truth_nll = float(nll(form, torch.tensor([m, inv_sp(s)]), v, c))
        fm, fn_ = implied(form, am, as_)
        qm, qn = implied(form, lm, ls)
        cov, H = hessian_cov(form, lm, ls, v, c)
        sd_m, sd_s = math.sqrt(cov[0, 0]), math.sqrt(cov[1, 1])
        corr = float(cov[0, 1] / (sd_m * sd_s))
        ev, evec = torch.linalg.eigh(cov)
        print(
            f"=== form {form}, truth (m, s) = ({m}, {s}); share of y = 1 in the data {float((y == 1).double().mean()):.4f}; largest value {float(y.max()):.4g}; values above 1,000 in the data: {int((y > 1000).sum())}; data mean {float(y.mean()):.5g}"
        )
        print(f"    truth  : nll {truth_nll:.8f} | mean {tm:.5g} | >1000 {tn:.4g}")
        print(
            f"    Adam   : (m, s) = ({am:.4f}, {as_:.4f}) | nll {al:.8f} | last |grad| {ag:.1e} | mean {fm:.5g} ({fm / tm:.3f} x truth) | >1000 {fn_:.4g} ({fn_ / tn:.3f} x truth)"
        )
        print(
            f"    L-BFGS : (m, s) = ({lm:.4f}, {ls:.4f}) | nll {ll:.8f} | mean {qm:.5g} ({qm / tm:.3f} x truth) | >1000 {qn:.4g} ({qn / tn:.3f} x truth)"
        )
        print(
            f"    curvature at the minimum: sd(m) {sd_m:.3f}, sd(s) {sd_s:.3f}, correlation {corr:+.4f};"
            f" best-determined direction ({float(evec[0, 0]):+.3f}, {float(evec[1, 0]):+.3f}) sd {math.sqrt(float(ev[0])):.4f};"
            f" worst ({float(evec[0, 1]):+.3f}, {float(evec[1, 1]):+.3f}) sd {math.sqrt(float(ev[1])):.3f}"
        )
        print(
            f"    combinations: m/s truth {m / s:.4f} fitted {lm / ls:.4f} | -m/s^2 truth {-m / s**2:.4f} fitted {-lm / ls**2:.4f}"
        )
    print()

print(
    "[2] form A at (-18, 4.9): 8 independent data sets of 200,000 (L-BFGS minimum of each), and Adam from 3 starts on the first"
)
m, s = -18.0, 4.9
tm, tn = implied("A", m, s)
rows = []
for seed in range(100, 108):
    v, c = compress(draw("A", m, s, seed))
    lm, ls, ll = fit_lbfgs("A", v, c, (-5.0, 3.0))
    qm, qn = implied("A", lm, ls)
    rows.append((lm, ls, qm / tm, qn / tn))
    print(
        f"    seed {seed}: (m, s) = ({lm:8.3f}, {ls:.3f}) | m/s {lm / ls:.3f} | -m/s^2 {-lm / ls**2:.4f} | mean {qm:.4g} ({qm / tm:.3f} x truth) | >1000 {qn:.4g} ({qn / tn:.3f} x truth)"
    )
r = np.array(rows)
print(
    f"    across the 8: m from {r[:, 0].min():.2f} to {r[:, 0].max():.2f}, s from {r[:, 1].min():.2f} to {r[:, 1].max():.2f}, mean ratio {r[:, 2].min():.3f} to {r[:, 2].max():.3f}, >1000 ratio {r[:, 3].min():.3f} to {r[:, 3].max():.3f}"
)
v, c = compress(draw("A", m, s, 100))
for init in ((0.0, 1.0), (-2.7, 2.9), (-30.0, 6.0)):
    for steps in (5000, 50000):
        am, as_, al, ag, _ = fit_adam("A", v, c, init=init, steps=steps)
        fm, fn_ = implied("A", am, as_)
        print(
            f"    Adam start {init}, {steps} steps: (m, s) = ({am:8.3f}, {as_:.3f}) | nll {al:.8f} | last |grad| {ag:.1e} | mean {fm / tm:.3f} x truth | >1000 {fn_ / tn:.3f} x truth"
        )
print()

print("[3] form C (plain lognormal density) fitted to WHOLE-NUMBER data drawn from form A or B")
print("    its minimum is in closed form: m = mean(ln y), s = sd(ln y).")
for src in ("A", "B"):
    for m, s in REAL:
        y = draw(src, m, s, seed=11)
        v, c = compress(y)
        ly = torch.log(y)
        cm, cs = float(ly.mean()), float(ly.std(unbiased=False))
        a64 = fit_adam("C", v, c, dtype=torch.float64)
        a32 = fit_adam("C", v, c, dtype=torch.float32)
        tm, tn = implied(src, m, s)
        fm, fn_ = implied("C", cm, cs)
        below1 = float(ref.SN(mp.mpf(cm) / mp.mpf(cs)))
        print(
            f"=== data from form {src} ({m}, {s}); share y = 1: {float((y == 1).double().mean()):.4f}; data mean {float(y.mean()):.5g}; above 1,000 in data: {int((y > 1000).sum())}"
        )
        print(
            f"    closed form (m, s) = ({cm:.4f}, {cs:.4f}) | Adam float64 ({a64[0]:.4f}, {a64[1]:.4f}) | Adam float32 ({a32[0]:.4f}, {a32[1]:.4f})"
        )
        print(
            f"    implied by the fitted C: mean {fm:.5g} ({fm / tm:.3f} x true E[y] {tm:.5g}) | >1000: {fn_:.4g} ({fn_ / tn:.3f} x true {tn:.4g}) | share of draws below 1: {below1:.4f} | share of draws in [1, 2): {float(ref.SN(-mp.mpf(cm) / mp.mpf(cs)) - ref.SN((mp.log(2) - mp.mpf(cm)) / mp.mpf(cs))):.4f}"
        )
print()
