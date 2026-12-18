# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 4b (continuous form A loss): parameter recovery. 200,000 draws at known (m, s); minimise the loss with Adam through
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
    "[4] continuous form A loss (lognormal density cut at 1) fitted to (a) its own continuous draws, (b) whole numbers from A, (c) whole numbers from B"
)
print(
    "    (a): Adam 5,000 steps and L-BFGS. (b), (c): Adam, 80,000 steps, path shown; the data are whole numbers, many equal to 1 (ln y = 0, the cut itself)"
)
for m, s in REAL:
    y = draw("Acont", m, s, seed=11)
    v, c = y, torch.ones_like(y)
    tm, tn = implied("Acont", m, s)
    am, as_, al, ag, _ = fit_adam("Acont", v, c, steps=5000)
    lm, ls, ll = fit_lbfgs("Acont", v, c, (am, as_))
    fm, fn_ = implied("Acont", lm, ls)
    am_, an_ = implied("Acont", am, as_)
    print(
        f"=== (a) continuous draws, truth ({m}, {s}): Adam ({am:.3f}, {as_:.3f}) nll {al:.7f}, mean {am_ / tm:.3f} x truth | L-BFGS ({lm:.3f}, {ls:.3f}) nll {ll:.7f} | mean {fm:.5g} ({fm / tm:.3f} x truth {tm:.5g}) | >1000 {fn_:.4g} ({fn_ / tn:.3f} x truth {tn:.4g})"
    )
for src, label in (("A", "(b) whole numbers from form A"), ("B", "(c) whole numbers from form B")):
    for m, s in REAL:
        y = draw(src, m, s, seed=11)
        v, c = compress(y)
        ly = torch.log(y)
        cvl = float(ly.std(unbiased=False) / ly.mean())
        tm, tn = implied(src, m, s)
        tr_steps = (1000, 5000, 20000, 80000)
        am, as_, al, ag, tr = fit_adam("Acont", v, c, steps=80000, trace=tr_steps)
        fm, fn_ = implied("Acont", am, as_)
        print(f"=== {label}, truth ({m}, {s}); sd(ln y)/mean(ln y) = {cvl:.4f}")
        print(
            "    Adam path (m, s, nll): "
            + " | ".join(
                f"{k}: ({tr[k][0]:.2f}, {tr[k][1]:.3f}, {tr[k][2]:.6f})" for k in tr_steps
            )
            + f" | last |grad| {ag:.1e}"
        )
        print(
            f"    at 80,000 steps: m/s {am / as_:.3f}, -m/s^2 {-am / as_**2:.4f}, 1/mean(ln y) {1 / float(ly.mean()):.4f} | implied mean {fm:.5g} ({fm / tm:.3f} x truth {tm:.5g}) | >1000 {fn_:.4g} ({fn_ / tn:.3f} x truth {tn:.4g})"
        )
