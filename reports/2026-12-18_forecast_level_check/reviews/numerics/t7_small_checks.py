# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 7: small checks of statements on the page (section 2, 3, 5, 6)."""

import math
import numpy as np, torch, mpmath as mp
import ref, exact, lnproto as L

SETS = [(0.9, 1.9), (-2.7, 2.9), (-18.0, 4.9), (5.0, 0.3), (-40.0, 6.0), (8.0, 3.0)]
print(
    "[1] section 3 'pull' formulas for form A (density limit) against the exact gradient of -log f_A"
)
print(
    "    page: d/dm = [lambda(m/s) - u(y)]/s ;  d/ds = [1 - u(y)^2]/s - (m/s^2) lambda(m/s).  relative gap:"
)
for m, s in SETS:
    row = []
    for y in (1, 10, 100, 10_000, 300_000):
        gm, gs = ref.grad("A", m, s, y)
        m_, s_ = mp.mpf(m), mp.mpf(s)
        lam = ref.phi(m_ / s_) / ref.SN(-m_ / s_)
        u = ref.u_of(mp.mpf(y), m_, s_)
        pm, ps = (lam - u) / s_, (1 - u * u) / s_ - (m_ / s_**2) * lam
        row.append(
            f"y={y:g}: dm {float(abs(pm + gm) / abs(gm)):.1e} ds {float(abs(ps + gs) / abs(gs)):.1e}"
        )
    print(f"    ({m:6.1f},{s:4.1f}) " + " | ".join(row))

print("[2] NB comparison: d(-log NB)/d(log mu) = -(y - mu) theta/(theta + mu), autograd check")
for mu, th, y in ((3.0, 0.5, 10.0), (50.0, 0.01, 4000.0), (0.2, 2.0, 0.0)):
    lm = torch.tensor(math.log(mu), dtype=torch.float64, requires_grad=True)
    t = torch.tensor(th, dtype=torch.float64)
    mu_t = torch.exp(lm)
    lp = torch.distributions.NegativeBinomial(
        total_count=t, probs=mu_t / (mu_t + t), validate_args=False
    ).log_prob(torch.tensor(y, dtype=torch.float64))
    (g,) = torch.autograd.grad(-lp, lm)
    print(
        f"    mu={mu}, theta={th}, y={y}: autograd {float(g):.10g}, formula {-(y - mu) * th / (th + mu):.10g}"
    )

print("[3] section 6: S(1) = Phi(m/s) for the fitted form A numbers")
for m, s, page in ((-2.67, 2.86, 0.175), (-2.65, 2.63, 0.156), (-18.05, 4.89, 0.00011)):
    print(f"    ({m}, {s}): Phi(m/s) = {float(ref.SN(-mp.mpf(m) / mp.mpf(s))):.6f} (page: {page})")

print(
    "[4] mean(): sum of P(y >= k) for k <= K0 plus the remainder  E[(Z-K)+] + S(K)/2 + phi(u(K))/(12 s K), K = K0+1"
)
print(
    "    relative error of the mean against K0 = 2,000,000; and of the shortcuts E[Z|Z>=1] - 1/2 (A), E[Z] + 1/2 (B)"
)
for form in ("A", "B"):
    for m, s in SETS:
        ex = exact.stats(form, m, s)
        m_, s_ = mp.mpf(m), mp.mpf(s)
        S1 = ref.SN(-m_ / s_)
        row = []
        for K0 in (1, 10, 100, 1000):
            part = sum(ref.SN(ref.u_of(mp.mpf(k), m_, s_)) for k in range(1, K0 + 1))
            tot = (
                (part + exact.tail_sum(m, s, K0)) / S1
                if form == "A"
                else 1 + part + exact.tail_sum(m, s, K0)
            )
            row.append(f"K0={K0}: {float(abs(tot - ex['mean']) / ex['mean']):.1e}")
        short = ex["EZ"] - 0.5 if form == "A" else ex["EZ"] + 0.5
        print(
            f"    form {form} ({m:6.1f},{s:4.1f}) E[y] = {ex['mean']:.8g}: "
            + " | ".join(row)
            + f" | shortcut: {abs(short - ex['mean']) / ex['mean']:.1e}"
        )
