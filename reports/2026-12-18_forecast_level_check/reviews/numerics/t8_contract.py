# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 8: the corrected pseudocode as a class, exercised the way the package calls a family."""

import math, torch
import lnproto as L, exact
from family_proto import LognormalSizeProto

torch.manual_seed(0)
B, H, W, n_reg = 2, 12, 16, 3
for form in ("A", "B"):
    fam = LognormalSizeProto(form)
    raw = torch.stack(
        [
            torch.empty(B, H, W, n_reg).uniform_(-20, 3),
            torch.empty(B, H, W, n_reg).uniform_(-2, 4),
        ],
        dim=-1,
    ).requires_grad_(True)  # float32
    params = fam.activate(raw)
    y = torch.zeros(B, H, W, n_reg)
    y.view(-1)[torch.randperm(y.numel())[:40]] = torch.floor(
        torch.exp(torch.empty(40).uniform_(0, 12))
    )
    target = torch.log1p(y)
    loss = fam.nll(params, target)
    (g,) = torch.autograd.grad(loss, raw)
    masked = L.stable_nll(fam.log_pmf, fam.activate(raw), target)
    (g2,) = torch.autograd.grad(masked, raw)
    print(
        f"form {form}: activate {tuple(raw.shape)} -> {tuple(params.shape)} {params.dtype}; nll scalar {loss.shape == torch.Size([])} {loss.dtype} = {float(loss):.6f};"
        f" grad finite {bool(torch.isfinite(g).all())}, zero on y = 0 cells {bool((g[y == 0] == 0).all())}; same as masked version: loss {abs(float(loss) - float(masked)):.1e}, grad {float((g - g2).abs().max()):.1e}"
    )
    wgt = (torch.rand(B, H, W, n_reg) > 0.5).float()
    for den in ("positives", "all_cells"):
        f2 = LognormalSizeProto(form, body_nll_denominator=den)
        print(
            f"   denominator {den}: no weight {float(f2.nll(fam.activate(raw), target)):.6f}, with a 0/1 weight {float(f2.nll(fam.activate(raw), target, weight=wgt)):.6f}"
        )
    l0 = fam.nll(fam.activate(raw), torch.zeros(B, H, W, n_reg))
    (g0,) = torch.autograd.grad(l0, raw)
    print(f"   no cell with y >= 1: loss {float(l0)}, grad max {float(g0.abs().max())}")
    # the call pattern of HydraNetInference._sample_feedback: reg [B, n_reg*npar, H, W]
    reg = (
        params.detach().permute(0, 3, 4, 1, 2).reshape(B, n_reg * 2, H, W)
    )  # channel order: (m, s) per target
    gen = torch.Generator().manual_seed(4)
    draws = torch.stack(
        [
            fam.sample(reg[:, j * 2 : (j + 1) * 2].permute(0, 2, 3, 1), 1, gen).squeeze(-1)
            for j in range(n_reg)
        ],
        dim=1,
    )
    gen = torch.Generator().manual_seed(4)
    draws2 = torch.stack(
        [
            fam.sample(reg[:, j * 2 : (j + 1) * 2].permute(0, 2, 3, 1), 1, gen).squeeze(-1)
            for j in range(n_reg)
        ],
        dim=1,
    )
    fed = torch.log1p(draws.clamp(min=0.0))
    print(
        f"   sample via the feedback call pattern: {tuple(draws.shape)} {draws.dtype}; all >= 1 {bool((draws >= 1).all())}; whole numbers {bool((draws == torch.floor(draws)).all())};"
        f" finite {bool(torch.isfinite(draws).all())}; seeded repeat identical {bool(torch.equal(draws, draws2))}; fed-back log1p finite {bool(torch.isfinite(fed).all())}; largest draw {float(draws.max()):.3g}"
    )
    k5 = fam.sample(params.detach(), 5, torch.Generator().manual_seed(1))
    cont = fam.sample(params.detach(), 5, torch.Generator().manual_seed(1), whole=False)
    print(
        f"   sample k=5: {tuple(k5.shape)}; continuous variant: min {float(cont.min()):.6f} (form A must be >= 1), floor(cont) + {'1' if form == 'B' else '0'} == whole: {bool(torch.equal(torch.floor(cont.double()).float() + (1 if form == 'B' else 0), k5))}"
    )
    mu = fam.mean(params.detach())
    pp = fam.prob_positive(params.detach())
    print(
        f"   mean {tuple(mu.shape)}, prob_positive {tuple(pp.shape)} all ones {bool((pp == 1).all())}"
    )
    for m, s in ((0.9, 1.9), (-2.7, 2.9), (-18.0, 4.9), (5.0, 0.3), (-40.0, 6.0), (8.0, 3.0)):
        got = float(fam.mean(torch.tensor([[m, s]], dtype=torch.float64))[0])
        ex = exact.stats(form, m, s)["mean"]
        print(
            f"      mean({m}, {s}) with 100 terms + remainder: {got:.10g}, exact {ex:.10g}, relative gap {abs(got - ex) / ex:.1e}"
        )
    bias = fam.initial_raw_bias()
    print(
        f"   initial_raw_bias(): {bias.tolist()} {bias.dtype} shape {tuple(bias.shape)} -> activate gives {fam.activate(bias).tolist()}"
    )
