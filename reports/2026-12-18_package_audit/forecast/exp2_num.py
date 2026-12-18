# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import numpy as np, torch
from views_hydranet.distributions.nb_core import NBCore
from views_hydranet.distributions.negative_binomial import NegativeBinomialFamily
from views_hydranet.distributions.truncated_negative_binomial import TruncatedNBFamily

print("== A. drift guard: largest finite float32 after log1p ==")
m = torch.tensor(torch.finfo(torch.float32).max)
print("log1p(float32 max) =", torch.log1p(m).item(), " -> thresholds are 100 and 500")
print(
    "softplus(raw) for raw=1e30 (float32):",
    torch.nn.functional.softplus(torch.tensor(1e30)).item(),
)

print("== B. float32 log1p -> expm1 round trip of whole-number draws ==")
for lo, hi in [
    (1, 100),
    (100, 1000),
    (1000, 10000),
    (10000, 100000),
    (100000, 1000000),
    (10**6, 10**7),
]:
    n = torch.arange(lo, hi, max(1, (hi - lo) // 50000), dtype=torch.float32)
    back = np.expm1(torch.log1p(n).numpy())  # exactly what the cube + inverse_transform_volume do
    assert back.dtype == np.float32
    err = np.abs(back - n.numpy())
    print(
        f"counts {lo:>8}..{hi:<8}: share not a whole number {np.mean(back != np.round(back)):.3f}, "
        f"share != drawn value {np.mean(back != n.numpy()):.3f}, largest error {err.max():.3g}"
    )
for v in (1, 2, 3, 7, 25, 1000, 12345, 250000):
    x = torch.tensor([float(v)], dtype=torch.float32)
    print("   drawn", v, "-> delivered", repr(float(np.expm1(torch.log1p(x).numpy())[0])))

print("== C. poisson / NB sampler at extreme parameters ==")
g = torch.Generator().manual_seed(0)
for lam in (1e7, 1e10, 1e20, 3e38, float("inf"), float("nan")):
    try:
        print("  torch.poisson(lam=%g) ->" % lam, torch.poisson(torch.tensor([lam]), generator=g))
    except Exception as e:
        print("  torch.poisson(lam=%g) raised" % lam, type(e).__name__, e)
for mu, th in [(1e30, 1e-6), (3e38, 1.0), (0.0, 0.0), (1e-9, 1e-9), (5.0, 0.0)]:
    p = torch.tensor([[mu, th]], dtype=torch.float32)
    try:
        s = NegativeBinomialFamily().sample(p, 5, g)
        print(f"  nb.sample(mu={mu:g}, theta={th:g}) -> {s.tolist()}")
    except Exception as e:
        print(f"  nb.sample(mu={mu:g}, theta={th:g}) raised", type(e).__name__, e)

print("== D. nb_core floor: does clamp_min(1e-6) change the drawn distribution? ==")
g = torch.Generator().manual_seed(1)
n = 2_000_000
for mu, th in [(0.0, 1.0), (1e-9, 1.0), (50.0, 0.0), (50.0, 1e-9), (50.0, 1e-7)]:
    p = torch.tensor([[mu, th]], dtype=torch.float32).expand(n, 2)
    s = NBCore.sample(p[:, 0], p[:, 1], 1, g)
    print(
        f"  mu={mu:g} theta={th:g}: share>0 = {(s > 0).float().mean().item():.3e}, mean = {s.mean().item():.4g}, max = {s.max().item():.4g}"
    )

print("== E. truncated_nb: sampler vs its own mean ==")
fam = TruncatedNBFamily()
for mu, th in [(0.05, 0.044), (1e-3, 1e-3), (1e-4, 3.6e-6), (5.0, 0.5)]:
    p = torch.tensor([[mu, th]], dtype=torch.float32).expand(400000, 2)
    s = fam.sample(p, 1, g)
    print(
        f"  mu={mu:g} theta={th:g}: mean() says {fam.mean(p[:1]).item():.4g}; mean of 400k draws {s.mean().item():.4g}; share exactly 1: {(s == 1).float().mean().item():.3f}"
    )
