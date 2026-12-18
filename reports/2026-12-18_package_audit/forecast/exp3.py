# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import numpy as np, torch

for v in (1e30, 1e38, 3e38, 3.4e38, float(torch.finfo(torch.float32).max)):
    t = torch.tensor([v], dtype=torch.float32)
    print(
        v,
        "torch.log1p ->",
        torch.log1p(t).item(),
        "| np.log1p ->",
        float(np.log1p(t.numpy())[0]),
        "| finite input:",
        bool(torch.isfinite(t)),
    )
# largest finite float32 x with finite torch.log1p
xs = torch.tensor(np.float32(3.4028235e38)) * torch.linspace(0.4, 1.0, 13)
print([(float(x), float(torch.log1p(x))) for x in xs])
# what the drift guard sees for an nb mean (soft_gate): log1p(gate*mu)
print(
    "expm1 float32 overflow threshold:",
    [(x, float(np.expm1(np.float32(x)))) for x in (88.0, 88.7, 88.73, 89.0)],
)
# poisson overflow threshold
g = torch.Generator().manual_seed(0)
for lam in (1e15, 1e17, 5e18, 9e18, 9.3e18, 1e19):
    print(
        "poisson", lam, torch.poisson(torch.tensor([lam], dtype=torch.float32), generator=g).item()
    )
# what the two paths do with an overflowed draw
d = torch.tensor([-9.223372036854776e18])
print(
    "delivered path log1p(draw):",
    torch.log1p(d).item(),
    "| feedback path log1p(draw.clamp(min=0)):",
    torch.log1p(d.clamp(min=0.0)).item(),
)
