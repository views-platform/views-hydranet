# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
import torch, numpy as np
from scipy.stats import norm

# (1) a float64 sample fed to a float32 network
a = torch.zeros(1, 3, 4, 4, dtype=torch.float64)
b = torch.zeros(1, 2, 4, 4, dtype=torch.float32)
c = torch.cat([a, b], 1)
print("cat(float64 sample, float32 statics) ->", c.dtype)
conv = torch.nn.Conv2d(5, 1, 1)
try:
    conv(c)
    print("float32 conv accepted float64 input")
except RuntimeError as e:
    print("float32 conv on float64 input raises:", str(e)[:90])
# (2) float32 uniform: how often exactly 0, and the smallest non-zero value
g = torch.Generator().manual_seed(0)
u = torch.rand(200_000_000 // 4, generator=g)
print(
    "float32 torch.rand: draws",
    u.numel(),
    "exact zeros",
    int((u == 0).sum()),
    "smallest non-zero",
    float(u[u > 0].min()),
)
print(
    "log(0) path: exp(m - s*ndtri(exp(log(0)+c))) =",
    float(
        torch.exp(
            torch.tensor(1.0)
            - 2.0 * torch.special.ndtri(torch.exp(torch.log(torch.tensor(0.0)) - 1.7))
        )
    ),
)
# (3) share of the lognormal mean that lies above the upper 2^-24 quantile, by spread s
for s in (1.0, 2.0, 3.0, 4.89):
    z = norm.isf(2.0**-24)
    print(f"s={s}: share of E[Z] above the 2^-24 upper quantile = {norm.sf(z - s):.4f}")
# (4) float32 cube: log1p then expm1 of a whole number
for y in (1.0, 2.0, 7.0, 1000.0, 123457.0, 3.0e7):
    r = float(np.expm1(np.log1p(np.float32(y)).astype(np.float32)))
    print(f"y={y:.0f} -> float32 log1p -> expm1 = {r!r}")
