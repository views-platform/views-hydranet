# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import torch, math
from views_hydranet.distributions.truncated_negative_binomial import TruncatedNBFamily

f = TruncatedNBFamily()


def exact(mu, th):  # E[Y|Y>0] = mu / (1 - (th/(th+mu))^th), float64
    return mu / (-math.expm1(-th * math.log1p(mu / th)))


for mu, th in [
    (1e-3, 1.0),
    (1e-6, 1.0),
    (1e-7, 1.0),
    (1e-9, 1.0),
    (1e-9, 0.01),
    (1e-7, 1e-7),
    (1e-5, 3.6e-6),
]:
    p = torch.tensor([[mu, th]], dtype=torch.float32)
    print(
        f"mu={mu:g} theta={th:g}: family.mean() = {f.mean(p).item():.6g}   exact E[Y|Y>0] = {exact(mu, th):.6g}"
    )
