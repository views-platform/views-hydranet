# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import numpy as np, torch
from views_hydranet.distributions.negative_binomial import NegativeBinomialFamily
from views_hydranet.distributions.truncated_negative_binomial import TruncatedNBFamily
from views_hydranet.distributions.sampling import to_cube_samples

g = torch.Generator().manual_seed(0)
# one target, a 2x2 grid, one month. mu far beyond anything real, theta ordinary.
for mu in (1e15, 1e18, 1e20, 1e30):
    p = torch.tensor([mu, 5.0]).view(1, 2, 1, 1).expand(1, 2, 2, 2).contiguous()
    for name, fam in (("nb", NegativeBinomialFamily()), ("truncated_nb", TruncatedNBFamily())):
        gate = np.ones((1, 2, 2, 1), dtype=np.float32)
        cube = to_cube_samples(p, fam, 4, g, 1, gate=gate, composition="soft_gate")
        counts = np.expm1(cube)
        print(
            f"mu={mu:g} {name:13s} mean()={fam.mean(p.permute(0, 2, 3, 1))[0, 0, 0].item():.3g}  delivered counts: "
            f"min={np.nanmin(counts):.4g} max={np.nanmax(counts):.4g} n_nan={int(np.isnan(counts).sum())} of {counts.size}"
        )
