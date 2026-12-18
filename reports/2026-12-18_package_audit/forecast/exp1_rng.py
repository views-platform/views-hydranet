# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
"""Run the real predict() + the real family loop of generate_posterior_samples on a toy model.
Question A: is the delivered draw for (pass 0, month 1) the SAME numbers as the fed-back sample?
Question B: for all other (pass, month): are delivered draws different from the fed-back sample?
"""

import sys, types
import numpy as np, torch
from collections import namedtuple
import views_hydranet, inspect

print("package from:", views_hydranet.__file__)
from views_hydranet.utils.hydranet_inference import HydraNetInference
from views_hydranet.distributions.sampling import to_cube_samples

Out = namedtuple("Out", "reg cls h_next")
H = W = 12


class Toy(torch.nn.Module):
    def __init__(self, dist):
        super().__init__()
        self.output_distribution = dist
        self.base = 8
        self.w = torch.nn.Parameter(torch.tensor(0.3))

    def init_hTtime(self, hidden_channels, H, W):
        return torch.zeros((1, hidden_channels, H, W))

    def forward(self, x, h):
        # params: (mu, theta) per target, positive. depends on input so that feedback matters
        s = x[:, :3]
        mu = torch.nn.functional.softplus(2.0 + s + 0.1 * h[:, :3])
        theta = torch.nn.functional.softplus(torch.ones_like(s) * 0.5)
        reg = torch.stack([mu, theta], dim=2).reshape(1, 6, *s.shape[-2:])
        cls = s * 0.5 + 0.2
        return Out(reg, cls, h * 0.9 + 0.1 * s.mean())


def run(dist, comp, K, seed=42, D=3, T=5):
    cfg = dict(
        features=["a", "b", "c"],
        regression_targets=["a", "b", "c"],
        classification_targets=["x", "y", "z"],
        static_channels=[],
        time_steps=T,
        steps=list(range(1, T + 1)),
        torch_seed=seed,
        n_posterior_samples=D,
        n_head_samples=K,
        forecast_composition=comp,
    )
    inf = HydraNetInference(Toy(dist), cfg, device="cpu")
    fed = {}
    orig = inf._sample_feedback
    state = {"d": None, "step": 0}

    def spy(reg, prob, gen):
        out = orig(reg, prob, gen)
        fed[(state["d"], state["step"])] = out.clone()
        state["step"] += 1
        return out

    inf._sample_feedback = spy
    torch.manual_seed(0)
    full = torch.log1p(torch.poisson(torch.ones(1, 6, 3, H, W) * 2.0))
    origin = 5
    gen = torch.Generator(device="cpu").manual_seed(seed)
    res = {}
    with torch.no_grad():
        for d in range(D):
            state["d"], state["step"] = d, 0
            params, prob = inf.predict(
                full, origin, d, feature_names=["a", "b", "c"], return_params=True
            )
            cube = to_cube_samples(
                params,
                inf._family,
                K,
                gen,
                3,
                gate=prob.transpose(0, 2, 3, 1),
                composition=comp,
                threshold=None,
                pass_index=d,
            )
            for t in range(T):
                fb = fed[(d, t)][0].permute(1, 2, 0).numpy()  # [H,W,n_reg] log1p
                for k in range(K):
                    res[(d, t, k)] = (
                        np.array_equal(cube[t, :, :, :, k], fb),
                        float(np.mean(cube[t, :, :, :, k] == fb)),
                    )
    return res


for dist in ("nb", "truncated_nb"):
    for K in (1, 2):
        r = run(dist, "soft_gate", K)
        same = [k for k, v in r.items() if v[0]]
        print(
            f"{dist} soft_gate K={K}: (pass, step, col) where delivered draw == fed-back sample exactly: {same}"
        )
        print(
            "   share of cells equal, pass0 step0 col0:",
            r[(0, 0, 0)][1],
            "| pass0 step1:",
            round(r[(0, 1, 0)][1], 3),
            "| pass1 step0:",
            round(r[(1, 0, 0)][1], 3),
        )
