# ruff: noqa
"""Story #786: what the present second step costs: K delivered draws per month, drawn afterwards
from the saved numbers of the distribution (`to_cube_samples`), production shape, on the CPU."""

import time, statistics
import numpy as np, torch
from tests.train.conftest import loop_config
from views_hydranet.body.vocabulary import body_name
from views_hydranet.distributions import resolve_family
from views_hydranet.distributions.sampling import to_cube_samples

cfg = loop_config(body="nll_softplus_mixture_nb")
fam = resolve_family(body_name(cfg).distribution)
T, H, W, n_reg = 36, 360, 720, 3
rng = np.random.default_rng(0)
params = rng.random((T, n_reg * fam.n_params, H, W), dtype=np.float32) * 0.5 + 0.05
gate = rng.random((T, H, W, n_reg), dtype=np.float32)
for K in (1, 4, 16):
    times = []
    for _ in range(3):
        g = torch.Generator().manual_seed(1)
        t0 = time.perf_counter()
        to_cube_samples(
            params,
            fam,
            K,
            g,
            n_reg,
            gate=gate,
            composition="threshold_gate",
            threshold=0.14,
            pass_index=0,
        )
        times.append(time.perf_counter() - t0)
    print(
        f"K={K:2d}: {statistics.median(times):6.1f} s for the 36 months of one pass ({statistics.median(times) / 36:.3f} s per month)"
    )
