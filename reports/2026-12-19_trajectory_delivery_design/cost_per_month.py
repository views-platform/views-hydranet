# ruff: noqa
"""Story #786: what does a forecast month cost with B trajectories carried as a batch?

Production shape: 360 x 720 cells, 3 inputs, 32 hidden channels, UpsampleConv2, mixture NB body,
threshold gate. Untrained weights (cost does not depend on the weights). Timings are interleaved
over the batch sizes and repeated, because a laptop GPU throttles.
"""

import sys, time, statistics
import torch
from tests.train.conftest import loop_config
from views_hydranet.utils.utils import choose_model
from views_hydranet.distributions import resolve_family
from views_hydranet.distributions.composition import compose_samples
from views_hydranet.body.vocabulary import body_name

dev = torch.device(sys.argv[1])
H, W = 360, 720
cfg = loop_config(
    model="UpsampleConv2",
    body="nll_softplus_mixture_nb",
    forecast_composition="threshold_gate",
    gate_threshold=0.14,
    input_channels=3,
    total_hidden_channels=32,
    dropout_rate=0.125,
)
torch.manual_seed(0)
model = choose_model(cfg, dev).float().eval()
model.set_locked_dropout(True)
fam = resolve_family(body_name(cfg).distribution)
npar = fam.n_params
sizes = [1, 2, 4, 8] + ([16] if dev.type == "cuda" else [])


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize()


def step(B, x, h):
    """One forecast month for B trajectories: network on `dev`, draw and compose on the CPU."""
    t0 = time.perf_counter()
    out = model(x, h)
    sync()
    t1 = time.perf_counter()
    reg = out.reg.detach().to("cpu")
    prob = torch.sigmoid(out.cls).detach().to("cpu")
    gen = torch.Generator().manual_seed(1)
    draws = torch.stack(
        [
            fam.sample(reg[:, j * npar : (j + 1) * npar].permute(0, 2, 3, 1), 1, gen).squeeze(-1)
            for j in range(3)
        ],
        dim=1,
    )
    cube = compose_samples(
        draws.permute(0, 2, 3, 1).unsqueeze(-1),
        prob[:, :3].permute(0, 2, 3, 1),
        "threshold_gate",
        0.14,
        gen,
    )
    fb = torch.log1p(cube.squeeze(-1).permute(0, 3, 1, 2)).to(dev)
    sync()
    t2 = time.perf_counter()
    return t1 - t0, t2 - t1, out.h_next, fb


net, draw, mem, too_big = {B: [] for B in sizes}, {B: [] for B in sizes}, {}, set()
with torch.no_grad():
    for rep in range(7):
        for B in sizes:
            if B in too_big:
                continue
            model.reset_locked_dropout()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            try:
                x = torch.rand(B, 3, H, W, device=dev) * 0.05
                h = (
                    model.init_hTtime(model.base, H, W)
                    .float()
                    .to(dev)
                    .expand(B, -1, -1, -1)
                    .contiguous()
                )
                for i in range(4):  # 4 months; the first is a warm-up
                    a, b, h, x = step(B, x, h)
                    if i and rep:
                        net[B].append(a)
                        draw[B].append(b)
                if dev.type == "cuda":
                    mem[B] = torch.cuda.max_memory_allocated() / 2**30
            except torch.OutOfMemoryError:
                too_big.add(B)
                net[B].clear()
                draw[B].clear()
            x = h = None
            if dev.type == "cuda":
                torch.cuda.empty_cache()
sizes = [B for B in sizes if B not in too_big]
print("did not fit in GPU memory:", sorted(too_big))
print(f"device {dev}; seconds per forecast month, median of {len(net[1])} (min-max)")
for B in sizes:
    n, d = statistics.median(net[B]), statistics.median(draw[B])
    print(
        f"  B={B:2d}  network {n:6.3f} ({min(net[B]):.3f}-{max(net[B]):.3f})  draw on CPU {d:6.3f} ({min(draw[B]):.3f}-{max(draw[B]):.3f})"
        f"  network per trajectory {n / B:6.3f}"
        + (f"  peak GPU memory {mem[B]:.2f} GiB" if mem else "")
    )
