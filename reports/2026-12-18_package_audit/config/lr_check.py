# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import torch, torch.nn as nn, warnings

warnings.filterwarnings("ignore")
from views_hydranet.utils.utils import choose_scheduler
import views_hydranet

print(views_hydranet.__file__)
for lr in (1e-3, 1e-1, 1e-6):
    for wd, ic in ((32, 3), (32, 5), (64, 3)):
        net = nn.Conv2d(1, 1, 1)
        cfg = dict(
            learning_rate=lr,
            weight_decay=0.1,
            scheduler="WarmupDecay",
            window_dim=wd,
            input_channels=ic,
            warmup_steps=100,
        )
        opt, sch = choose_scheduler(cfg, net)
        seq = [opt.param_groups[0]["lr"]]
        for lesson in range(299):
            opt.step()
            sch.step()
            seq.append(opt.param_groups[0]["lr"])
        print(
            f"learning_rate={lr:g} window_dim={wd} input_channels={ic}: lesson1={seq[0]:.3e} lesson100={seq[99]:.3e} peak={max(seq):.3e} lesson300={seq[-1]:.3e}"
        )
# second param group added after scheduler creation (log_vars)
net = nn.Conv2d(1, 1, 1)
cfg = dict(
    learning_rate=1e-3,
    weight_decay=0.1,
    scheduler="WarmupDecay",
    window_dim=32,
    input_channels=3,
    warmup_steps=100,
)
opt, sch = choose_scheduler(cfg, net)
p = nn.Parameter(torch.zeros(6))
opt.add_param_group({"params": [p], "weight_decay": 0.0})
for _ in range(50):
    opt.step()
    sch.step()
print("two groups after 50 lessons:", [g["lr"] for g in opt.param_groups])
# other scheduler values
for s in ("plateau", "warmup_decay", "none", "cosine"):
    net = nn.Conv2d(1, 1, 1)
    cfg["scheduler"] = s
    opt, sch = choose_scheduler(cfg, net)
    try:
        opt.step()
        if sch is not None:
            sch.step()
        print(s, "->", type(sch).__name__, "ok")
    except Exception as e:
        print(s, "->", type(sch).__name__, "step() raises", type(e).__name__, str(e)[:80])
