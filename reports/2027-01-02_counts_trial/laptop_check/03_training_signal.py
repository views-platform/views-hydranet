"""Part 2: how much of the training signal each column and the chance of deaths get, for a window
with and without the cell of 200,000, in counts and in log1p; and how many gate values of the
memory are saturated. One process per transformation: python 03_training_signal.py identity|log1p"""

import sys

from common import COUNTS, GATES, GIANT, GRID, N_TRAIN, WINDOW, config, made_up_data, volume

import numpy as np
import torch

import views_hydranet.train.training_engine as engine
from views_hydranet.utils.volume_sampler import VolumeSampler

T = sys.argv[1]
cfg = config(T)
_, _, _, handler = volume(made_up_data(), cfg)
train_handler = handler.slice_time(0, N_TRAIN)
dev = torch.device("cpu")
TASKS = COUNTS + GATES


def window(r0, c0):
    """One training window cut by the package's sampler, at a place chosen here."""
    s = VolumeSampler(train_handler, cfg)
    s._select_anchor = lambda *a: (r0, c0)
    s.rng = type("NoJitter", (), {"integers": staticmethod(lambda *a: 0)})()
    return s._generate_window(train_handler, np.ones((GRID, GRID)), 0)


giant_row = GRID - 1 - GIANT["row"]  # row 0 of the volume is north
windows = {"with the giant": window(giant_row - 8, 0), "without the giant": window(0, 16)}
for name, w in windows.items():
    v = w.data[..., [w.channel_map.index(c) for c in COUNTS]]
    print(f"[{T}] window {name}: largest value per column {v.max((0, 1, 2)).tolist()}, "
          f"cells with deaths {(v > 0).mean((0, 1, 2)).round(3).tolist()}")
giant_scaled = GIANT["value"] if T == "identity" else np.log1p(GIANT["value"])
has = [bool(np.isclose(w.data[..., w.channel_map.index(COUNTS[2])].max(), giant_scaled)) for w in windows.values()]
assert has == [True, False], has


def signal(model, crit, label):
    """Each task's gradient, through the package's own `train` and its own loss terms."""
    params = dict(model.named_parameters())
    shared = [n for n, _ in engine._shared_parameters(model)]
    for wname, w in windows.items():
        ctx = engine.TrainingContext(model, None, None, *crit, cfg, dev)
        torch.manual_seed(0)
        out = engine.train(ctx, w, None, keep_task_terms=True, log_steps=False)
        per_task = []
        for t in range(len(TASKS)):
            g = torch.autograd.grad(out["task_terms"][t], list(params.values()), retain_graph=True, allow_unused=True)
            per_task.append({n: torch.zeros_like(p) if x is None else x for (n, p), x in zip(params.items(), g)})
        # the package's own step: one backward on the total, then the cut to length 1
        model.zero_grad()
        out["total"].backward()
        total_len = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip_grad_max_norm", 1.0)))
        cut = min(1.0, 1.0 / (total_len + 1e-6))
        vec = [torch.cat([g[n].flatten() for n in shared]).double() for g in per_task]
        whole = sum(vec)
        check = torch.cat([(params[n].grad / cut).flatten() for n in shared]).double()
        assert torch.allclose(whole, check, rtol=1e-2, atol=1e-3 * float(whole.norm())), "parts do not sum to the whole"
        lens = [float(v.norm()) for v in vec]
        print(f"\n[{T}] {label}, window {wname}: loss {float(out['total']):.6g}; gradient of ALL weights "
              f"{total_len:.6g}, multiplied by {cut:.3g} by the cut; shared weights {float(whole.norm()):.6g}")
        print(f"   {'task':12s} {'loss':>11s} {'length':>11s} {'share of sum':>12s} {'share of total':>14s} {'after the cut':>13s}")
        for n, L, v, ln in zip(TASKS, out["per_task"].tolist(), vec, lens):
            along = float(v @ whole / (whole @ whole))
            print(f"   {n:12s} {L:11.5g} {ln:11.5g} {ln / sum(lens):12.2e} {along:14.2e} {ln * cut:13.3g}")
        gates = sum(vec[3:])
        print(f"   {'chance, all3':12s} {sum(out['per_task'].tolist()[3:]):11.5g} {float(gates.norm()):11.5g} "
              f"{'':12s} {float(gates @ whole / (whole @ whole)):14.2e} {float(gates.norm()) * cut:13.3g}")
        model.zero_grad()


def saturation(model, label):
    """Share of the gate values above 0.99 or below 0.01, over every month of a window.

    Read from the same sums the network puts into its sigmoids: the outputs of the W layers."""
    for wname, w in windows.items():
        heard = {}
        hooks = [m.register_forward_hook(lambda m, i, o, n=n: heard.setdefault(n, []).append(o.detach()))
                 for n, m in model.named_modules() if n[:2] in ("Wx", "Wh")]
        active = w.data[:-1, :, :, [w.channel_map.index(c) for c in COUNTS]].max(-1) > 0
        ctx = engine.TrainingContext(model, None, None, *crit, cfg, dev)
        with torch.no_grad():
            engine.train(ctx, w, None, training_augmentation=False, log_steps=False)
        for h in hooks:
            h.remove()
        act = torch.from_numpy(active.copy())
        row = []
        for letter, name in (("i", "input"), ("f", "forget"), ("o", "output"), ("c", "candidate")):
            s = torch.stack([torch.stack(heard[f"Wx{letter}_{k}"]) + torch.stack(heard[f"Wh{letter}_{k}"]) for k in (1, 2, 3, 4)])
            # [memory, month, 1, unit, row, column]
            sat = (torch.tanh(s).abs() > 0.99) if letter == "c" else ((torch.sigmoid(s) > 0.99) | (torch.sigmoid(s) < 0.01))
            sat = sat.float().mean((0, 2, 3))  # [month, row, column]
            row.append(f"{name} {sat.mean():.2%} / {sat[act].mean():.2%}")
        print(f"[{T}] {label}, window {wname}: saturated, all cells / cells with deaths that month: " + "; ".join(row))


model, crit, opt, sched = engine.make(cfg, dev)
# the fixed averages are measured before the first lesson, as the training loop does
ctx = engine.TrainingContext(model, opt, sched, *crit, cfg, dev)
rec = engine._measure_normalisation(ctx, train_handler, cfg)
print(f"[{T}] spread of the first layer: {rec['layers']['bn_enc_conv0']['smallest_spread']:.5g} to {rec['layers']['bn_enc_conv0']['largest_spread']:.5g}")
print("\n== untrained")
signal(model, crit, "untrained")
print()
saturation(model, "untrained")
model, crit, opt, sched = engine.make(cfg, dev)
summary = engine.training_loop(cfg, model, crit, opt, sched, train_handler, dev)
print(f"\n== after {cfg['total_lessons']} lessons (loss {summary['loss_history'][0]:.5g} -> {summary['loss_history'][-1]:.5g})")
signal(model, crit, "trained")
print()
saturation(model, "trained")
