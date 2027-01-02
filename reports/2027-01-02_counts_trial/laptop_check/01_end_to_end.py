"""Parts a to e of the laptop check, for one transformation: python 01_end_to_end.py identity|log1p

Scaler, training loop, save and reload, 36-month forecast, delivered frames, diagnostic files."""

import json
import os
import sys
from types import SimpleNamespace

from common import *  # noqa: F403
from common import COUNTS, GATES, GRID, HORIZON, LAST_TRAIN, N_TRAIN, config, made_up_data, volume, work_dir

import numpy as np
import torch
from views_frames import PredictionFrame

from views_hydranet.train.train_model import train_model_artifact
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator
from views_hydranet.utils.model_artifact_fetcher import ModelArtifactFetcher
from views_hydranet.utils.training_support import largest_training_values
from views_hydranet.utils.visual_diagnostics import VisualDiagnostics
import views_hydranet.train.training_engine as engine

T = sys.argv[1]
out = work_dir(T)
os.chdir(out)  # the diagnostics write to a path relative to the current folder
checks = {}


def check(name, ok):
    checks[name] = bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  [{T}] {name}")


cfg = config(T, diagnostic_visualizations=True)
df = made_up_data()

print("== a. scaler")
std, scaled, scaler, handler = volume(df, cfg)
back = scaler.inverse_transform(scaled)
for c in COUNTS:
    fwd_same = np.array_equal(scaled[c].to_numpy(), std[c].to_numpy())
    err = np.abs(back[c].to_numpy() - std[c].to_numpy()).max()
    print(f"   {c}: max raw {std[c].max():.0f}, max scaled {scaled[c].max():.4f}, "
          f"forward unchanged {fwd_same}, largest |there and back - raw| {err:.3g}")
    check(f"a. {c} there and back", err == 0 if T == "identity" else err < 1e-6 * std[c].max())
    if T == "identity":
        check(f"a. {c} forward unchanged", fwd_same)
vol_back = scaler.inverse_transform_volume(handler)
sent = df.pivot_table(index=["month_id", "row", "col"], values=COUNTS)[COUNTS].to_numpy()
sent = sent.reshape(-1, GRID, GRID, 3)[:, ::-1]
got = vol_back.data[..., [handler.channel_map.index(c) for c in COUNTS]]
print(f"   volume (float32) there and back: largest difference {np.abs(got - sent).max():.4g}")
check("a. volume there and back", np.abs(got - sent).max() == 0 if T == "identity" else np.allclose(got, sent, rtol=1e-5))

print("== b. training")
train_handler = handler.slice_time(0, N_TRAIN)
start = {}
real_make = engine.make


def make_and_keep(*a, **k):
    made = real_make(*a, **k)
    start.update({n: p.detach().clone() for n, p in made[0].named_parameters()})
    return made


import views_hydranet.train.train_model as tm

tm.make = make_and_keep  # only to keep a copy of the starting weights
paths = SimpleNamespace(artifacts=out / "artifacts")
model, summary = train_model_artifact(paths, cfg, torch.device("cpu"), train_handler, run_timestamp="check")
print("   loss per lesson:", [f"{v:.6g}" for v in summary["loss_history"]])
print(f"   largest gradient length before the cut: {summary['max_raw_grad_norm']:.6g}")
check("b. loss finite", np.isfinite(summary["loss_history"]).all() and len(summary["loss_history"]) == cfg["total_lessons"])
moved = [n for n, p in model.named_parameters() if not torch.equal(p, start[n])]
print(f"   parameter tensors changed: {len(moved)} of {len(start)}")
check("b. parameters change", len(moved) > 0)
check("b. parameters finite", all(torch.isfinite(p).all() for p in model.parameters()))
rec = summary["normalisation_measurement"]
print(f"   fixed averages measured on {rec['windows']} windows; smallest / largest spread; channels at floor")
for n, v in rec["layers"].items():
    print(f"     {n:28s} {v['smallest_spread']:12.5g} {v['largest_spread']:12.5g}   {v['channels_at_floor']}")
check("b. fixed averages finite", all(np.isfinite(list(v.values())).all() for v in rec["layers"].values())
      and all(torch.isfinite(b).all() for b in model.buffers()))

print("== c. 36-month forecast, from the saved and reloaded model")
art = max((out / "artifacts").glob("*.pt"))
model, _ = ModelArtifactFetcher(out / "artifacts", art, cfg, lambda x: None, torch.device("cpu")).fetch_model_artifact(model_artifact_name=None)
largest = largest_training_values(handler, scaler, targets=COUNTS, train_months=(handler.month_ids()[0], LAST_TRAIN))
print("   largest training value (ADR-082):", largest)


def forecast(bias=None, label="as trained"):
    """The real orchestrator; records what enters and leaves the network in every call."""
    if bias is not None:
        for j, b in enumerate(bias):
            getattr(model, f"dec_conv4_head{j + 1}_reg").bias.data.add_(b)
    calls = []
    hook = model.register_forward_hook(lambda m, i, o: calls.append((i[0].detach().clone(), o.reg.detach().clone())))
    viz = VisualDiagnostics(cfg, run_timestamp="check" if bias is None else "check_forced")
    orch = InferenceOrchestrator(cfg, model, torch.device("cpu"), visualizer=viz, largest_training_values=largest)
    kept = {}
    orch.generate_prediction_frames_streaming(handler, scaler, [N_TRAIN - 1], COUNTS + GATES, lambda i, d: kept.update(d))
    hook.remove()
    if bias is not None:
        for j, b in enumerate(bias):
            getattr(model, f"dec_conv4_head{j + 1}_reg").bias.data.sub_(b)
    D = cfg["n_posterior_samples"]
    per_pass = len(calls) // D
    first = per_pass - HORIZON  # index in a pass of the call that gives month 1
    fed_ok = raw_ok = True
    delivered = np.stack([kept[c].values for c in COUNTS], 0)  # [target, rows, pass]
    time = np.asarray(kept[COUNTS[0]].index.time)
    unit = np.asarray(kept[COUNTS[0]].index.unit)
    inv = (lambda x: x) if T == "identity" else np.expm1
    for d in range(D):
        for m in range(HORIZON):
            x, y = calls[d * per_pass + first + m]
            if m:
                fed_ok &= torch.equal(x, calls[d * per_pass + first + m - 1][1])
            sel = time == LAST_TRAIN + 1 + m
            rr, cc = (unit[sel] - 1) // GRID, (unit[sel] - 1) % GRID
            raw = y[0].numpy()[:, GRID - 1 - rr, cc]  # the model grid has north on top
            raw_ok &= np.array_equal(inv(raw), delivered[:, sel, d])
    print(f"   [{label}] network calls per pass {per_pass} (history {first}, forecast {HORIZON})")
    check(f"c. [{label}] fed back = the body's raw output, bit for bit", fed_ok)
    check(f"c. [{label}] delivered = {'raw output' if T == 'identity' else 'expm1(raw output)'}, bit for bit", raw_ok)
    rawneg = sum(int((y < 0).sum()) for d in range(D) for _, y in calls[d * per_pass + first:(d + 1) * per_pass])
    print(f"   [{label}] values below zero: raw output {rawneg}, delivered {int((delivered < 0).sum())} of {delivered.size}")
    check(f"c. [{label}] every value below zero arrives", rawneg == int((delivered < 0).sum()))
    return kept, delivered, time


def table(delivered, time):
    print("   month | " + " | ".join(f"{c}: min, max, below zero" for c in COUNTS))
    for m in range(HORIZON):
        s = time == LAST_TRAIN + 1 + m
        print(f"   {m + 1:5d} | " + " | ".join(
            f"{delivered[j, s].min():12.5g} {delivered[j, s].max():12.5g} {int((delivered[j, s] < 0).sum()):5d}" for j in range(3)))
    print(f"   ({(time == LAST_TRAIN + 1).sum()} cells x {delivered.shape[-1]} passes per month)")


kept, delivered, time = forecast()
table(delivered, time)

# Under log1p no push is needed (a quarter of its values are below zero by themselves) and none is
# used: pushes of [-1, -2, -3] and [-0.2, -0.3, -0.4] made this tiny network diverge over the 36
# months, and the package refused both forecasts (values not finite after expm1).
push = [-50.0, -500.0, -5000.0] if T == "identity" else [0.0, 0.0, 0.0]
fkept, fdel, _ = forecast(push, f"forced below zero by bias {push}" if any(push) else "second run, no push")
print("   second run: min per column", fdel.min((1, 2)), "max", fdel.max((1, 2)))
check("c. second run has values below zero in every column", (fdel < 0).any((1, 2)).all())

print("== saved frames and a data frame")
for c in COUNTS:
    p = out / f"frame_{c}"
    fkept[c].save(p)
    again = PredictionFrame.load(p)
    check(f"c. saved and loaded {c} unchanged", np.array_equal(again.values, fkept[c].values))

print("== point mode (mean over passes)")
cfg_point = {**cfg, "evaluation_mode": "point", "diagnostic_visualizations": False}
for j, b in enumerate(push):
    getattr(model, f"dec_conv4_head{j + 1}_reg").bias.data.add_(b)
orch = InferenceOrchestrator(cfg_point, model, torch.device("cpu"), largest_training_values=largest)
pt = orch.generate_prediction_frames(handler, scaler, [N_TRAIN - 1], COUNTS + GATES)[0]
for j, b in enumerate(push):
    getattr(model, f"dec_conv4_head{j + 1}_reg").bias.data.sub_(b)
check("c. point mode = plain mean of the passes",
      all(np.allclose(pt[c].values[:, 0], fdel[j].mean(-1), rtol=1e-4, atol=1e-3) for j, c in enumerate(COUNTS)))

print("== e. files written by the diagnostics")
for f in sorted((out / "reports").rglob("*")):
    if f.is_file():
        print("  ", f.relative_to(out))
(out / "checks.json").write_text(json.dumps(checks, indent=1))
print("FAILED:", [k for k, v in checks.items() if not v] or "none")
