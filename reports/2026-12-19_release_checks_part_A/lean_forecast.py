# ruff: noqa
"""Story #788: one saved December model forecasts through the release candidate's forecast code.

Why this route: the manager's own route needs more host memory than this laptop has free (the
memory watchdog stopped it twice at 8.5 GB). Here the history is prepared in blocks of months by
the package's own classes (DataFetcher.standardize_raw_df, DataSniffer, FeatureScaler,
VolumeHandler) and joined along time; the model is loaded by ModelArtifactFetcher; the forecast
object is built from InferenceOrchestrator's own settings; the forecast is
HydraNetInference.generate_posterior_samples at full size on the GPU.

NOT exercised here: the manager's data route as one piece, and the orchestrator's steps after the
forecast (wrapping into frames). Diagnostic plots are switched off.

Reads the copied model folder; reads the December forecast in views-models; writes one JSON.
Usage: python lean_forecast.py <copied model folder> <views-models model folder> <out.json>
Env MONTHS=n keeps only the last n months of history (for trying the script; not a check).
"""

import gc, glob, importlib.util, json, logging, os, sys, time, traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

logging.basicConfig(level=logging.WARNING)
from views_pipeline_core.managers.model import ModelPathManager
from views_hydranet.infrastructure.reproducibility_gate import ReproducibilityGate
from views_hydranet.utils.config_initializer import ConfigInitializer
from views_hydranet.utils.data_fetcher import DataFetcher
from views_hydranet.utils.data_sniffer import DataSniffer
from views_hydranet.utils.feature_scaler import FeatureScaler
from views_hydranet.utils.grid_naming import GRID_ID_ALIASES, canonicalize_config_grid_name
from views_hydranet.utils.hydranet_inference import HydraNetInference
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator
from views_hydranet.utils.model_artifact_fetcher import ModelArtifactFetcher
from views_hydranet.utils.training_support import largest_training_values
from views_hydranet.utils.visual_diagnostics import VisualDiagnostics
from views_hydranet.utils.volume_handler import VolumeHandler
import views_hydranet

mdir, dec_root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
STEPS = (1, 6, 12, 18, 24, 36)
BLOCK = 24
res = {
    "model": mdir.name,
    "package_file": views_hydranet.__file__,
    "torch": torch.__version__,
    "problems": [],
}


def call(path, fn):
    spec = importlib.util.spec_from_file_location(f"cfg_{mdir.name}_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, fn)()


def finish(code=0):
    json.dump(res, open(out, "w"), indent=1, default=str)
    print("problems:", res["problems"] or "none")
    sys.exit(code)


c = mdir / "configs"
merged = {
    **call(c / "config_meta.py", "get_meta_config"),
    **call(c / "config_hyperparameters.py", "get_hp_config"),
    **call(c / "config_partitions.py", "generate"),
    "run_type": "forecasting",
}
cfg = ConfigInitializer(merged).get_config()
res["diagnostic_visualizations_in_config"] = cfg.get("diagnostic_visualizations")
cfg["diagnostic_visualizations"] = False  # stated deviation: no plots
res["config"] = {
    k: cfg.get(k)
    for k in (
        "body",
        "forecast_composition",
        "n_posterior_samples",
        "n_head_samples",
        "torch_seed",
        "rollout_feedback",
        "max_forecast_to_training_ratio",
        "gate_threshold",
    )
}
ReproducibilityGate.lock_entropy(np_seed=cfg["np_seed"], torch_seed=cfg["torch_seed"])
device = torch.device("cuda")

# ---- the history, in blocks of months, by the package's own classes -------------------------
df = pd.read_parquet(mdir / "data/raw/forecasting_datafactory_df.parquet")
present = {n for n in (*df.index.names, *df.columns) if n in GRID_ID_ALIASES}
if len(present) == 1:
    canonicalize_config_grid_name(cfg, next(iter(present)))
time_col = cfg.get("time_col", "month_id")
month_of_row = (
    df.index.get_level_values(time_col).to_numpy()
    if time_col in df.index.names
    else df[time_col].to_numpy()
)
first, last = int(month_of_row.min()), int(month_of_row.max())
keep = int(os.environ.get("MONTHS", "0"))
if keep:
    first = last - keep + 1
res["history_months"] = [first, last]
train = (max(first, 121), min(last, 562)) if keep else (121, 562)
big = None
largest = {}
idgrid = None
filled = np.zeros(last - first + 1, dtype=bool)
for m0 in range(first, last + 1, BLOCK):
    m1 = min(m0 + BLOCK - 1, last)
    block = df[(month_of_row >= m0) & (month_of_row <= m1)]
    d = DataFetcher.standardize_raw_df(block, cfg)
    if m0 == first:
        DataSniffer(cfg).sniff_ingestion(d)
    sc = FeatureScaler(cfg)
    d = sc.fit_transform(d)
    h = VolumeHandler.from_df(d, cfg)
    months = np.asarray(h.month_ids()).astype(int)
    assert np.array_equal(months, np.arange(m0, m1 + 1)), (months[:3], m0, m1)
    t = h.to_pytorch(torch.device("cpu"), include_identities=False)  # [1, T, C, H, W]
    if big is None:
        big = torch.empty((1, last - first + 1) + tuple(t.shape[2:]), dtype=torch.float32)
        names = dict(
            channel_map=tuple(h.channel_map),
            feature_cols=tuple(h.feature_cols),
            time_col=h.time_col,
            tensor_cols=tuple(h.tensor_cols),
        )
        data = np.asarray(h.data)
        idgrid = data[0, :, :, list(h.channel_map).index(h.id_col)].astype(np.int64).copy()
        # the tensor has the layout of the volume: same cells, no flip
        j = [i for i, n in enumerate(h.channel_map) if n in h.tensor_cols][0]
        assert np.array_equal(t[0, 0, 0].numpy(), data[0, :, :, j].astype(np.float32))
    big[0, m0 - first : m1 - first + 1] = t[0]
    filled[m0 - first : m1 - first + 1] = True
    lo, hi = max(m0, train[0]), min(m1, train[1])
    if lo <= hi:
        part = largest_training_values(
            h, sc, targets=cfg["regression_targets"], train_months=(lo, hi)
        )
        for k, v in part.items():
            largest[k] = max(largest.get(k, 0.0), float(v))
    del block, d, h, t
assert filled.all()
del df, month_of_row
gc.collect()
res["largest_training_values"] = largest
res["tensor_shape"] = list(big.shape)
res["channels"] = names
res["land_cells"] = int((idgrid > 0).sum())

# ---- the model, by the package's loader; the manager's two checks on its record ---------------
mp = ModelPathManager(mdir / "main.py")
model, stamp = ModelArtifactFetcher(
    mp.artifacts, mp.get_latest_model_artifact_path("forecasting"), cfg, lambda x: None, device
).fetch_model_artifact()
res["artifact"] = stamp
res["recorded_body"], res["recorded_train_months"] = (
    getattr(model, "body", None),
    list(getattr(model, "train_months", ()) or ()),
)
if res["recorded_body"] != cfg["body"]:
    res["problems"].append("the model's recorded body is not the config's body")
if not keep and (tuple(res["recorded_train_months"]) != (121, 562) or last != 562):
    res["problems"].append("training months or last data month are not 121-562")

orch = InferenceOrchestrator(
    cfg,
    model,
    device,
    visualizer=VisualDiagnostics(cfg, run_timestamp="a8"),
    largest_training_values=largest,
)
inf = HydraNetInference(
    orch.model,
    orch.config,
    device=str(orch.device),
    visualizer=orch.viz,
    freeze_recurrent=orch.freeze_recurrent,
    freeze_recurrent_weight=orch.freeze_recurrent_weight,
    feedback_transform=orch.feedback_transform,
    feedback_length_scale=orch.feedback_length_scale,
    record_gate_probe=orch.record_gate_probe,
    body_mean_dump_dir=orch.body_mean_dump_dir,
    freeze_anchor_roll=orch.freeze_anchor_roll,
    per_step_roll=orch.per_step_roll,
    largest_training_values=orch.largest_training_values,
)
orch._refuse_units_the_body_does_not_declare(inf)
res["freeze_recurrent"] = str(orch.freeze_recurrent)


class History:
    channel_map, feature_cols, time_col, data = (
        names["channel_map"],
        names["feature_cols"],
        names["time_col"],
        None,
    )

    def to_pytorch(self, dev, include_identities=False):
        global big
        t = big.to(dev)
        big = None
        gc.collect()
        return t


torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
try:
    deaths, gate = inf.generate_posterior_samples(
        History(), origin=last - first, window_info=mdir.name
    )
except Exception as e:  # a refusal by a check of the package is a result to report, not to hide
    res["stopped"] = f"{type(e).__name__}: {e}"
    res["traceback"] = traceback.format_exc()[-3000:]
    res["problems"].append("the forecast was stopped: " + res["stopped"][:300])
    finish(0)
res["seconds"] = round(time.perf_counter() - t0, 1)
res["gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
res["cube"] = [list(deaths.shape), str(deaths.dtype), list(gate.shape)]

# ---- what came out, beside the December forecast of the same saved model ----------------------
S = deaths.shape[-1]
res["finite"] = bool(np.isfinite(deaths).all() and np.isfinite(gate).all())
res["smallest_value"], res["largest_value"] = float(deaths.min()), float(deaths.max())
res["whole_numbers"] = bool(np.array_equal(deaths, np.round(deaths)))
res["gate_range"] = [float(gate.min()), float(gate.max())]
res["trajectories_all_different"] = all(
    not np.array_equal(deaths[..., a], deaths[..., b]) for a in range(S) for b in range(a + 1, S)
)
for key, bad in (
    ("finite", False),
    ("whole_numbers", False),
    ("trajectories_all_different", False),
):
    if res[key] is bad:
        res["problems"].append(f"{key} is {bad}")
if res["smallest_value"] < 0 or res["gate_range"][0] < 0 or res["gate_range"][1] > 1:
    res["problems"].append("a negative value or a probability outside 0..1")

dec_dir = sorted(
    p
    for p in glob.glob(str(dec_root / "data/generated/predictions_forecasting_*"))
    if os.path.isdir(p)
)[-1]
res["december_folder"] = dec_dir
rows_of = {int(v): (r, cc) for (r, cc), v in np.ndenumerate(idgrid) if v > 0}
table = {}
for ti, tg in enumerate(cfg["regression_targets"]):
    old = np.load(os.path.join(dec_dir, tg, "y_pred.npy"), mmap_mode="r")
    ids = np.load(os.path.join(dec_dir, tg, "identifiers.npz"))
    gname = cfg["classification_targets"][ti]
    oldg = np.load(os.path.join(dec_dir, gname, "y_pred.npy"), mmap_mode="r")
    idsg = np.load(os.path.join(dec_dir, gname, "identifiers.npz"))
    per = {"december_values_not_whole": int((np.asarray(old) != np.round(np.asarray(old))).sum())}
    # where the largest value of each forecast sits (month, cell, column), to see they are not the same draw
    w = np.unravel_index(int(np.argmax(deaths[:, :, :, ti, :])), deaths[:, :, :, ti, :].shape)
    wo = np.unravel_index(int(np.argmax(np.asarray(old))), old.shape)
    per["largest_new_at"] = {
        "value": float(deaths[w[0], w[1], w[2], ti, w[3]]),
        "month": last + 1 + int(w[0]),
        "cell": int(idgrid[w[1], w[2]]),
        "trajectory": int(w[3]),
    }
    per["largest_dec_at"] = {
        "value": float(old[wo]),
        "month": int(ids["time"][wo[0]]),
        "cell": int(ids["unit"][wo[0]]),
        "draw": int(wo[1]),
    }
    for k in STEPS:
        m = ids["time"] == last + k
        units = ids["unit"][m]
        rc = np.array([rows_of[int(u)] for u in units])
        new = deaths[k - 1, rc[:, 0], rc[:, 1], ti, :].astype(np.float64)
        dec = np.asarray(old[m]).astype(np.float64)
        mg = idsg["time"] == last + k
        rcg = np.array([rows_of[int(u)] for u in idsg["unit"][mg]])
        newg = gate[k - 1, rcg[:, 0], rcg[:, 1], ti, :].astype(np.float64)
        decg = np.asarray(oldg[mg]).astype(np.float64)
        tn, td = new.sum(0), dec.sum(0)
        outside = float(deaths[k - 1, :, :, ti, :].sum() - new.sum())
        per[k] = {
            "cells": int(m.sum()),
            "total_new": [float(tn.mean()), float(tn.min()), float(tn.max())],
            "total_dec": [float(td.mean()), float(td.min()), float(td.max())],
            "nonzero_cells_new": float((new > 0).sum(0).mean()),
            "nonzero_cells_dec": float((dec > 0).sum(0).mean()),
            "largest_new": float(new.max()),
            "largest_dec": float(dec.max()),
            "gate_mean_new": float(newg.mean()),
            "gate_mean_dec": float(decg.mean()),
            "deaths_outside_land_cells_new": outside,
        }
    table[tg] = per
res["by_target_and_month"] = table
for tg, per in table.items():
    print(
        tg,
        "| December values not whole:",
        per["december_values_not_whole"],
        "| largest new at",
        per["largest_new_at"],
        "| largest Dec at",
        per["largest_dec_at"],
    )
    for k in STEPS:
        s = per[k]
        print(
            f"  month {k:2d}: world total new {s['total_new'][0]:8.0f} [{s['total_new'][1]:.0f}, {s['total_new'][2]:.0f}]  Dec {s['total_dec'][0]:8.0f} [{s['total_dec'][1]:.0f}, {s['total_dec'][2]:.0f}] | cells>0 new {s['nonzero_cells_new']:.0f} Dec {s['nonzero_cells_dec']:.0f} | largest new {s['largest_new']:.0f} Dec {s['largest_dec']:.0f} | gate new {s['gate_mean_new']:.5f} Dec {s['gate_mean_dec']:.5f}"
        )
print(
    "seconds",
    res["seconds"],
    "GPU peak GiB",
    res["gpu_peak_gib"],
    "whole",
    res["whole_numbers"],
    "finite",
    res["finite"],
)
finish(0)
