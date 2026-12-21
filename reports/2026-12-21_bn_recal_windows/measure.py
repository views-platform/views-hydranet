# ruff: noqa
"""Story #818 (D5): which windows should the BatchNorm recalibration read? Measurement, no package code.

For one saved December model, the BatchNorm statistics are recomputed three ways, each from 30
windows drawn by the package's own planner and sampler on the model's training data:
  a  the first 30 steps of the curriculum (what the package does today; intensity ratio 0.665)
  b  30 steps spread evenly over the whole curriculum (as `_fixed_windows` chooses them)
  c  the last 30 steps (ratio 0.05, the end of training)
and the model forecasts 36 months from the end of its data with each. Two more forecasts give the
scale against which a difference is judged: the statistics saved in the artifact, and option a with
another seed (other dropout masks and draws). Nothing is changed in the package; it is read only.

Reported per kind of violence and forecast step 1, 6, 12, 18, 24, 36 (never pooled):
  - world total, mean over the trajectories;
  - mean over land cells of |cell mean under option - cell mean under a|, against the same for
    another seed under a;
  - the same for the gate probability.

Usage: python measure.py <copied model folder> <out dir>     (Env MONTHS=n: last n months, trial only)
"""
import gc, importlib.util, json, logging, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

logging.basicConfig(level=logging.WARNING)
from views_pipeline_core.managers.model import ModelPathManager
from views_hydranet.infrastructure.reproducibility_gate import ReproducibilityGate
from views_hydranet.train import training_engine as te
from views_hydranet.utils.config_initializer import ConfigInitializer
from views_hydranet.utils.curriculum import CurriculumLearner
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
from views_hydranet.utils.volume_sampler import VolumeSampler
import views_hydranet

mdir, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
STEPS = (1, 6, 12, 18, 24, 36)
N_WIN = 30
KEEP = int(os.environ.get("MONTHS", "0"))
device = torch.device("cuda")
res = {"model": mdir.name, "package": views_hydranet.__file__, "torch": torch.__version__}


def call(path, fn):
    spec = importlib.util.spec_from_file_location(f"cfg_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, fn)()


c = mdir / "configs"
merged = {**call(c / "config_meta.py", "get_meta_config"), **call(c / "config_hyperparameters.py", "get_hp_config"),
          **call(c / "config_partitions.py", "generate"), "run_type": "forecasting"}
cfg = ConfigInitializer(merged).get_config()
cfg["diagnostic_visualizations"] = False

# ---- the history as one volume (for the sampler) and as one tensor (for the forecast) ----------
# Memory: the laptop's watchdog stops a process when free memory falls below about 3 GB, which
# with the other programs running leaves about 7 GB. So: the table is read 24 months at a time;
# only the channels training reads are kept; the windows are chosen and the forecast input is
# written to disk BEFORE the GPU is touched; the volume is freed before the model is loaded.
import pyarrow.parquet as papq

PQ = mdir / "data/raw/forecasting_datafactory_df.parquet"
present = {n for n in papq.read_schema(PQ).names if n in GRID_ID_ALIASES}
if len(present) == 1:
    canonicalize_config_grid_name(cfg, next(iter(present)))
import pyarrow.compute as pac

TABLE = papq.read_table(PQ)  # Arrow form, about 1.4 GB; each block is taken from it
_mo = TABLE.column("month_id")
first, last = int(pac.min(_mo).as_py()), int(pac.max(_mo).as_py())
if KEEP:
    first = last - KEEP + 1
largest, meta, data, keep = {}, None, None, None
for m0 in range(first, last + 1, 24):
    m1 = min(m0 + 23, last)
    raw = TABLE.filter(pac.and_(pac.greater_equal(_mo, m0), pac.less_equal(_mo, m1))).to_pandas()
    d = DataFetcher.standardize_raw_df(raw, cfg)
    del raw
    if m0 == first:
        DataSniffer(cfg).sniff_ingestion(d)
    sc = FeatureScaler(cfg)
    d = sc.fit_transform(d)
    h = VolumeHandler.from_df(d, cfg)
    assert np.array_equal(np.asarray(h.month_ids()).astype(int), np.arange(m0, m1 + 1))
    if data is None:
        meta = h._metadata
        # The month, the cell id, the three counts and the three `by_` channels the block already
        # derived. The volume is then built without a config, so it does not derive them a second
        # time (that copy of the whole volume is what the memory cannot hold).
        keep = [meta.time_col, meta.id_col] + list(cfg["regression_targets"]) + list(cfg["classification_targets"])
        data = np.empty((last - first + 1,) + h.data.shape[1:3] + (len(keep),), dtype=np.float32)
    data[m0 - first : m1 - first + 1] = np.asarray(h.data)[..., [list(meta.channel_map).index(c) for c in keep]]
    lo, hi = max(m0, 121), min(m1, 562)
    if lo <= hi:
        for k, v in largest_training_values(h, sc, targets=cfg["regression_targets"], train_months=(lo, hi)).items():
            largest[k] = max(largest.get(k, 0.0), float(v))
    del d, h
del TABLE, _mo
gc.collect()
if os.environ.get("STOP_AFTER_VOLUME"):
    print("stop after volume", data.shape, flush=True)
    sys.exit(0)


def volume(arr, md, channel_map, config):
    return VolumeHandler(data=arr, axes=md.axes, channel_map=channel_map, time_col=md.time_col, id_col=md.id_col,
                         spatial_cols=(), identity_cols=[md.time_col, md.id_col],
                         feature_cols=[c for c in md.feature_cols if c in channel_map],
                         spatial_offset=md.spatial_offset, static_cols=md.static_cols, target_cols=md.target_cols,
                         model_input_cols=md.model_input_cols, config=config)


vol = volume(data, meta, keep, None)
del data
gc.collect()
idgrid = vol.data[0, :, :, list(vol.channel_map).index(vol.id_col)].astype(np.int64)
land = idgrid > 0
res["history"] = [first, last]
res["largest"] = largest
print("volume", vol.data.shape, vol.data.dtype, list(vol.channel_map), flush=True)

# ---- the windows of each option, chosen by the package's planner and sampler ------------------
total_steps = int(cfg["total_lessons"]) * int(cfg["windows_per_lesson"])
OPTIONS = {
    "a": list(range(N_WIN)),
    "b": [int(s) for s in np.unique(np.linspace(0, total_steps - 1, N_WIN).round().astype(int))],
    "c": list(range(total_steps - N_WIN, total_steps)),
}
res["windows"] = OPTIONS
windows = {}
for name, steps in OPTIONS.items():
    ReproducibilityGate.lock_entropy(np_seed=cfg["np_seed"], torch_seed=cfg["torch_seed"])
    planner, sampler = CurriculumLearner(cfg, vol), VolumeSampler(vol, cfg)
    ws, ratios = [], []
    for s in steps:
        target, threshold = planner.get_lesson(s)
        ratios.append(planner.get_intensity_ratio(s))
        w = sampler.get_batch(target, threshold, batch_size=1)[0][0]
        w._data = np.array(w._data)  # its own copy, so freeing the volume frees the memory
        ws.append(w)
    windows[name] = ws
    res[f"ratios_{name}"] = [min(ratios), max(ratios)]
    print(name, "windows", res[f"ratios_{name}"], ws[0].data.shape, flush=True)

# ---- the forecast input, written to disk; then the volume is freed --------------------------
cols = [list(vol.channel_map).index(c) for c in vol.tensor_cols]
T, H, W = vol.data.shape[:3]
mm = np.lib.format.open_memmap(out / f"{mdir.name}_input.npy", mode="w+", dtype=np.float32, shape=(T, len(cols), H, W))
for t0 in range(0, T, 24):
    mm[t0 : t0 + 24] = np.ascontiguousarray(vol.data[t0 : t0 + 24][..., cols]).transpose(0, 3, 1, 2)
mm.flush()
_small = volume(vol.data[:2].copy(), vol._metadata, list(vol.channel_map), None)
assert np.array_equal(_small.to_pytorch(torch.device("cpu"), include_identities=False)[0].numpy(), mm[:2])
del _small
names = dict(channel_map=vol.channel_map, feature_cols=vol.feature_cols, time_col=vol.time_col)
del vol, planner, sampler, w, ws  # the sampler and the planner hold the volume
gc.collect()
import ctypes

ctypes.CDLL("libc.so.6").malloc_trim(0)  # hand the freed memory back to the system

# ---- from here on the GPU: the model, its training context, the three recalibrations ----------
mp = ModelPathManager(mdir / "main.py")
model, stamp = ModelArtifactFetcher(mp.artifacts, mp.get_latest_model_artifact_path("forecasting"), cfg,
                                    lambda x: None, device).fetch_model_artifact()
res["artifact"] = stamp
_, criterion, optimizer, scheduler = te.make(cfg, device)  # only the losses are used
ctx = te.TrainingContext(model=model, optimizer=optimizer, scheduler=scheduler, criterion_reg=criterion[0],
                         criterion_class=criterion[1], multitaskloss_instance=criterion[2], config=cfg, device=device)
saved_bn = {k: v.detach().clone() for k, v in model.state_dict().items() if "running_" in k or "num_batches" in k}
bn = {}
for name, ws in windows.items():
    ReproducibilityGate.lock_entropy(np_seed=cfg["np_seed"], torch_seed=cfg["torch_seed"])
    te._reset_bn_stats(model)
    with torch.no_grad():
        for w in ws:
            te.train(ctx, w, None, stage_label="", training_augmentation=False, log_steps=False)
    model.eval()
    bn[name] = {k: v.detach().clone() for k, v in model.state_dict().items() if "running_" in k or "num_batches" in k}
    print(name, "recalibrated", flush=True)
del windows
gc.collect()
ctypes.CDLL("libc.so.6").malloc_trim(0)
full = torch.empty((1, T, len(cols), H, W), dtype=torch.float32, device=device)
for t0 in range(0, T, 24):
    full[0, t0 : t0 + 24] = torch.from_numpy(np.array(mm[t0 : t0 + 24])).to(device)
del mm


class History:
    channel_map, feature_cols, time_col, data = names["channel_map"], names["feature_cols"], names["time_col"], None

    def to_pytorch(self, dev, include_identities=False):
        return full


def forecast(seed):
    cfg_f = dict(cfg)
    cfg_f["torch_seed"] = seed
    orch = InferenceOrchestrator(cfg_f, model, device, visualizer=VisualDiagnostics(cfg_f, run_timestamp="d5"),
                                 largest_training_values=largest)
    inf = HydraNetInference(orch.model, orch.config, device=str(orch.device), visualizer=orch.viz,
                            freeze_recurrent=orch.freeze_recurrent, freeze_recurrent_weight=orch.freeze_recurrent_weight,
                            feedback_transform=orch.feedback_transform, feedback_length_scale=orch.feedback_length_scale,
                            record_gate_probe=orch.record_gate_probe, body_mean_dump_dir=orch.body_mean_dump_dir,
                            freeze_anchor_roll=orch.freeze_anchor_roll, per_step_roll=orch.per_step_roll,
                            largest_training_values=orch.largest_training_values)
    t0 = time.time()
    deaths, gate = inf.generate_posterior_samples(History(), origin=last - first)
    k = [s - 1 for s in STEPS]  # cell means over the trajectories at the reported steps
    result = (deaths[k].mean(-1).astype(np.float32), gate[k].mean(-1).astype(np.float32), round(time.time() - t0))
    del deaths, gate, inf, orch
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)  # the 3.3 GB of draws back to the system before the next
    return result


runs = {}
for name, state in (("saved", saved_bn), ("a", bn["a"]), ("b", bn["b"]), ("c", bn["c"])):
    model.load_state_dict(state, strict=False)
    model.eval()
    runs[name] = forecast(cfg["torch_seed"])
    print(name, runs[name][2], "s", flush=True)
    if name == "a":
        runs["a_other_seed"] = forecast(cfg["torch_seed"] + 1)
        print("a_other_seed", runs["a_other_seed"][2], "s", flush=True)
bn = {o: {k: v.cpu().numpy() for k, v in d.items() if "running_" in k} for o, d in bn.items()}
np.savez_compressed(out / f"{mdir.name}_cells.npz", idgrid=idgrid, steps=np.array(STEPS),
                    **{f"{n}_deaths": v[0] for n, v in runs.items()}, **{f"{n}_gate": v[1] for n, v in runs.items()})
np.savez_compressed(out / f"{mdir.name}_bn.npz", **{f"{o}:{k}": v for o, d in bn.items() for k, v in d.items()},
                    **{f"saved:{k}": v.cpu().numpy() for k, v in saved_bn.items() if "running_" in k})

# ---- summary ---------------------------------------------------------------------------------
rows = []
for ti, tg in enumerate(cfg["regression_targets"]):
    for si, s in enumerate(STEPS):
        ref_d = runs["a"][0][si, :, :, ti][land]; ref_g = runs["a"][1][si, :, :, ti][land]
        for n, (dth, gt, _) in runs.items():
            dd = dth[si, :, :, ti][land]; gg = gt[si, :, :, ti][land]
            rows.append(dict(target=tg, step=s, run=n, world_total=float(dd.sum()),
                             mean_abs_diff_deaths_vs_a=float(np.abs(dd - ref_d).mean()),
                             mean_abs_diff_gate_vs_a=float(np.abs(gg - ref_g).mean())))
pd.DataFrame(rows).to_csv(out / f"{mdir.name}_summary.csv", index=False)
res["bn_relative_difference_vs_saved"] = {
    o: float(np.mean([np.abs(bn[o][k] - saved_bn[k].cpu().numpy()).mean() / (np.abs(saved_bn[k].cpu().numpy()).mean() + 1e-12)
                      for k in bn[o]])) for o in bn}
json.dump(res, open(out / f"{mdir.name}_meta.json", "w"), indent=1, default=str)
print(pd.DataFrame(rows).pivot_table(index=["target", "step"], columns="run",
      values=["world_total", "mean_abs_diff_deaths_vs_a"]).round(3).to_string())
print("BN relative difference vs saved:", res["bn_relative_difference_vs_saved"])
