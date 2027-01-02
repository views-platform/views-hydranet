"""Shared pieces of the laptop check: made-up data, the config, and the package's own pipeline
steps up to the volume. Nothing here is a model: every step is the package's own function."""

import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # absolute, so a later chdir cannot bring in an installed copy

import numpy as np
import pandas as pd
import torch

import views_hydranet

assert Path(views_hydranet.__file__).resolve().is_relative_to(ROOT), views_hydranet.__file__
torch.set_num_threads(4)
logging.disable(logging.CRITICAL)

from views_hydranet.utils.config_initializer import ConfigInitializer
from views_hydranet.utils.data_fetcher import DataFetcher
from views_hydranet.utils.data_sniffer import DataSniffer
from views_hydranet.utils.feature_scaler import FeatureScaler
from views_hydranet.utils.volume_handler import VolumeHandler

COUNTS = ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"]
GATES = ["by_sb_best", "by_ns_best", "by_os_best"]
GRID, WINDOW = 32, 16
FIRST, N_TRAIN, HORIZON = 400, 36, 36
LAST_TRAIN = FIRST + N_TRAIN - 1
GIANT = dict(month=FIRST + 20, row=8, col=8, value=200_000.0)


def made_up_data() -> pd.DataFrame:
    """Mostly zeros; some cells 1-50; a few in the hundreds and thousands; one of 200,000."""
    rng = np.random.default_rng(7)
    months = np.arange(FIRST, FIRST + N_TRAIN + HORIZON)
    t, r, c = np.meshgrid(months, range(GRID), range(GRID), indexing="ij")
    df = pd.DataFrame(
        {"month_id": t.ravel(), "row": r.ravel(), "col": c.ravel(), "c_id": 1}
    )
    df["priogrid_gid"] = 1 + df["row"] * GRID + df["col"]
    top = {"lr_ged_sb": 17_000, "lr_ged_ns": 1_600, "lr_ged_os": 3_000}
    for name in COUNTS:
        v = np.zeros(t.shape)
        busy = rng.random((GRID, GRID)) < 0.15  # cells that have any deaths at all
        on = busy[None] & (rng.random(t.shape) < 0.4)
        v[on] = rng.integers(1, 51, on.sum())
        big = busy[None] & (rng.random(t.shape) < 0.01)
        v[big] = np.round(np.exp(rng.uniform(np.log(200), np.log(top[name]), big.sum())))
        if name == "lr_ged_os":
            v[GIANT["month"] - FIRST, GIANT["row"], GIANT["col"]] = GIANT["value"]
        df[name] = v.ravel()
    return df


def config(transform: str, **over) -> dict:
    """The smallest valid config, through the package's own schema. transform: identity | log1p."""
    raw = {
        "model": "HydraBNUNet06_LSTM4", "run_type": "validation",
        "steps": list(range(1, HORIZON + 1)), "time_steps": HORIZON,
        "input_channels": 3, "output_channels": 1, "total_hidden_channels": 32,
        "dropout_rate": 0.125, "learning_rate": 1e-3, "weight_decay": 0.1,
        "scheduler": "none", "warmup_steps": 100, "total_lessons": 4, "windows_per_lesson": 3,
        "n_posterior_samples": 2, "n_head_samples": 1, "body": "mse_identity_point",
        "max_forecast_to_training_ratio": 1000.0, "forecast_composition": "self_zeroed",
        "rollout_feedback": "mean", "freeze_multitask_balancer": True,
        "loss_class": "weighted_bce", "loss_class_pos_weight": 1.0,
        "loss_class_gamma": 1.5, "loss_class_alpha": 0.75,
        "weight_init": "xavier_norm", "clip_grad_norm": True,
        "min_events": 1, "slope_ratio": 0.75, "roof_ratio": 0.7, "max_ratio": 0.9,
        "min_ratio": 0.1, "sampling_strategy": "threshold", "freeze_h": "hl",
        "np_seed": 42, "torch_seed": 42, "window_dim": WINDOW,
        "features": COUNTS, "regression_targets": COUNTS, "classification_targets": GATES,
        "identity_cols": ["c_id", "row", "col"], "time_col": "month_id",
        "id_col": "priogrid_gid", "spatial_cols": ["row", "col"],
        "height": GRID, "width": GRID, "row_offset": 0, "col_offset": 0,
        "index_names": ["month_id", "priogrid_gid"],
        "evaluation_mode": "stochastic", "aggregate_method": "arithmetic_mean",
        "regression_metrics": ["mse", "rmsle"], "classification_metrics": ["ap"],
        "transformations": {k: (COUNTS if k == transform else []) for k in ("identity", "log1p", "asinh")},
        "derivations": {"binary": [{"from": f, "to": g, "threshold": 0} for f, g in zip(COUNTS, GATES)]},
    }
    raw.update(over)
    return ConfigInitializer(raw).get_config()


def volume(df: pd.DataFrame, cfg: dict):
    """The manager's order (hydranet_manager.py:196-259): standardise, sniff, scale, volume, sniff."""
    std = DataFetcher.standardize_raw_df(df.set_index(["month_id", "priogrid_gid"]), cfg)
    sniffer = DataSniffer(cfg)
    sniffer.sniff_ingestion(std)
    scaler = FeatureScaler(cfg)
    scaled = scaler.fit_transform(std)
    handler = VolumeHandler.from_df(scaled, cfg)
    sniffer.sniff_forecast_alignment(scaled, handler, is_forecast=False)
    return std, scaled, scaler, handler


def work_dir(name: str) -> Path:
    """Where a run writes its pictures, arrays and weights. Never inside the repository."""
    base = os.environ.get("LAPTOP_CHECK_OUT")
    if not base:
        sys.exit("set LAPTOP_CHECK_OUT to a folder outside the repository")
    out = Path(base).resolve() / name
    assert not out.is_relative_to(ROOT), "outputs must not land in the repository"
    out.mkdir(parents=True, exist_ok=True)
    return out
