from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from views_hydranet.architectures.fixed_norm import FixedNorm2d
from views_hydranet.architectures.HydraBNrecurrentUnet_06_LSTM4 import ModelOutput

# --- Minimum test count gate ---
# Catches silent test collection failures (e.g., broken imports from
# views_pipeline_core) before they erode coverage unnoticed.
# Only triggers when running the full suite (no specific test paths given).
# Assumes views_pipeline_core is installed (full monorepo environment).
# Without it, ~13 test files fail to collect, reducing count to ~270.
_MINIMUM_EXPECTED_TESTS = 287


def pytest_collection_modifyitems(config, items):
    # Only enforce when running the full test directory (no specific files/paths).
    # Bare `pytest` (no args) is treated as full-suite invocation.
    args = config.invocation_params.args
    positional = [a for a in args if not a.startswith("-")]
    is_full_suite = not positional or all(a in ("tests/", "tests") for a in positional)
    if is_full_suite and len(items) < _MINIMUM_EXPECTED_TESTS:
        raise pytest.UsageError(
            f"Test collection gate: only {len(items)} tests collected, "
            f"expected at least {_MINIMUM_EXPECTED_TESTS}. "
            f"Check for import errors in test files."
        )


def trained_on(model, config, run_type=None):
    """Give a hand-built model the record a trained model carries (#695, #724).

    A trained model carries the first and last month it was trained on and its body, and
    evaluation and forecasting refuse a model without them. A test that builds its model by hand,
    or mocks it, states here that it was trained with its config's body, on the training months
    of its run type's partition entry.
    """
    model.train_months = tuple(config[run_type or config["run_type"]]["train"])
    # #724: a trained model also carries the body it was trained with, and a run refuses a model
    # that carries another one or none.
    model.body = config["body"]
    return model


def mock_volume(first_month, last_month):
    """A stand-in for a volume that holds the months `first_month` to `last_month`."""
    volume = MagicMock()
    volume.month_ids.return_value = np.arange(first_month, last_month + 1)
    volume.shape = (last_month - first_month + 1, 10, 1, 12)
    return volume


@pytest.fixture
def no_history_to_read():
    """For a test file that mocks the data pipeline or the scaler.

    The manager reads the largest training value of each regression target from the history of
    the run (ADR-082). A mocked history has none, so they are given here instead: 1.0 for every
    target. Use it for a whole file with
    ``pytestmark = pytest.mark.usefixtures("no_history_to_read")``.
    """

    def given(history, scaler, *, targets, train_months):
        return {target: 1.0 for target in targets}

    with patch(
        "views_hydranet.manager.hydranet_manager.largest_training_values", side_effect=given
    ):
        yield


class TinyModel(nn.Module):
    """
    Minimal model matching HydraNet's interface contract:
    forward(x, h) -> (reg_pred, cls_pred, h_next), and normalisation layers named in
    NORMALISATION_STAGES, which training measures before the first lesson (ADR-084)

    x: [B, C_in, H, W]
    h: [B, hidden, H, W]
    Returns: reg [B, n_reg, H, W], cls [B, n_cls, H, W], h [B, hidden, H, W]
    """

    NORMALISATION_STAGES = (("norm",),)

    def __init__(self, input_channels, n_reg, n_cls, hidden=4):
        super().__init__()
        self.base = hidden
        # On the classification output only: this stand-in has no gates, so a normalisation inside
        # its unbounded recurrence would make a 36-month forecast run away.
        self.norm = FixedNorm2d(input_channels + hidden)
        self.reg_head = nn.Conv2d(input_channels + hidden, n_reg, 1)
        self.cls_head = nn.Conv2d(input_channels + hidden, n_cls, 1)
        self.h_update = nn.Conv2d(input_channels + hidden, hidden, 1)

    def forward(self, x, h):
        combined = torch.cat([x, h], dim=1)
        raw = self.reg_head(combined)
        # As the real head (ADR-079 Rule 1, #632): softplus on the regression output, and the
        # output from before it in training mode, which the body route reads.
        return ModelOutput(
            reg=F.softplus(raw),
            cls=self.cls_head(self.norm(combined)),
            h_next=self.h_update(combined),
            reg_latent=raw if self.training else None,
        )

    def init_hTtime(self, hidden_channels, H, W):
        return torch.zeros(1, hidden_channels, H, W)


def config_3target(**overrides):
    """Shared 3-target MSE config for tests needing HydraNetConfig validation.

    Used by: test_balancer_freeze.py, test_degenerate_configs.py.

    Override any field: config_3target(freeze_multitask_balancer=True)
    """
    base = {
        "run_type": "calibration",
        "features": ["lr_sb", "lr_ns", "lr_os"],
        "regression_targets": ["lr_sb", "lr_ns", "lr_os"],
        "classification_targets": ["by_sb", "by_ns", "by_os"],
        "height": 8,
        "width": 8,
        "index_names": ["month_id", "priogrid_gid"],
        "time_col": "month_id",
        "id_col": "priogrid_gid",
        "spatial_cols": ["row", "col"],
        "row_offset": 0,
        "col_offset": 0,
        "model": "HydraBNUNet06_LSTM4",
        "window_dim": 4,
        "total_hidden_channels": 16,
        "dropout_rate": 0.1,
        "weight_init": "xavier_norm",
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "windows_per_lesson": 2,
        "scheduler": "none",
        "warmup_steps": 5,
        "clip_grad_norm": True,
        "body": "mse_softplus_point",
        # ADR-082: required for a body that estimates its target.
        "max_forecast_to_training_ratio": 1000.0,
        "loss_class": "bce",
        "total_lessons": 10,
        "n_posterior_samples": 5,
        "np_seed": 42,
        "torch_seed": 42,
        "min_events": 0,
        "slope_ratio": 1.0,
        "roof_ratio": 1.0,
        "max_ratio": 0.9,
        "min_ratio": 0.1,
        "freeze_h": "none",
        "sampling_strategy": "threshold",
        "evaluation_mode": "point",
        "aggregate_method": "arithmetic_mean",
        "prediction_format": "prediction_frame",
        "time_steps": 3,
        "steps": [1, 2, 3],
        "input_channels": 3,
        "output_channels": 1,
        "identity_cols": ["priogrid_gid", "month_id"],
        "transformations": {"log1p": ["lr_sb", "lr_ns", "lr_os"]},
        "derivations": {
            "binary": [
                {"from": "lr_sb", "to": "by_sb", "threshold": 0},
                {"from": "lr_ns", "to": "by_ns", "threshold": 0},
                {"from": "lr_os", "to": "by_os", "threshold": 0},
            ],
        },
    }
    base.update(overrides)
    return base


@pytest.fixture
def valid_config_dict():
    """
    Provides a complete, valid dictionary that satisfies the strict
    HydraNetConfig Pydantic model. These values are pulled from the
    current mission-ready defaults.
    """
    return {
        "model": "HydraBNUNet06_LSTM4",
        "run_type": "validation",
        "steps": list(range(1, 37)),
        "input_channels": 3,
        "output_channels": 1,
        "total_hidden_channels": 32,
        "dropout_rate": 0.125,
        "learning_rate": 0.001,
        "weight_decay": 0.1,
        "windows_per_lesson": 3,
        "scheduler": "WarmupDecay",
        "warmup_steps": 100,
        "total_lessons": 300,
        "n_posterior_samples": 10,
        # Stated, because a distribution body must state it (story #787). One trajectory per
        # pass is also the only value a point body accepts.
        "n_head_samples": 1,
        "body": "mse_softplus_point",
        # ADR-082: required for a body that estimates its target.
        "max_forecast_to_training_ratio": 1000.0,
        "loss_class": "bce",
        "loss_class_gamma": 1.5,
        "loss_class_alpha": 0.75,
        "weight_init": "xavier_norm",
        "clip_grad_norm": True,
        "min_events": 5,
        "slope_ratio": 0.75,
        "roof_ratio": 0.7,
        "freeze_h": "hl",
        "np_seed": 4,
        "torch_seed": 4,
        "window_dim": 32,
        "features": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
        "regression_targets": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
        "classification_targets": ["by_sb_best", "by_ns_best", "by_os_best"],
        "identity_cols": ["c_id", "row", "col"],
        "time_col": "month_id",
        "id_col": "priogrid_gid",
        "spatial_cols": ["row", "col"],
        "height": 180,
        "width": 360,
        "index_names": ["month_id", "priogrid_gid"],
        "row_offset": 0,
        "col_offset": 0,
        "max_ratio": 0.9,
        "min_ratio": 0.1,
        "time_steps": 36,
        "sampling_strategy": "threshold",
        "evaluation_mode": "point",
        "aggregate_method": "arithmetic_mean",
        "transformations": {"log1p": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"], "identity": []},
        "derivations": {
            "binary": [
                {"from": "lr_ged_sb", "to": "by_sb_best", "threshold": 0},
                {"from": "lr_ged_ns", "to": "by_ns_best", "threshold": 0},
                {"from": "lr_ged_os", "to": "by_os_best", "threshold": 0},
            ]
        },
    }


# ───────────────────────────────────────────────────────────────────────────────────────────────
# Leave the frozen dossier trees as we found them.
#
# ⚠️ 23 loaders across 13 test files `exec_module` a tool out of `reports/*/tools/`, and each one
# drops `__pycache__/*.pyc` beside a file that is meant to be frozen. `reports/` is gitignored
# (`.gitignore:203`), so `test_falsification_repo_clean.py` cannot see the mess and a plain
# `pytest` quietly mutates those directories — one of them still held a `cpython-310.pyc` from an
# interpreter this project no longer uses.
#
# ⛔ Deliberately a session-end sweep rather than `sys.dont_write_bytecode = True`: that flag is
# global, so it would disable bytecode caching for EVERY import in the run, not just the dozen
# dossier tools. Flagged by `/code-review max`, 2026-11-03.
# ───────────────────────────────────────────────────────────────────────────────────────────────
def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001 - pytest hook signature
    import shutil
    from pathlib import Path

    reports = Path(__file__).resolve().parent.parent / "reports"
    if not reports.is_dir():
        return
    for cache in reports.glob("*/tools/__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
