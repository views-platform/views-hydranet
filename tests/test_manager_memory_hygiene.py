"""
Runtime memory hygiene tests for HydranetManager.

Verifies that _run_data_pipeline:
  1. Calls gc.collect() after consuming the DataFrame.
  2. Is used by all 3 artifact methods (train, evaluate, forecast).
"""

from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("views_pipeline_core")

from tests.conftest import mock_volume, trained_on  # noqa: E402
from views_hydranet.manager.hydranet_manager import HydranetManager

pytestmark = pytest.mark.usefixtures("no_history_to_read")  # the data is mocked (ADR-082)

# Minimal config sufficient for the manager paths under test
_CFG = {
    "run_type": "calibration",
    # Made-up months: the test range has to be at least as long as the forecast (36 steps).
    "calibration": {"train": (1, 60), "test": (61, 108)},
    "forecasting": {"train": (1, 108), "test": (109, 144)},
    "model": "HydraBNUNet06_LSTM4",
    "body": "mse_softplus_point",
    "max_forecast_to_training_ratio": 1000.0,  # ADR-082: required for this body
    "time_col": "month_id",
    "id_col": "priogrid_gid",
    "spatial_cols": ["row", "col"],
    "regression_targets": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
    "classification_targets": ["by_sb_best", "by_ns_best", "by_os_best"],
    "features": ["feat_a"],
    "steps": list(range(1, 37)),
    "sweep": False,
    "diagnostic_visualizations": False,
    "evaluation_mode": "point",
    "aggregate_method": "arithmetic_mean",
    "np_seed": 42,
    "torch_seed": 42,
}

_ROWS = 100
_DF = pd.DataFrame(
    {
        "month_id": np.tile(np.arange(1, 11), 10),
        "priogrid_gid": np.repeat(np.arange(1, 11), 10),
        "row": np.repeat(np.arange(1, 11), 10),
        "col": np.ones(_ROWS, dtype=int),
        "c_id": np.ones(_ROWS, dtype=int),
        "lr_ged_sb": np.random.rand(_ROWS),
        "lr_ged_ns": np.random.rand(_ROWS),
        "lr_ged_os": np.random.rand(_ROWS),
        "by_sb_best": np.random.rand(_ROWS),
        "by_ns_best": np.random.rand(_ROWS),
        "by_os_best": np.random.rand(_ROWS),
        "feat_a": np.random.rand(_ROWS),
    }
)


def _mock_manager(tmp_path):
    """Create a minimal mocked HydranetManager instance."""
    with patch.object(HydranetManager, "__init__", lambda self, *a, **kw: None):
        mgr = HydranetManager.__new__(HydranetManager)
        mgr.device = torch.device("cpu")
        mpm = MagicMock()
        mpm.data_raw = tmp_path
        mpm.artifacts = tmp_path / "artifacts"
        mpm.artifacts.mkdir(exist_ok=True)
        mgr._model_path = mpm
        mgr.run_timestamp = "test_ts"
        return mgr


class TestGreenRunDataPipelineCallsGcCollect:
    """Runtime test: _run_data_pipeline must call gc.collect()."""

    def test_gc_collect_called(self, tmp_path):
        mgr = _mock_manager(tmp_path)

        with (
            patch.object(HydranetManager, "configs", new_callable=PropertyMock) as mock_cfg,
            patch("views_hydranet.manager.hydranet_manager.DataFetcher") as mock_fetch_cls,
            patch("views_hydranet.manager.hydranet_manager.FeatureScaler") as mock_scaler_cls,
            patch("views_hydranet.manager.hydranet_manager.DataSniffer"),
            patch("views_hydranet.manager.hydranet_manager.VolumeHandler") as mock_vh_cls,
            patch("views_hydranet.manager.hydranet_manager.gc") as mock_gc,
        ):
            mock_cfg.return_value = _CFG
            mock_fetch_cls.return_value.fetch_df.return_value = _DF.copy()
            mock_fetch_cls.standardize_raw_df.return_value = _DF.copy()
            mock_scaler_cls.return_value.fit_transform.return_value = _DF.copy()
            mock_handler = MagicMock()
            mock_handler.shape = (10, 10, 1, 12)
            mock_vh_cls.from_df.return_value = mock_handler

            viz = MagicMock()
            mgr._run_data_pipeline(viz, partition_bound=int(_DF["month_id"].max()))

            assert mock_gc.collect.called, (
                "_run_data_pipeline() must call gc.collect() to release "
                "the DataFrame memory after volume construction."
            )


class TestGreenArtifactMethodsDelegateToSharedPipeline:
    """Runtime tests: all 3 artifact methods must call _run_data_pipeline."""

    def test_train_delegates(self, tmp_path):
        mgr = _mock_manager(tmp_path)
        with (
            patch.object(HydranetManager, "configs", new_callable=PropertyMock) as mock_cfg,
            patch.object(mgr, "_run_data_pipeline") as mock_pipeline,
            patch.object(mgr, "_run_preflight_check"),
            patch("views_hydranet.manager.hydranet_manager.ConfigInitializer") as mock_ci,
            patch(
                "views_hydranet.manager.hydranet_manager.train_model_artifact",
                return_value=(MagicMock(), {}),
            ),
            patch("views_hydranet.manager.hydranet_manager.VisualDiagnostics"),
            patch("views_hydranet.manager.hydranet_manager.log_device_report"),
            patch("views_hydranet.manager.hydranet_manager.log_training_summary"),
        ):
            mock_cfg.return_value = _CFG
            mock_ci.return_value.get_config.return_value = _CFG
            # The volume must hold the partition's training months, or training stops (#695).
            first, last = _CFG["calibration"]["train"]
            handler = MagicMock()
            handler.month_ids.return_value = np.arange(first, last + 1)
            mock_pipeline.return_value = (handler, MagicMock(), MagicMock())

            mgr._train_model_artifact()
            # Training hands the pipeline the partition's last training month (#695).
            mock_pipeline.assert_called_once()
            assert mock_pipeline.call_args.kwargs == {
                "partition_bound": _CFG["calibration"]["train"][1]
            }

    def test_setup_evaluation_delegates(self, tmp_path):
        mgr = _mock_manager(tmp_path)
        with (
            patch.object(HydranetManager, "configs", new_callable=PropertyMock) as mock_cfg,
            patch.object(mgr, "_run_data_pipeline") as mock_pipeline,
            patch.object(mgr, "_run_preflight_check"),
            patch("views_hydranet.manager.hydranet_manager.ConfigInitializer") as mock_ci,
            patch("views_hydranet.manager.hydranet_manager.VisualDiagnostics"),
            patch("views_hydranet.manager.hydranet_manager.log_device_report"),
        ):
            mock_cfg.return_value = _CFG
            mock_ci.return_value.get_config.return_value = _CFG
            # The data of a calibration run: from the first training to the last test month.
            mock_handler = mock_volume(
                _CFG["calibration"]["train"][0], _CFG["calibration"]["test"][1]
            )
            mock_pipeline.return_value = (mock_handler, MagicMock(), MagicMock())

            mgr._setup_evaluation("calibration", trained_on(MagicMock(), _CFG))
            mock_pipeline.assert_called_once()

    def test_forecast_delegates(self, tmp_path):
        mgr = _mock_manager(tmp_path)
        with (
            patch.object(HydranetManager, "configs", new_callable=PropertyMock) as mock_cfg,
            patch.object(mgr, "_run_data_pipeline") as mock_pipeline,
            patch.object(mgr, "_run_preflight_check"),
            patch("views_hydranet.manager.hydranet_manager.ConfigInitializer") as mock_ci,
            patch("views_hydranet.manager.hydranet_manager.ModelArtifactFetcher") as mock_maf,
            patch("views_hydranet.manager.hydranet_manager.InferenceOrchestrator") as mock_orc_cls,
            patch("views_hydranet.manager.hydranet_manager.VisualDiagnostics"),
            patch("views_hydranet.manager.hydranet_manager.log_device_report"),
        ):
            forecast_cfg = {**_CFG, "run_type": "forecasting"}
            mock_cfg.return_value = forecast_cfg
            mock_ci.return_value.get_config.return_value = forecast_cfg
            mock_maf.return_value.fetch_model_artifact.return_value = (
                trained_on(MagicMock(), forecast_cfg),
                "artifact",
            )
            mock_handler = mock_volume(*forecast_cfg["forecasting"]["train"])
            mock_pipeline.return_value = (mock_handler, MagicMock(), MagicMock())
            mock_orc_cls.return_value.generate_prediction_frames.return_value = [
                {
                    t: MagicMock()
                    for t in (_CFG["regression_targets"] + _CFG["classification_targets"])
                }
            ]

            mgr._forecast_model_artifact()
            mock_pipeline.assert_called_once()
