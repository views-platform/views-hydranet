"""
Falsification tests for claim:
"This model can run end-to-end both for backtesting/evaluation and for true future forecasts."

Audit date: 2026-04-19
Source: /falsify skill

Originally RED stubs (P-02, P-03, P-04). Converted to GREEN after fixes.
"""

from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pytest

pytest.importorskip("views_pipeline_core")

from views_hydranet.manager.hydranet_manager import HydranetManager
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator

MINIMAL_CFG = {
    "run_type": "calibration",
    "steps": [1],
    "time_steps": 1,
    "input_channels": 3,
    "output_channels": 1,
    "regression_targets": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
    "classification_targets": ["by_sb_best", "by_ns_best", "by_os_best"],
    "identity_cols": ["month_id", "priogrid_gid"],
    "features": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
    "transformations": {
        "identity": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
    },
    "derivations": {
        "binary": [
            {"from": "lr_ged_sb", "to": "by_sb_best", "threshold": 0},
            {"from": "lr_ged_ns", "to": "by_ns_best", "threshold": 0},
            {"from": "lr_ged_os", "to": "by_os_best", "threshold": 0},
        ]
    },
    "height": 4,
    "width": 4,
    "index_names": ["month_id", "priogrid_gid"],
    "time_col": "month_id",
    "id_col": "priogrid_gid",
    "spatial_cols": ["row", "col"],
    "row_offset": 0,
    "col_offset": 0,
    "model": "Dummy",
    "window_dim": 2,
    "total_hidden_channels": 8,
    "dropout_rate": 0.0,
    "weight_init": "norm",
    "h_init": "zero",
    "learning_rate": 0.01,
    "weight_decay": 0.0,
    "windows_per_lesson": 1,
    "scheduler": "none",
    "warmup_steps": 1,
    "clip_grad_norm": True,
    "body": "mse_softplus_point",
    "loss_class": "bce",
    "loss_class_gamma": 1,
    "loss_class_alpha": 1,
    "total_lessons": 1,
    "n_posterior_samples": 2,
    "np_seed": 1,
    "torch_seed": 1,
    "min_events": 0,
    "slope_ratio": 0.1,
    "roof_ratio": 0.1,
    "max_ratio": 0.9,
    "min_ratio": 0.1,
    "freeze_h": "none",
    "sampling_strategy": "threshold",
    "evaluation_mode": "point",
    "aggregate_method": "arithmetic_mean",
}


def _make_manager(tmp_path):
    """Create a minimal mocked HydranetManager."""
    mpm = MagicMock()
    mpm.data_raw = tmp_path
    mpm.artifacts = tmp_path

    import torch

    with patch(
        "views_pipeline_core.managers.model.model.ForecastingModelManager.__init__",
        return_value=None,
    ):
        manager = HydranetManager(model_path=mpm)
        manager.device = torch.device("cpu")
        manager._config_manager = MagicMock()
        manager._wandb_notifications = False
        manager._use_prediction_store = False
        manager.run_timestamp = "test"

    return manager


class TestRedArtifactNameSilentlyIgnored:
    """P-02 (C-56): artifact_name must reach fetch_model_artifact()."""

    def test_artifact_name_forwarded_to_fetcher(self, tmp_path):
        """artifact_name parameter must reach fetch_model_artifact()."""

        manager = _make_manager(tmp_path)

        with (
            patch.object(HydranetManager, "configs", new_callable=PropertyMock) as mock_cfg,
            patch("views_hydranet.manager.hydranet_manager.ModelArtifactFetcher") as mock_art_cls,
        ):
            mock_cfg.return_value = MINIMAL_CFG

            mock_model = MagicMock()
            mock_art_cls.return_value.fetch_model_artifact.return_value = (
                mock_model,
                "test_timestamp",
            )

            manager._load_model_artifact("calibration_model_X")

            mock_art_cls.return_value.fetch_model_artifact.assert_called_once_with(
                model_artifact_name="calibration_model_X"
            )


class TestPartialProjectionSliceOverflow:
    """P-03 (C-57): Partial projection must raise NotImplementedError."""

    def test_partial_projection_raises_not_implemented(self):
        """Partial projection must raise NotImplementedError with clear message."""
        handler = MagicMock()
        handler.shape = (10, 4, 4, 3)

        scaler = MagicMock()
        inference = MagicMock()
        inference.generate_posterior_samples.return_value = (
            np.zeros((5, 4, 4, 1, 2)),
            np.zeros((5, 4, 4, 1, 2)),
        )

        orchestrator = InferenceOrchestrator.__new__(InferenceOrchestrator)
        orchestrator.config = MINIMAL_CFG
        orchestrator.device = MagicMock()
        orchestrator.viz = MagicMock()
        orchestrator.viz.active = False

        with pytest.raises(NotImplementedError, match="Partial projection is not supported"):
            orchestrator._run_inference_pipeline(
                handler,
                scaler,
                inference,
                origin=7,
                origin_idx=0,
                n_origins=1,
                target_names=["lr_ged_sb"],
            )


class TestForecastSnifferNeverCalled:
    """P-04 (C-58): the data pipeline must sniff the handler it actually holds.

    **Amended.** C-58's concern — "forecast mode never validates temporal continuity" — was real.
    Its remedy was not: the pipeline was changed to pass ``is_forecast=True``, and this test
    pinned that. But the forecast branch of ``sniff_forecast_alignment`` requires
    ``min(volume months) == max(df months) + 1``, a volume beginning one month *after* the frame,
    and the CIC (§8) names its second argument ``forecast_handler`` accordingly. The pipeline
    passes ``VolumeHandler.from_df(df)`` — the history volume, which begins where ``df`` begins.
    The condition was unsatisfiable, so every forecasting run raised "Forecast Continuity Broken"
    after a full training run. No forecasting run had ever completed.

    This test could not see that, because it mocks ``DataSniffer``: it asserted the flag was
    passed, never that the check it selects can pass. The guard and its test were added together
    and neither could observe the other failing.

    The property C-58 wanted is not lost. ``VolumeHandler.extrapolate_time`` establishes it by
    construction, and ``test_volume_handler_hard_gates.py::test_extrapolate_time_temporal_
    continuity`` (C-23) pins it. What is asserted here now is the corrected contract: the volume
    the pipeline hands over is a history volume and must be described as one.
    See ``tests/test_forecast_alignment_handler.py`` for the unmocked end of this.
    """

    def test_data_pipeline_sniffs_its_handler_as_history(self, tmp_path):
        """The handler built from `df` must be checked against the history contract."""
        import pandas as pd

        manager = _make_manager(tmp_path)

        df = pd.DataFrame(
            {
                "month_id": sorted(list(range(100, 112)) * 16),
                "priogrid_gid": list(range(1, 17)) * 12,
                "row": [0] * 192,
                "col": [0] * 192,
                "lr_ged_sb": [1.0] * 192,
                "lr_ged_ns": [1.0] * 192,
                "lr_ged_os": [1.0] * 192,
            }
        )

        with (
            patch.object(HydranetManager, "configs", new_callable=PropertyMock) as mock_cfg,
            patch("views_hydranet.manager.hydranet_manager.DataFetcher") as mock_fetch_cls,
            patch("views_hydranet.manager.hydranet_manager.DataSniffer") as mock_sniffer_cls,
        ):
            mock_cfg.return_value = MINIMAL_CFG
            mock_fetch_cls.return_value.fetch_df.return_value = df
            mock_fetch_cls.standardize_raw_df.side_effect = lambda x, y: x

            mock_sniffer = mock_sniffer_cls.return_value
            mock_viz = MagicMock()

            manager._run_data_pipeline(mock_viz, partition_bound=111)  # the last month of df

            mock_sniffer.sniff_forecast_alignment.assert_called_once()
            args, kwargs = mock_sniffer.sniff_forecast_alignment.call_args

            is_forecast = kwargs.get("is_forecast", args[2] if len(args) >= 3 else None)
            assert is_forecast is False, (
                "the pipeline passes VolumeHandler.from_df(df) — a history volume — so it must "
                "be checked against the history contract. is_forecast=True selects a rule only "
                "an extrapolated volume can satisfy, and raises for every run that reaches it."
            )

            # The call is still made, on every run type. C-58's concern was that the sniffer was
            # skipped; that must not quietly become true as a side effect of correcting the flag.
            assert args[0] is not None and args[1] is not None
