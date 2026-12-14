from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("views_pipeline_core")

from views_frames import PredictionFrame, SpatialLevel, SpatioTemporalIndex

from tests.conftest import trained_on  # noqa: E402
from views_hydranet.manager.hydranet_manager import HydranetManager


def _pf_dict(values: dict[str, float], n: int, month_id: int = 124) -> dict:
    """Build a mock list[dict[str, PredictionFrame]] for generate_prediction_frames."""
    time_arr = np.array([month_id] * n, dtype=np.int32)
    unit_arr = np.array(range(1, n + 1), dtype=np.int32)
    return {
        target: PredictionFrame(
            y_pred=np.full((n, 1), val),
            index=SpatioTemporalIndex(time=time_arr, unit=unit_arr, level=SpatialLevel.PGM),
        )
        for target, val in values.items()
    }


# AUDIT CONFIG: Point mode, arithmetic mean, heterogeneous scales
AUDIT_CFG = {
    "run_type": "calibration",
    # The partition table, as a real run's config carries it (#695). Data: months 100-123.
    "calibration": {"train": (100, 122), "test": (123, 123)},
    "forecasting": {"train": (100, 123), "test": (124, 124)},
    "steps": [1],
    "time_steps": 1,
    "input_channels": 3,
    "output_channels": 1,
    "regression_targets": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
    "classification_targets": ["by_sb_best", "by_ns_best", "by_os_best"],
    "identity_cols": ["month_id", "priogrid_gid"],
    "features": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
    "transformations": {
        "log1p": ["lr_ged_sb"],
        "asinh": ["lr_ged_ns"],
        "identity": ["lr_ged_os"],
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
    "max_forecast_to_training_ratio": 1000.0,  # ADR-082: required for this body
    "loss_class": "bce",
    "loss_class_gamma": 1,
    "loss_class_alpha": 1,
    "total_lessons": 1,
    "n_posterior_samples": 10,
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


class TestRedManagerEvalHardAudit:
    """8 Hard Gates to falsify the Survival Sequence orchestration."""

    def test_gates_1_to_8_eval_survival(self, tmp_path):
        mpm = MagicMock()
        mpm.data_raw = tmp_path
        mpm.artifacts = tmp_path

        # 1. Setup History
        df_hist = pd.DataFrame(
            {
                "month_id": sorted(list(range(100, 124)) * 16),
                "priogrid_gid": list(range(1, 17)) * 24,
                "row": [0] * 384,
                "col": [0] * 384,
                "lr_ged_sb": [10.0] * 384,
                "lr_ged_ns": [10.0] * 384,
                "lr_ged_os": [10.0] * 384,
            }
        )

        with patch(
            "views_pipeline_core.managers.model.model.ForecastingModelManager.__init__",
            return_value=None,
        ):
            manager = HydranetManager(model_path=mpm)
            manager.device = torch.device("cpu")
            manager._config_manager = MagicMock()
            manager._wandb_notifications = False
            manager._use_prediction_store = False

            with patch.object(HydranetManager, "configs", new_callable=PropertyMock) as mock_cfg:
                mock_cfg.return_value = AUDIT_CFG

                with (
                    patch("views_hydranet.manager.hydranet_manager.DataFetcher") as mock_fetch_cls,
                    patch(
                        "views_hydranet.manager.hydranet_manager.ModelArtifactFetcher"
                    ) as mock_art_fetch_cls,
                    patch(
                        "views_hydranet.manager.hydranet_manager.InferenceOrchestrator"
                    ) as mock_eval_cls,
                ):
                    # 1. Mock DataFetcher
                    mock_fetch_cls.return_value.fetch_df.return_value = df_hist
                    mock_fetch_cls.standardize_raw_df.side_effect = lambda x, y: x

                    # 2. Mock ModelFetcher
                    mock_art_fetch_cls.return_value.fetch_model_artifact.return_value = (
                        trained_on(MagicMock(), AUDIT_CFG),
                        "audit",
                    )

                    # 3. Mock Evaluator — generate_prediction_frames returns
                    # list[dict[str, PredictionFrame]] (pandas-free path)
                    mock_eval_cls.return_value.generate_prediction_frames.return_value = [
                        _pf_dict(
                            {
                                "lr_ged_sb": 100.0,
                                "lr_ged_ns": 100.0,
                                "lr_ged_os": 100.0,
                                "by_sb_best": 0.9,
                                "by_ns_best": 0.9,
                                "by_os_best": 0.9,
                            },
                            n=16,
                        )
                    ]

                    # RUN EVALUATION
                    results = manager._evaluate_model_artifact(eval_type="audit")
                    pf_sb = results["lr_ged_sb"][0]
                    pf_by_sb = results["by_sb_best"][0]
                    pf_ns = results["lr_ged_ns"][0]

                    # GATES
                    np.testing.assert_allclose(pf_sb.values[0, 0], 100.0, rtol=1e-5)
                    assert isinstance(pf_sb.values[0, 0], (float, np.floating))
                    assert "lr_ged_sb" in results
                    assert "by_sb_best" in results
                    assert pf_sb.values.ndim == 2
                    np.testing.assert_allclose(pf_by_sb.values[0, 0], 0.9, rtol=1e-5)
                    assert pf_sb.values.ndim == 2  # Dense array, no list-in-cell
                    np.testing.assert_allclose(pf_ns.values[0, 0], 100.0, rtol=1e-5)

    def test_gate_8_nuke_proof_heterogeneous(self, tmp_path):
        """Hard Gate 8: Verify multiple inverse functions in one volume."""
        mpm = MagicMock()
        mpm.data_raw = tmp_path
        mpm.artifacts = tmp_path

        df_hist = pd.DataFrame(
            {
                "month_id": sorted(list(range(100, 124)) * 16),
                "priogrid_gid": list(range(1, 17)) * 24,
                "row": [0] * 384,
                "col": [0] * 384,
                "lr_ged_sb": [1.0] * 384,
                "lr_ged_ns": [1.0] * 384,
                "lr_ged_os": [1.0] * 384,
            }
        )

        with patch(
            "views_pipeline_core.managers.model.model.ForecastingModelManager.__init__",
            return_value=None,
        ):
            manager = HydranetManager(model_path=mpm)
            manager.device = torch.device("cpu")
            manager._config_manager = MagicMock()
            manager._wandb_notifications = False
            manager._use_prediction_store = False
            with patch.object(
                HydranetManager,
                "configs",
                new_callable=PropertyMock,
            ) as mock_cfg:
                mock_cfg.return_value = AUDIT_CFG
                with (
                    patch("views_hydranet.manager.hydranet_manager.DataFetcher") as mock_fetch_cls,
                    patch(
                        "views_hydranet.manager.hydranet_manager.ModelArtifactFetcher"
                    ) as mock_art_fetch_cls,
                    patch(
                        "views_hydranet.manager.hydranet_manager.InferenceOrchestrator"
                    ) as mock_eval_cls,
                ):
                    mock_fetch_cls.return_value.fetch_df.return_value = df_hist
                    mock_fetch_cls.standardize_raw_df.side_effect = lambda x, y: x
                    mock_art_fetch_cls.return_value.fetch_model_artifact.return_value = (
                        trained_on(MagicMock(), AUDIT_CFG),
                        "audit",
                    )

                    mock_eval_cls.return_value.generate_prediction_frames.return_value = [
                        _pf_dict(
                            {
                                "lr_ged_sb": 10.0,
                                "lr_ged_ns": 10.0,
                                "lr_ged_os": 10.0,
                                "by_sb_best": 0.5,
                                "by_ns_best": 0.5,
                                "by_os_best": 0.5,
                            },
                            n=16,
                        )
                    ]

                    results = manager._evaluate_model_artifact(eval_type="audit")
                    np.testing.assert_allclose(
                        results["lr_ged_sb"][0].values[0, 0],
                        10.0,
                        rtol=1e-5,
                    )
                    np.testing.assert_allclose(
                        results["lr_ged_ns"][0].values[0, 0],
                        10.0,
                        rtol=1e-5,
                    )

    def test_gates_9_to_16_forecast_survival(self, tmp_path):
        """Hard Gates 9-16: Falsify the Survival Sequence in the Forecasting path."""
        mpm = MagicMock()
        mpm.data_raw = tmp_path
        mpm.artifacts = tmp_path

        df_hist = pd.DataFrame(
            {
                "month_id": sorted(list(range(100, 124)) * 16),
                "priogrid_gid": list(range(1, 17)) * 24,
                "row": [0] * 384,
                "col": [0] * 384,
                "lr_ged_sb": [10.0] * 384,
                "lr_ged_ns": [10.0] * 384,
                "lr_ged_os": [10.0] * 384,
            }
        )

        with patch(
            "views_pipeline_core.managers.model.model.ForecastingModelManager.__init__",
            return_value=None,
        ):
            manager = HydranetManager(model_path=mpm)
            manager.device = torch.device("cpu")
            manager._config_manager = MagicMock()
            manager._wandb_notifications = False
            manager._use_prediction_store = False

            with patch.object(HydranetManager, "configs", new_callable=PropertyMock) as mock_cfg:
                mock_cfg.return_value = {**AUDIT_CFG, "run_type": "forecasting"}

                with (
                    patch("views_hydranet.manager.hydranet_manager.DataFetcher") as mock_fetch_cls,
                    patch(
                        "views_hydranet.manager.hydranet_manager.ModelArtifactFetcher"
                    ) as mock_art_fetch_cls,
                    patch(
                        "views_hydranet.utils.inference_orchestrator.HydraNetInference"
                    ) as mock_inf_cls,
                    patch("views_hydranet.manager.hydranet_manager.DataSniffer"),
                ):
                    # 5. EXECUTE (ADR 038 Unified Flow)
                    mock_fetch_cls.return_value.fetch_df.return_value = df_hist
                    mock_fetch_cls.standardize_raw_df.side_effect = lambda x, y: x

                    # Ensure mock model satisfies isinstance(model, Module)
                    mock_model = trained_on(
                        MagicMock(spec=torch.nn.Module), AUDIT_CFG, "forecasting"
                    )
                    mock_art_fetch_cls.return_value.fetch_model_artifact.return_value = (
                        mock_model,
                        "audit",
                    )

                    # posterior: (T, H, W, C) -> 3 targets * 2 heads = 6 channels
                    posterior = np.zeros((1, 4, 4, 6))
                    posterior[:, :, :, 0] = np.log1p(50.0)
                    mock_inf_cls.return_value.generate_posterior_samples.return_value = (
                        posterior,
                        None,
                    )

                    # RUN FORECAST
                    results = manager._forecast_model_artifact()
                    pf_sb = results["lr_ged_sb"]

                    # GATES
                    np.testing.assert_allclose(pf_sb.values[0, 0], 50.0, rtol=1e-5)
                    assert isinstance(pf_sb.values[0, 0], (float, np.floating))
                    assert pf_sb.identifiers["time"][0] == 124


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
