from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("views_pipeline_core")

from tests.conftest import trained_on  # noqa: E402
from views_hydranet.architectures.HydraBNrecurrentUnet_06_LSTM4 import HydraBNUNet06_LSTM4
from views_hydranet.manager.hydranet_manager import HydranetManager

pytestmark = pytest.mark.usefixtures("no_history_to_read")  # the data is mocked (ADR-082)

# Minimal valid config for the Boring Architecture (Updated for ADR 020)
TOY_CONFIG = {
    "run_type": "calibration",
    # The partition table, as a real run's config carries it (#695). Toy data: months 100-109.
    "calibration": {"train": (100, 108), "test": (109, 109)},
    "forecasting": {"train": (100, 109), "test": (110, 110)},
    "steps": [1],
    "n_posterior_samples": 2,
    "total_lessons": 1,
    "windows_per_lesson": 1,
    "input_channels": 3,
    "output_channels": 1,
    "model": "HydraBNUNet06_LSTM4",
    "window_dim": 4,
    "height": 4,
    "width": 4,
    "total_hidden_channels": 32,
    "dropout_rate": 0.0,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "scheduler": "WarmupDecay",
    "warmup_steps": 1,
    "body": "mse_softplus_point",
    "max_forecast_to_training_ratio": 1000.0,  # ADR-082: required for this body
    "loss_class": "bce",
    "loss_class_gamma": 1,
    "loss_class_alpha": 1,
    "freeze_h": "hl",
    "sampling_strategy": "threshold",
    "evaluation_mode": "stochastic",
    "aggregate_method": "geometric_mean",
    "np_seed": 4,
    "torch_seed": 4,
    "min_events": 0,
    "slope_ratio": 0.5,
    "roof_ratio": 0.5,
    "max_ratio": 0.95,
    "min_ratio": 0.05,
    "time_steps": 1,
    # Ledger Roles
    "time_col": "month_id",
    "id_col": "priogrid_gid",
    "index_names": ["month_id", "priogrid_gid"],
    "spatial_cols": ["row", "col"],
    "row_offset": 0,
    "col_offset": 0,
    "features": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
    "identity_cols": ["month_id", "priogrid_gid", "row", "col"],
    # Outbound / Evaluation (ADR 032 Alignment)
    "classification_targets": ["by_sb_best", "by_ns_best", "by_os_best"],
    "regression_targets": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"],
    # ADR 046 Compliance
    "transformations": {"log1p": ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"], "identity": []},
    "derivations": {
        "binary": [
            {"from": "lr_ged_sb", "to": "by_sb_best", "threshold": 0},
            {"from": "lr_ged_ns", "to": "by_ns_best", "threshold": 0},
            {"from": "lr_ged_os", "to": "by_os_best", "threshold": 0},
        ]
    },
}


@pytest.fixture
def toy_dataframe():
    """Generates a perfectly aligned 4x4 grid over 10 months."""
    rows = []
    for t in range(100, 110):
        for r in range(4):
            for c in range(4):
                rows.append(
                    {
                        "month_id": t,
                        "priogrid_gid": r * 4 + c + 1,
                        "row": r,
                        "col": c,
                        "lr_ged_sb": 0.5,
                        "lr_ged_ns": 0.1,
                        "lr_ged_os": 0.0,
                    }
                )
    return pd.DataFrame(rows)


class TestGreen:
    """Green: End-to-end pipeline flow (DataFrame -> Inference -> PredictionFrame)."""

    @patch("views_hydranet.manager.hydranet_manager.FeatureScaler")
    @patch("views_hydranet.manager.hydranet_manager.DataFetcher")
    @patch("views_hydranet.manager.hydranet_manager.ConfigInitializer")
    @patch(
        "views_pipeline_core.managers.model.model.ForecastingModelManager.__init__",
        return_value=None,
    )
    def test_evaluate_model_artifact_flow(
        self,
        mock_fmm_init,
        mock_config_init,
        mock_fetcher_cls,
        mock_scaler_cls,
        toy_dataframe,
        tmp_path,
    ):
        # 1. Setup Environment
        mock_fetcher_instance = mock_fetcher_cls.return_value
        mock_fetcher_instance.fetch_df.return_value = toy_dataframe
        # Standardize just returns the df
        mock_fetcher_cls.standardize_raw_df.side_effect = lambda df, cfg: df

        # Config Handshake bypass
        mock_config_init.return_value.get_config.return_value = TOY_CONFIG

        # Scaler Mock
        mock_scaler = mock_scaler_cls.return_value
        # Matches regression outputs
        mock_scaler.configured_columns = ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"]
        mock_scaler.fit_transform.side_effect = lambda df: df
        mock_scaler.inverse_transform.side_effect = lambda df: df
        # NEW: Support volume inversion in the mock
        mock_scaler.inverse_transform_volume.side_effect = lambda vh: vh

        # Mock ModelPathManager
        mpm = MagicMock()
        mpm.data_raw = tmp_path
        mpm.artifacts = tmp_path

        # 2. Instantiate Manager
        manager = HydranetManager(model_path=mpm)
        manager.device = torch.device("cpu")

        # FIX: Mock the configs property using PropertyMock since we mocked __init__
        with patch(
            "views_pipeline_core.managers.model.model.ForecastingModelManager.configs",
            new_callable=PropertyMock,
        ) as mock_configs_prop:
            mock_configs_prop.return_value = TOY_CONFIG

            real_model = HydraBNUNet06_LSTM4(
                input_channels=3, total_hidden_channels=32, output_channels=1, dropout_rate=0.0
            )
            trained_on(real_model, TOY_CONFIG)

            with (
                patch(
                    "views_hydranet.manager.hydranet_manager.ModelArtifactFetcher"
                ) as mock_art_fetch_cls,
                patch(
                    "views_hydranet.manager.hydranet_manager.InferenceOrchestrator"
                ) as mock_eval_cls,
            ):
                mock_art_fetch_cls.return_value.fetch_model_artifact.return_value = (
                    real_model,
                    "toy_artifact",
                )

                # Mock Orchestrator output — generate_prediction_frames returns
                # list[dict[str, PredictionFrame]] directly (pandas-free path)
                from views_frames import PredictionFrame, SpatialLevel, SpatioTemporalIndex

                N = len(toy_dataframe)
                time_arr = toy_dataframe["month_id"].values
                unit_arr = toy_dataframe["priogrid_gid"].values
                _pf_per_target = {
                    t: PredictionFrame(
                        y_pred=np.full((N, 1), 0.5),
                        index=SpatioTemporalIndex(
                            time=time_arr, unit=unit_arr, level=SpatialLevel.PGM
                        ),
                    )
                    for t in [
                        "lr_ged_sb",
                        "lr_ged_ns",
                        "lr_ged_os",
                        "by_sb_best",
                        "by_ns_best",
                        "by_os_best",
                    ]
                }
                mock_eval_cls.return_value.generate_prediction_frames.return_value = [
                    _pf_per_target
                ]

                # 4. EXECUTE THE CRITICAL PATH
                predictions = manager._evaluate_model_artifact(eval_type="calibration")

                # 5. Verify Output — dict[str, list[PredictionFrame]]
                assert isinstance(predictions, dict)
                assert len(predictions) == 6  # 3 reg + 3 cls targets

                # Verify all target keys present
                assert "lr_ged_sb" in predictions
                assert "by_sb_best" in predictions
                assert "lr_ged_ns" in predictions

                # Verify each value is a non-empty list of PredictionFrames
                pf_sb = predictions["lr_ged_sb"][0]
                assert pf_sb.values.ndim == 2
                assert len(pf_sb.values) > 0

                # Verify prediction values are numerically valid (C-67)
                for target, pf_list in predictions.items():
                    pf = pf_list[0]
                    assert np.isfinite(pf.values).all(), (
                        f"Target {target}: predictions contain NaN/Inf"
                    )

                # Verify identifiers preserved
                assert "time" in pf_sb.identifiers
                assert "unit" in pf_sb.identifiers

    @patch("views_hydranet.manager.hydranet_manager.DataSniffer")
    @patch("views_hydranet.manager.hydranet_manager.FeatureScaler")
    @patch("views_hydranet.manager.hydranet_manager.DataFetcher")
    @patch("views_hydranet.manager.hydranet_manager.ConfigInitializer")
    @patch(
        "views_pipeline_core.managers.model.model.ForecastingModelManager.__init__",
        return_value=None,
    )
    def test_forecast_model_artifact_flow(
        self,
        mock_fmm_init,
        mock_config_init,
        mock_fetcher_cls,
        mock_scaler_cls,
        mock_sniffer_cls,
        toy_dataframe,
        tmp_path,
    ):
        # 1. Setup Environment
        mock_fetcher_instance = mock_fetcher_cls.return_value
        mock_fetcher_instance.fetch_df.return_value = toy_dataframe
        mock_fetcher_cls.standardize_raw_df.side_effect = lambda df, cfg: df
        forecast_config = {**TOY_CONFIG, "run_type": "forecasting"}
        mock_config_init.return_value.get_config.return_value = forecast_config

        mock_scaler = mock_scaler_cls.return_value
        mock_scaler.configured_columns = ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"]
        mock_scaler.fit_transform.side_effect = lambda df: df
        mock_scaler.inverse_transform.side_effect = lambda df: df
        mock_scaler.inverse_transform_volume.side_effect = lambda vh: vh

        mpm = MagicMock()
        mpm.data_raw = tmp_path
        mpm.artifacts = tmp_path

        manager = HydranetManager(model_path=mpm)
        manager.device = torch.device("cpu")

        with patch(
            "views_pipeline_core.managers.model.model.ForecastingModelManager.configs",
            new_callable=PropertyMock,
        ) as mock_configs_prop:
            mock_configs_prop.return_value = forecast_config

            real_model = trained_on(HydraBNUNet06_LSTM4(3, 32, 1, 0.0), forecast_config)
            with (
                patch(
                    "views_hydranet.manager.hydranet_manager.ModelArtifactFetcher"
                ) as mock_art_fetch_cls,
                patch(
                    "views_hydranet.utils.inference_orchestrator.HydraNetInference"
                ) as mock_inf_cls,
            ):
                mock_art_fetch_cls.return_value.fetch_model_artifact.return_value = (
                    real_model,
                    "toy_artifact",
                )

                # Mock Inference Result
                # TOY_CONFIG has 3 reg target and 3 cls targets.
                # Total 6 signal channels.
                # Shape must be [T, H, W, C, S] for numpy input to wrap_predictions
                posterior = np.zeros((1, 4, 4, 6, 2))
                mock_inf_cls.return_value.generate_posterior_samples.return_value = (
                    posterior,
                    None,
                )

                # 4. EXECUTE FORECAST PATH
                forecasts = manager._forecast_model_artifact()

                # 5. Verify Output — dict[str, PredictionFrame]
                assert isinstance(forecasts, dict)
                assert len(forecasts) == 6  # 3 reg + 3 cls targets

                assert "lr_ged_sb" in forecasts
                assert "by_sb_best" in forecasts

                pf_sb = forecasts["lr_ged_sb"]
                assert pf_sb.values.ndim == 2
                assert len(pf_sb.values) > 0
                assert "time" in pf_sb.identifiers
                assert "unit" in pf_sb.identifiers

                # Verify prediction values are numerically valid (C-67)
                for target, pf in forecasts.items():
                    assert np.isfinite(pf.values).all(), (
                        f"Target {target}: forecast contains NaN/Inf"
                    )
