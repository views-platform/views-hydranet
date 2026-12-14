"""
Tests for InferenceOrchestrator._run_inference_pipeline() — the shared
Predict → Align → Wrap → Invert → Collapse sequence.

Both public methods (generate_prediction_frames, generate_prediction_frames_streaming)
delegate to _run_inference_pipeline(). These tests verify the method exists and that
both callers route through it.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tests._training_support_for import never_refusing
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_config(mode="stochastic"):
    return {
        "regression_targets": ["lr_ged_sb"],
        "classification_targets": ["by_sb_best"],
        "features": ["lr_ged_sb"],
        "evaluation_mode": mode,
        "aggregate_method": "arithmetic_mean",
        "n_posterior_samples": 2,
        "freeze_h": "none",
        "sampling_strategy": "threshold",
        "time_steps": 2,
        "steps": [1, 2],
        "body": "mse_softplus_point",
        "max_forecast_to_training_ratio": 1000.0,  # ADR-082: required for this body
    }


def _make_orchestrator(config=None):
    cfg = config or _make_config()
    model = MagicMock()
    device = MagicMock()
    device.type = "cpu"
    device.__str__ = lambda self: "cpu"
    return InferenceOrchestrator(cfg, model, device, largest_training_values=never_refusing(cfg))


# ---------------------------------------------------------------------------
# RED TESTS — _run_inference_pipeline must exist
# ---------------------------------------------------------------------------


class TestGreenAdr039PipelineMethodExists:
    """RED GATE: The shared pipeline method must exist after refactor."""

    def test_method_exists(self):
        """InferenceOrchestrator must have _run_inference_pipeline as a method."""
        orch = _make_orchestrator()
        assert hasattr(orch, "_run_inference_pipeline"), (
            "InferenceOrchestrator is missing _run_inference_pipeline(). "
            "Steps 1-5 of generate_prediction_frames / "
            "generate_prediction_frames_streaming must be extracted to this "
            "shared private method to enforce parity."
        )

    def test_method_is_callable(self):
        """_run_inference_pipeline must be callable."""
        orch = _make_orchestrator()
        assert callable(getattr(orch, "_run_inference_pipeline", None)), (
            "_run_inference_pipeline must be a callable method."
        )


# ---------------------------------------------------------------------------
# STRUCTURAL PARITY TESTS — all three paths must call the shared method
# ---------------------------------------------------------------------------


def _readable_window_mock(n_steps: int = 1, first_month: int = 100):
    """A window mock `_months_of` can read (ADR-074).

    These parity tests mock the shared pipeline to assert that both loops call it. The orchestrator
    now also records what each origin emitted, which means reading the window's time channel — so
    the mock must be readable. It is given a real array rather than a MagicMock because the
    recorder refuses a window it cannot verify, which is deliberate: a manifest it could not stand
    behind should not be written.
    """
    window = MagicMock()
    window.channel_map = ("month_id", "priogrid_gid")
    window.time_col = "month_id"
    window.get_axis_idx.return_value = 0
    window.data = np.stack(
        [np.full((1, 1, 2), float(first_month + k)) for k in range(n_steps)], axis=0
    )
    return window


class TestGreenAdr039PipelineParity:
    """
    After the refactor, all three public methods must delegate Steps 1-5
    to _run_inference_pipeline. This test verifies the shared method is called.
    """

    def test_generate_prediction_frames_calls_shared_pipeline(self):
        """generate_prediction_frames must delegate to _run_inference_pipeline."""
        orch = _make_orchestrator()
        if not hasattr(orch, "_run_inference_pipeline"):
            pytest.skip("_run_inference_pipeline not yet implemented")

        mock_pred = MagicMock()
        mock_window = _readable_window_mock()
        mock_assembler_cls = MagicMock()
        _frame = MagicMock()
        _frame.n_rows = 2
        mock_assembler_cls.return_value.assemble_evaluation.return_value = {"lr_ged_sb": _frame}

        with (
            patch.object(orch, "_run_inference_pipeline", return_value=(mock_pred, mock_window)),
            patch("views_hydranet.utils.inference_orchestrator.HydraNetInference"),
            patch(
                "views_hydranet.utils.inference_orchestrator.PredictionFrameAssembler",
                mock_assembler_cls,
            ),
        ):
            handler = MagicMock()
            handler.shape = (10, 4, 4, 5)
            scaler = MagicMock()
            orch.generate_prediction_frames(
                handler,
                scaler,
                origins=[5],
                all_targets=["lr_ged_sb", "by_sb_best"],
            )
            orch._run_inference_pipeline.assert_called_once()

    def test_streaming_calls_shared_pipeline(self):
        """generate_prediction_frames_streaming must delegate to _run_inference_pipeline."""
        orch = _make_orchestrator()
        if not hasattr(orch, "_run_inference_pipeline"):
            pytest.skip("_run_inference_pipeline not yet implemented")

        mock_pred = MagicMock()
        mock_window = _readable_window_mock()
        mock_assembler_cls = MagicMock()
        _frame = MagicMock()
        _frame.n_rows = 2
        mock_assembler_cls.return_value.assemble_evaluation.return_value = {"lr_ged_sb": _frame}

        with (
            patch.object(orch, "_run_inference_pipeline", return_value=(mock_pred, mock_window)),
            patch("views_hydranet.utils.inference_orchestrator.HydraNetInference"),
            patch(
                "views_hydranet.utils.inference_orchestrator.PredictionFrameAssembler",
                mock_assembler_cls,
            ),
        ):
            handler = MagicMock()
            handler.shape = (10, 4, 4, 5)
            scaler = MagicMock()
            sink = MagicMock()
            orch.generate_prediction_frames_streaming(
                handler,
                scaler,
                origins=[5],
                all_targets=["lr_ged_sb", "by_sb_best"],
                origin_sink=sink,
            )
            orch._run_inference_pipeline.assert_called_once()
