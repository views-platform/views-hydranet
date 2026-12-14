"""
A forecast that holds a value that is not finite is refused, not delivered (#707).

The model works in log1p space. A value there can be finite and still become infinite when it is
inverted to counts: `expm1` of anything above about 88.7 overflows float32. The check that ran
before the inversion therefore saw nothing wrong, and the forecast was written with infinite
values in it.

These tests drive the real orchestrator, the real FeatureScaler and the real VolumeHandler. Only
the model's draws are replaced, so that one known value can be placed in them. No limit is written
here as a number: it is computed from float32 itself.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_inference_memory_hygiene import MEMORY_CFG, _make_mock_inference
from views_hydranet.utils.feature_scaler import FeatureScaler
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator
from views_hydranet.utils.volume_handler import VolumeHandler

REG = MEMORY_CFG["regression_targets"]
ALL_TARGETS = REG + MEMORY_CFG["classification_targets"]
ORIGIN = 3

# The largest log1p-space value that float32 can still invert to a finite count.
FLOAT32_LOG1P_LIMIT = float(np.log1p(np.float64(np.finfo(np.float32).max)))
STILL_INVERTIBLE = np.float32(FLOAT32_LOG1P_LIMIT - 1.0)
OVERFLOWS_AT_INVERSION = np.float32(FLOAT32_LOG1P_LIMIT + 1.0)


def _config(**overrides):
    return {**MEMORY_CFG, "transformations": {"log1p": list(REG)}, **overrides}


def _history_and_scaler(config):
    """A 2x2 grid with 5 months, scaled by the real FeatureScaler (log1p)."""
    rows = [
        {
            "month_id": t,
            "priogrid_gid": r * 2 + c + 1,
            "row": float(r),
            "col": float(c),
            "lr_ged_sb": 3.0,
            "lr_ged_ns": 1.0,
            "lr_ged_os": 0.0,
        }
        for t in range(100, 105)
        for r in range(2)
        for c in range(2)
    ]
    scaler = FeatureScaler(config)
    handler = VolumeHandler.from_df(scaler.fit_transform(pd.DataFrame(rows)), config)
    return handler, scaler


def _inference_with_one_planted_draw(config, handler, value):
    """
    The real inference object, with `value` placed in ONE draw of ONE cell of the first
    regression target. Every other draw is what the model produced.
    """
    inference = _make_mock_inference(config)
    post_reg, post_cls = inference.generate_posterior_samples(handler, origin=ORIGIN)
    post_reg = post_reg.copy()
    post_reg[0, 0, 0, 0, 0] = value  # [T, H, W, C, S]
    inference.generate_posterior_samples = MagicMock(return_value=(post_reg, post_cls))
    return inference, post_reg


def _run(config, value, *, streaming=False):
    handler, scaler = _history_and_scaler(config)
    inference, _ = _inference_with_one_planted_draw(config, handler, value)
    orchestrator = InferenceOrchestrator(config, inference.model, torch.device("cpu"))
    sunk = []
    with patch(
        "views_hydranet.utils.inference_orchestrator.HydraNetInference", return_value=inference
    ):
        if streaming:
            orchestrator.generate_prediction_frames_streaming(
                handler,
                scaler,
                origins=[ORIGIN],
                all_targets=ALL_TARGETS,
                origin_sink=lambda i, d: sunk.append(d),
            )
            return sunk
        return orchestrator.generate_prediction_frames(handler, scaler, [ORIGIN], ALL_TARGETS)


def test_the_planted_values_are_what_the_tests_say_they_are():
    """Both values are finite in the model's space; only one survives the inversion."""
    assert np.isfinite(STILL_INVERTIBLE) and np.isfinite(OVERFLOWS_AT_INVERSION)
    with np.errstate(over="ignore"):
        assert np.isfinite(np.expm1(STILL_INVERTIBLE))
        assert np.isinf(np.expm1(OVERFLOWS_AT_INVERSION))


@pytest.mark.parametrize("streaming", [False, True], ids=["batch", "streaming"])
def test_value_that_becomes_infinite_at_inversion_stops_the_forecast(streaming):
    """Finite before the inversion, infinite after it: the run stops and nothing is delivered."""
    with pytest.raises(RuntimeError, match="after the inversion"):
        _run(_config(), OVERFLOWS_AT_INVERSION, streaming=streaming)


def test_nothing_reaches_the_sink_when_the_forecast_is_refused():
    handler, scaler = _history_and_scaler(_config())
    inference, _ = _inference_with_one_planted_draw(_config(), handler, OVERFLOWS_AT_INVERSION)
    orchestrator = InferenceOrchestrator(_config(), inference.model, torch.device("cpu"))
    sunk = []
    with (
        patch(
            "views_hydranet.utils.inference_orchestrator.HydraNetInference",
            return_value=inference,
        ),
        pytest.raises(RuntimeError),
    ):
        orchestrator.generate_prediction_frames_streaming(
            handler,
            scaler,
            origins=[ORIGIN],
            all_targets=ALL_TARGETS,
            origin_sink=lambda i, d: sunk.append(d),
        )
    assert sunk == []


@pytest.mark.parametrize("streaming", [False, True], ids=["batch", "streaming"])
def test_largest_invertible_value_is_delivered(streaming):
    """A huge but finite count is not this check's business: the forecast is delivered."""
    frames = _run(_config(), STILL_INVERTIBLE, streaming=streaming)
    assert len(frames) == 1
    delivered = np.asarray(frames[0][REG[0]].values)
    assert np.isfinite(delivered).all()
    assert delivered.max() == pytest.approx(float(np.expm1(STILL_INVERTIBLE)), rel=1e-5)


def test_one_infinite_draw_is_not_hidden_by_a_median_over_draws():
    """
    With a median over three draws, one infinite draw leaves a finite point value. The check must
    therefore look at the draws, before they are collapsed.
    """
    config = _config(evaluation_mode="point", aggregate_method="median", n_posterior_samples=3)
    handler, _ = _history_and_scaler(config)
    _, post_reg = _inference_with_one_planted_draw(config, handler, OVERFLOWS_AT_INVERSION)
    with np.errstate(over="ignore"):
        draws_as_counts = np.expm1(post_reg[0, 0, 0, 0, :])
    assert np.isinf(draws_as_counts).sum() == 1
    assert np.isfinite(np.median(draws_as_counts)), "the median must be able to hide the draw"

    with pytest.raises(RuntimeError, match="after the inversion"):
        _run(config, OVERFLOWS_AT_INVERSION)
