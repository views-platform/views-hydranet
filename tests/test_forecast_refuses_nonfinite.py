"""
A forecast that holds a value that is not finite is refused, not delivered (#707).

The model works in a transformed space (log1p or asinh). A value there can be finite and still
become infinite when it is inverted to counts: `expm1` of anything above about 88.7 overflows
float32. The check that ran before the inversion therefore saw nothing wrong, and the forecast was
written with infinite values in it.

These tests drive the real orchestrator, the real FeatureScaler and the real VolumeHandler. Only
the model's draws are replaced, so that one known value can be placed in them. No limit is written
here as a number: each is found by stepping through float32 with the package's own transform.

The bad value is planted at different time steps, cells, targets, draws and origins, and with both
signs, because an independent audit (2026-12-14) showed that a check looking at only the first of
any of these passed an earlier version of this file.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_inference_memory_hygiene import MEMORY_CFG, _make_mock_inference
from views_hydranet.utils.config_initializer import TRANSFORMS
from views_hydranet.utils.feature_scaler import FeatureScaler
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator
from views_hydranet.utils.volume_handler import VolumeHandler

REG = MEMORY_CFG["regression_targets"]
ALL_TARGETS = REG + MEMORY_CFG["classification_targets"]
STEPS = [1, 2, 3]
DRAWS = 3
ORIGINS = [0, 1]  # with 5 months of history, the only two origins that leave room for 3 steps
REFUSED = "after the inversion"

# Position of one value in the model's draws: (time step, row, column, regression target, draw).
FIRST = (0, 0, 0, 0, 0)
POSITIONS = {
    "first of everything": FIRST,
    "last time step": (len(STEPS) - 1, 0, 0, 0, 0),
    "another cell": (0, 1, 1, 0, 0),
    "last target": (0, 0, 0, len(REG) - 1, 0),
    "last draw": (0, 0, 0, 0, DRAWS - 1),
    "none of the first": (1, 1, 0, 1, 1),
}


def _boundary(transform):
    """(largest value float32 can still invert to a finite count, smallest value it cannot)."""
    forward, inverse = TRANSFORMS[transform]
    with np.errstate(over="ignore"):
        ok = np.float32(forward(np.float64(np.finfo(np.float32).max)))
        while not np.isfinite(inverse(ok)):
            ok = np.nextafter(ok, np.float32(0))
        over = ok
        while np.isfinite(inverse(over)):
            over = np.nextafter(over, np.float32(np.inf))
    return ok, over


LOG1P_OK, LOG1P_OVER = _boundary("log1p")
ASINH_OK, ASINH_OVER = _boundary("asinh")


def _config(transform="log1p", **overrides):
    return {
        **MEMORY_CFG,
        "steps": STEPS,
        "n_posterior_samples": DRAWS,
        "transformations": {transform: list(REG)},
        **overrides,
    }


def _history_and_scaler(config):
    """A 2x2 grid with 5 months, scaled by the real FeatureScaler."""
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


def _forecast(config, planted, *, origins=ORIGINS[:1], streaming=False, sunk=None):
    """
    Run the forecast for `origins`. `planted` maps an origin's index to (position, value): that
    one value replaces what the model drew there. Every other value is what the model produced.
    Returns one dict of frames per origin; with `sunk`, the streaming sink's calls land there.
    """
    handler, scaler = _history_and_scaler(config)
    inference = _make_mock_inference(config)
    draws = []
    for i, origin in enumerate(origins):
        post_reg, post_cls = inference.generate_posterior_samples(handler, origin=origin)
        assert post_reg.shape == (len(STEPS), 2, 2, len(REG), DRAWS)
        post_reg = post_reg.copy()
        if i in planted:
            position, value = planted[i]
            post_reg[position] = value
        draws.append((post_reg, post_cls))
    inference.generate_posterior_samples = MagicMock(side_effect=draws)
    orchestrator = InferenceOrchestrator(config, inference.model, torch.device("cpu"))
    sunk = [] if sunk is None else sunk
    with patch(
        "views_hydranet.utils.inference_orchestrator.HydraNetInference", return_value=inference
    ):
        if streaming:
            orchestrator.generate_prediction_frames_streaming(
                handler,
                scaler,
                origins=list(origins),
                all_targets=ALL_TARGETS,
                origin_sink=lambda i, d: sunk.append((i, d)),
            )
            return [d for _, d in sunk]
        return orchestrator.generate_prediction_frames(handler, scaler, list(origins), ALL_TARGETS)


BOTH_PATHS = pytest.mark.parametrize("streaming", [False, True], ids=["batch", "streaming"])


def test_fixture_the_boundary_values_are_finite_before_the_inversion():
    """Not a test of the package: it shows the planted values are what the other tests assume."""
    for transform, ok, over in (("log1p", LOG1P_OK, LOG1P_OVER), ("asinh", ASINH_OK, ASINH_OVER)):
        _, inverse = TRANSFORMS[transform]
        assert np.isfinite(ok) and np.isfinite(over)
        assert np.nextafter(ok, np.float32(np.inf)) == over
        with np.errstate(over="ignore"):
            assert np.isfinite(inverse(ok)) and np.isposinf(inverse(over))
    with np.errstate(over="ignore"):
        assert np.isneginf(np.sinh(-ASINH_OVER))


@BOTH_PATHS
@pytest.mark.parametrize("position", POSITIONS.values(), ids=POSITIONS.keys())
def test_one_value_that_becomes_infinite_at_inversion_stops_the_forecast(position, streaming):
    """Finite before the inversion, infinite after it, wherever it sits: the run stops."""
    with pytest.raises(RuntimeError, match=REFUSED):
        _forecast(_config(), {0: (position, LOG1P_OVER)}, streaming=streaming)


@pytest.mark.parametrize(
    ("transform", "value"),
    [("log1p", LOG1P_OVER), ("asinh", ASINH_OVER), ("asinh", -ASINH_OVER)],
    ids=["log1p plus infinity", "asinh plus infinity", "asinh minus infinity"],
)
def test_both_transforms_and_both_signs_are_refused(transform, value):
    with pytest.raises(RuntimeError, match=REFUSED):
        _forecast(_config(transform), {0: (POSITIONS["none of the first"], value)})


@BOTH_PATHS
def test_a_bad_value_in_a_later_origin_stops_the_run(streaming):
    """The first origin is clean, the second is not: the second must be refused."""
    with pytest.raises(RuntimeError, match=f"Origin 2/2.*{REFUSED}"):
        _forecast(_config(), {1: (FIRST, LOG1P_OVER)}, origins=ORIGINS, streaming=streaming)


def test_streaming_hands_over_no_frame_of_a_refused_origin():
    """
    The streaming path hands each origin to the sink as soon as it is made. A refused origin is
    never handed over. An origin made before it already was: stopping does not take that back.
    """
    sunk = []
    with pytest.raises(RuntimeError, match=REFUSED):
        _forecast(_config(), {0: (FIRST, LOG1P_OVER)}, origins=ORIGINS, streaming=True, sunk=sunk)
    assert sunk == []

    with pytest.raises(RuntimeError, match=REFUSED):
        _forecast(_config(), {1: (FIRST, LOG1P_OVER)}, origins=ORIGINS, streaming=True, sunk=sunk)
    assert [i for i, _ in sunk] == [0]


@BOTH_PATHS
def test_the_largest_value_float32_can_invert_is_delivered(streaming):
    """A huge but finite count is not this check's business: nothing is refused or changed."""
    frames = _forecast(_config(), {0: (FIRST, LOG1P_OK)}, streaming=streaming)
    assert len(frames) == 1
    delivered = np.asarray(frames[0][REG[0]].values)
    assert np.isfinite(delivered).all()
    assert delivered.max() == np.expm1(LOG1P_OK)


def test_one_infinite_draw_is_not_hidden_by_a_median_over_draws():
    """
    With a median over three draws, one infinite draw leaves a finite point value. The check must
    therefore look at the draws, before they are collapsed.
    """
    with np.errstate(over="ignore"):
        as_counts = np.expm1(np.array([0.0, 0.0, LOG1P_OVER], dtype=np.float32))
    assert np.isinf(as_counts).sum() == 1 and np.isfinite(np.median(as_counts))

    config = _config(evaluation_mode="point", aggregate_method="median")
    with pytest.raises(RuntimeError, match=REFUSED):
        _forecast(config, {0: (POSITIONS["last draw"], LOG1P_OVER)})
