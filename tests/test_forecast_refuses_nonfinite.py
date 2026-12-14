"""
A forecast that holds a value that is not finite is refused, not delivered (#707).

The model works in a transformed space (log1p or asinh). A value there can be finite and still
become infinite when it is inverted to counts: `expm1` of anything above about 88.7 overflows
float32. The check that ran before the inversion therefore saw nothing wrong, and the forecast was
written with infinite values in it.

These tests drive the real orchestrator, the real FeatureScaler and the real VolumeHandler. Only
the model's draws are replaced, so that one known value can be placed in them. No limit is written
here as a number: each is found by stepping through float32 with the package's own transform.

The bad value is planted at different time steps, cells, targets, draws and origins, with both
signs, and in point mode on both paths, because an independent audit (2026-12-14, two rounds)
showed that a check looking at only part of the forecast passed earlier versions of this file.
One test plants it at every single position in turn.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from tests._training_support_for import never_refusing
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
REFUSED_AT_COLLAPSE = "after the collapse"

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
EVERY_DRAW_OF_ONE_CELL = (0, 0, 1, 1, slice(None))


def _boundary(transform):
    """(largest value float32 can still invert to a finite count, smallest value it cannot)."""
    forward, inverse = TRANSFORMS[transform]
    with np.errstate(over="ignore"):
        ok = np.float32(forward(np.float64(np.finfo(np.float32).max)))
        for _ in range(
            64
        ):  # a few float32 steps at most; never loop on a transform that is bounded
            if np.isfinite(inverse(ok)):
                break
            ok = np.nextafter(ok, np.float32(0))
        over = ok
        for _ in range(64):
            if not np.isfinite(inverse(over)):
                break
            over = np.nextafter(over, np.float32(np.inf))
    assert np.isfinite(inverse(ok)) and not np.isfinite(inverse(over)), (
        f"{transform}: no float32 overflow boundary found near {ok!r}; "
        "the inverse transform does not overflow where these tests expect it to"
    )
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
    orchestrator = InferenceOrchestrator(
        config,
        inference.model,
        torch.device("cpu"),
        largest_training_values=never_refusing(config),
    )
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
def test_the_largest_values_float32_can_invert_are_delivered(streaming):
    """Huge but finite counts are not this check's business: nothing is refused or changed."""
    frames = _forecast(_config(), {0: (EVERY_DRAW_OF_ONE_CELL, LOG1P_OK)}, streaming=streaming)
    assert len(frames) == 1
    delivered = np.asarray(frames[0][REG[EVERY_DRAW_OF_ONE_CELL[3]]].values)
    assert np.isfinite(delivered).all()
    assert (delivered == np.expm1(LOG1P_OK)).sum() == DRAWS


def _refusal_at_each_position(config, positions, value):
    """
    Plant `value` at each position in turn (one forecast per position, straight through the
    pipeline) and return [(position, the refusal's message, or None if it was delivered)].
    """
    handler, scaler = _history_and_scaler(config)
    inference = _make_mock_inference(config)
    post_reg, post_cls = inference.generate_posterior_samples(handler, origin=ORIGINS[0])
    orchestrator = InferenceOrchestrator(
        config,
        inference.model,
        torch.device("cpu"),
        largest_training_values=never_refusing(config),
    )
    stub = MagicMock()
    outcome = []
    for position in positions(post_reg.shape):
        bad = post_reg.copy()
        bad[position] = value
        stub.generate_posterior_samples.return_value = (bad, post_cls.copy())
        try:
            orchestrator._run_inference_pipeline(
                handler, scaler, stub, ORIGINS[0], 0, 1, ALL_TARGETS
            )
        except RuntimeError as err:
            outcome.append((position, str(err)))
        else:
            outcome.append((position, None))
    return outcome


@pytest.mark.parametrize("mode", ["stochastic", "arithmetic_mean", "median"])
def test_a_bad_value_at_any_single_position_is_refused(mode):
    """
    Every position of the model's draws in turn, in every mode. A check that looks at only some
    time steps, cells, targets or draws lets at least one of these through.
    """
    overrides = (
        {} if mode == "stochastic" else {"evaluation_mode": "point", "aggregate_method": mode}
    )
    outcome = _refusal_at_each_position(_config(**overrides), np.ndindex, LOG1P_OVER)
    assert len(outcome) == len(STEPS) * 2 * 2 * len(REG) * DRAWS
    assert [p for p, message in outcome if message is None or REFUSED not in message] == []


def _every_draw_of_each_cell(shape):
    """Each (time step, row, column, target) in turn, with all its draws."""
    return [(*cell, slice(None)) for cell in np.ndindex(shape[:-1])]


@pytest.mark.parametrize(
    ("transform", "method", "draws", "sign"),
    [
        ("log1p", "arithmetic_mean", 3, +1),
        ("log1p", "median", 2, +1),  # a median over an even number of draws averages two of them
        ("log1p", "median", 4, +1),
        ("asinh", "arithmetic_mean", 3, -1),  # minus infinity
    ],
    ids=["mean of 3", "median of 2", "median of 4", "asinh mean, minus infinity"],
)
def test_a_collapse_that_overflows_in_any_cell_is_refused(transform, method, draws, sign):
    """
    Every draw of one cell is the largest finite count, so the check after the inversion has
    nothing to refuse; the collapse over them is infinite. Each cell of each time step and target
    in turn. Refused by the check after the collapse, whatever the collapse and the sign.
    """
    ok, _ = _boundary(transform)
    _, inverse = TRANSFORMS[transform]
    as_counts = np.full(draws, inverse(sign * ok), dtype=np.float32)
    collapse = np.mean if method == "arithmetic_mean" else np.median
    with np.errstate(over="ignore"):
        assert np.isfinite(as_counts).all() and np.isinf(collapse(as_counts))

    config = _config(
        transform, evaluation_mode="point", aggregate_method=method, n_posterior_samples=draws
    )
    outcome = _refusal_at_each_position(config, _every_draw_of_each_cell, sign * ok)
    assert len(outcome) == len(STEPS) * 2 * 2 * len(REG)
    assert [
        p for p, message in outcome if message is None or REFUSED_AT_COLLAPSE not in message
    ] == []


@BOTH_PATHS
def test_a_collapse_that_overflows_in_a_later_origin_is_refused(streaming):
    config = _config(evaluation_mode="point", aggregate_method="arithmetic_mean")
    with pytest.raises(RuntimeError, match=f"Origin 2/2.*{REFUSED_AT_COLLAPSE}"):
        _forecast(
            config, {1: (EVERY_DRAW_OF_ONE_CELL, LOG1P_OK)}, origins=ORIGINS, streaming=streaming
        )


POINT_METHODS = pytest.mark.parametrize("method", ["arithmetic_mean", "median"])


@BOTH_PATHS
@POINT_METHODS
def test_one_infinite_draw_is_refused_in_point_mode(method, streaming):
    """
    With a median over three draws, one infinite draw leaves a finite point value. The check must
    therefore look at the draws, before they are collapsed, whatever the collapse is.
    """
    with np.errstate(over="ignore"):
        as_counts = np.expm1(np.array([0.0, 0.0, LOG1P_OVER], dtype=np.float32))
    assert np.isinf(as_counts).sum() == 1 and np.isfinite(np.median(as_counts))

    config = _config(evaluation_mode="point", aggregate_method=method)
    with pytest.raises(RuntimeError, match=REFUSED):
        _forecast(config, {0: (POSITIONS["last draw"], LOG1P_OVER)}, streaming=streaming)


@BOTH_PATHS
def test_a_mean_that_overflows_over_finite_draws_is_refused(streaming):
    """Every draw is finite as a count, and their float32 mean is not: the collapse made it."""
    as_counts = np.full(DRAWS, np.expm1(LOG1P_OK), dtype=np.float32)
    with np.errstate(over="ignore"):
        assert np.isfinite(as_counts).all() and np.isinf(np.mean(as_counts))

    config = _config(evaluation_mode="point", aggregate_method="arithmetic_mean")
    with pytest.raises(RuntimeError, match=REFUSED_AT_COLLAPSE):
        _forecast(config, {0: (EVERY_DRAW_OF_ONE_CELL, LOG1P_OK)}, streaming=streaming)


@BOTH_PATHS
def test_a_median_over_the_same_finite_draws_is_delivered(streaming):
    """The same draws under a median give a finite point value: nothing to refuse."""
    config = _config(evaluation_mode="point", aggregate_method="median")
    frames = _forecast(config, {0: (EVERY_DRAW_OF_ONE_CELL, LOG1P_OK)}, streaming=streaming)
    delivered = np.asarray(frames[0][REG[EVERY_DRAW_OF_ONE_CELL[3]]].values)
    assert np.isfinite(delivered).all()
    assert delivered.max() == np.expm1(LOG1P_OK)
