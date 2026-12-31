"""
A forecast far outside what the training data supports is refused (ADR-082, story #715).

The rule itself is tested in `tests/test_training_support.py`. These tests are about where it is
connected:

* the orchestrator cannot be built for a body that estimates its target without a largest
  training value for every regression target, so the rule cannot be skipped by leaving
  something out;
* every origin is checked after the inversion to the targets' own units, and in point mode
  again after the collapse over draws, on the batch and the streaming path;
* the manager computes the largest training values from the data of the run, over the months
  the model records as trained on.

The first two parts use the real orchestrator, scaler and volume handler, with the model's draws
replaced so that one known value can be placed in them. The last part trains and evaluates
through the real manager.
"""

import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_inference_memory_hygiene import MEMORY_CFG, _make_mock_inference
from tests.test_training_months_match_partition import (
    FEATURES,
    TABLES,
    evaluate,
    evaluate_in_memory,
    forecast,
    make_config,
    make_frame,
    rewrite_record,
    train,
)
from views_hydranet.utils.config_initializer import TRANSFORMS
from views_hydranet.utils.feature_scaler import FeatureScaler
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator
from views_hydranet.utils.volume_handler import VolumeHandler

REG = list(MEMORY_CFG["regression_targets"])
ALL_TARGETS = REG + list(MEMORY_CFG["classification_targets"])
STEPS = [1, 2, 3]
DRAWS = 3
ORIGINS = [0, 1]
THREE_ORIGINS = [0, 1, 2]
FIELD = "max_forecast_to_training_ratio"
RATIO = 1000.0
LARGEST = {"lr_ged_sb": 4.0, "lr_ged_ns": 0.5, "lr_ged_os": 16.0}
BEYOND = "beyond what the training data supports"
AT_INVERSION = f"after the inversion.*{BEYOND}"
AT_COLLAPSE = f"after the collapse.*{BEYOND}"
RANKING_BODY = "listwise_softplus_point"

# Position of one value in the model's draws: (time step, row, column, regression target, draw).
POSITIONS = {
    "first of everything": (0, 0, 0, 0, 0),
    "last time step": (len(STEPS) - 1, 0, 0, 0, 0),
    "another cell": (0, 1, 1, 0, 0),
    "last target": (0, 0, 0, len(REG) - 1, 0),
    "last draw": (0, 0, 0, 0, DRAWS - 1),
    "none of the first": (1, 1, 0, 1, 1),
}


def _limit(position, largest=LARGEST, ratio=RATIO):
    """The largest value this position's target may take, which float32 must hold exactly."""
    limit = ratio * largest[REG[position[3]]]
    assert float(np.float32(limit)) == limit
    return np.float32(limit)


def _above(value):
    return np.nextafter(np.float32(value), np.float32(np.inf))


def _config(**overrides):
    """The values pass the inversion unchanged (identity), so a planted value is exact."""
    return {
        **MEMORY_CFG,
        "steps": STEPS,
        "n_posterior_samples": DRAWS,
        "transformations": {"identity": list(REG)},
        FIELD: RATIO,
        **overrides,
    }


def _history_and_scaler(config):
    rows = [
        {
            "month_id": t,
            "priogrid_gid": r * 2 + c + 1,
            "row": float(r),
            "col": float(c),
            "lr_ged_sb": 3.0,
            "lr_ged_ns": 0.25,
            "lr_ged_os": 1.0,
        }
        for t in range(100, 107)
        for r in range(2)
        for c in range(2)
    ]
    scaler = FeatureScaler(config)
    return VolumeHandler.from_df(scaler.fit_transform(pd.DataFrame(rows)), config), scaler


def _orchestrator(config, model=None, largest=LARGEST):
    model = _make_mock_inference(config).model if model is None else model
    return InferenceOrchestrator(
        config, model, torch.device("cpu"), largest_training_values=largest
    )


def _forecast(
    config, planted, *, origins=ORIGINS[:1], streaming=False, sunk=None, largest=LARGEST
):
    """
    Run the forecast for `origins`. `planted` maps an origin's index to (position, value): that
    one value replaces what the model drew there. One dict of frames per origin comes back.
    """
    handler, scaler = _history_and_scaler(config)
    inference = _make_mock_inference(config)
    draws = []
    for i, origin in enumerate(origins):
        post_reg, post_cls = inference.generate_posterior_samples(handler, origin=origin)
        assert post_reg.shape == (len(STEPS), 2, 2, len(REG), config["n_posterior_samples"])
        post_reg = post_reg.copy()
        if i in planted:
            position, value = planted[i]
            post_reg[position] = value
        draws.append((post_reg, post_cls))
    inference.generate_posterior_samples = MagicMock(side_effect=draws)
    orchestrator = _orchestrator(config, inference.model, largest)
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


# ── the orchestrator cannot be built without what the rule needs ─────────────────────────────


def test_the_largest_training_values_must_be_stated_when_the_orchestrator_is_built():
    config = _config()
    model = _make_mock_inference(config).model
    with pytest.raises(TypeError, match="largest_training_values"):
        InferenceOrchestrator(config, model, torch.device("cpu"))


def test_a_body_that_estimates_its_target_cannot_be_built_without_them():
    with pytest.raises(ValueError, match="largest training value"):
        _orchestrator(_config(), largest=None)


@pytest.mark.parametrize(
    "largest",
    [{}, {t: LARGEST[t] for t in REG[:-1]}, {**LARGEST, "lr_other": 1.0}],
    ids=["empty", "one target missing", "a target too many"],
)
def test_there_must_be_one_for_every_regression_target_and_no_other(largest):
    with pytest.raises(ValueError, match="largest training value"):
        _orchestrator(_config(), largest=largest)


def test_a_body_that_estimates_its_target_cannot_be_built_without_the_factor():
    config = {k: v for k, v in _config().items() if k != FIELD}
    with pytest.raises(ValueError, match=FIELD):
        _orchestrator(config)


def test_a_ranking_body_is_built_without_them_and_refused_with_them():
    config = {k: v for k, v in _config(body=RANKING_BODY).items() if k != FIELD}
    _orchestrator(config, largest=None)
    with pytest.raises(ValueError, match="ranking"):
        _orchestrator(config, largest=LARGEST)


# ── every origin, after the inversion ────────────────────────────────────────────────────────


@BOTH_PATHS
@pytest.mark.parametrize("position", POSITIONS.values(), ids=POSITIONS.keys())
def test_a_value_at_the_limit_is_delivered_unchanged(position, streaming):
    at_limit = _limit(position)
    frames = _forecast(_config(), {0: (position, at_limit)}, streaming=streaming)
    assert len(frames) == 1
    delivered = np.asarray(frames[0][REG[position[3]]].values)
    assert delivered.max() == at_limit


@BOTH_PATHS
@pytest.mark.parametrize("position", POSITIONS.values(), ids=POSITIONS.keys())
def test_the_next_value_above_the_limit_stops_the_forecast(position, streaming):
    with pytest.raises(RuntimeError, match=AT_INVERSION):
        _forecast(_config(), {0: (position, _above(_limit(position)))}, streaming=streaming)


@BOTH_PATHS
@pytest.mark.parametrize("mode", ["stochastic", "arithmetic_mean", "median"])
@pytest.mark.parametrize("transform", ["log1p", "asinh"])
def test_the_forecast_is_compared_in_the_targets_own_units(transform, mode, streaming):
    """
    The model draws in the scaled space, where 20 is a small number. Brought back to the
    target's own units it is hundreds of millions. The limit is set to exactly that value: the
    draw is delivered, and the next number up is refused. Compared before the inversion, both
    would be far below the limit.
    """
    scaled = np.float32(20.0)
    _, to_own_units = TRANSFORMS[transform]
    own = to_own_units(scaled)
    assert own.dtype == np.float32 and own > 1e6 * scaled
    assert to_own_units(_above(scaled)) > own
    position = POSITIONS["last draw"]
    largest = {**LARGEST, REG[position[3]]: float(own)}
    point = {} if mode == "stochastic" else {"evaluation_mode": "point", "aggregate_method": mode}
    config = _config(transformations={transform: list(REG)}, **{FIELD: 1.0}, **point)

    frames = _forecast(config, {0: (position, scaled)}, streaming=streaming, largest=largest)
    assert len(frames) == 1
    if mode == "stochastic":
        assert np.asarray(frames[0][REG[position[3]]].values).max() == own
    with pytest.raises(RuntimeError, match=AT_INVERSION):
        _forecast(config, {0: (position, _above(scaled))}, streaming=streaming, largest=largest)


@pytest.mark.parametrize("mode", ["stochastic", "arithmetic_mean", "median"])
def test_a_value_above_the_limit_at_any_single_position_is_refused(mode):
    """Every position of the model's draws in turn, in every mode."""
    overrides = (
        {} if mode == "stochastic" else {"evaluation_mode": "point", "aggregate_method": mode}
    )
    config = _config(**overrides)
    handler, scaler = _history_and_scaler(config)
    inference = _make_mock_inference(config)
    post_reg, post_cls = inference.generate_posterior_samples(handler, origin=ORIGINS[0])
    orchestrator = _orchestrator(config, inference.model)
    stub = MagicMock()
    delivered = []
    for position in np.ndindex(post_reg.shape):
        planted = post_reg.copy()
        planted[position] = _above(_limit(position))
        stub.generate_posterior_samples.return_value = (planted, post_cls.copy())
        try:
            orchestrator._run_inference_pipeline(
                handler, scaler, stub, ORIGINS[0], 0, 1, ALL_TARGETS
            )
        except RuntimeError as refused:
            assert BEYOND in str(refused) and "after the inversion" in str(refused), position
        else:
            delivered.append(position)
    assert len(list(np.ndindex(post_reg.shape))) == len(STEPS) * 2 * 2 * len(REG) * DRAWS
    assert delivered == []


@BOTH_PATHS
def test_a_value_above_the_limit_in_a_later_origin_stops_the_run(streaming):
    position = POSITIONS["none of the first"]
    with pytest.raises(RuntimeError, match=f"Origin 2/2.*{BEYOND}"):
        _forecast(
            _config(),
            {1: (position, _above(_limit(position)))},
            origins=ORIGINS,
            streaming=streaming,
        )


@BOTH_PATHS
@pytest.mark.parametrize("mode", ["stochastic", "arithmetic_mean", "median"])
@pytest.mark.parametrize("refused", [1, 2, 3], ids=["first", "middle", "last"])
def test_every_origin_is_checked_in_every_mode(refused, mode, streaming):
    """Three origins, one draw above the limit in one of them: that origin stops the run."""
    point = {} if mode == "stochastic" else {"evaluation_mode": "point", "aggregate_method": mode}
    position = POSITIONS["last draw"]
    with pytest.raises(RuntimeError, match=f"Origin {refused}/3.*{AT_INVERSION}"):
        _forecast(
            _config(**point),
            {refused - 1: (position, _above(_limit(position)))},
            origins=THREE_ORIGINS,
            streaming=streaming,
        )


@BOTH_PATHS
def test_a_forecast_with_a_single_draw_is_checked(streaming):
    config = _config(n_posterior_samples=1)
    position = POSITIONS["another cell"]
    frames = _forecast(config, {0: (position, _limit(position))}, streaming=streaming)
    assert np.asarray(frames[0][REG[position[3]]].values).max() == _limit(position)
    with pytest.raises(RuntimeError, match=AT_INVERSION):
        _forecast(config, {0: (position, _above(_limit(position)))}, streaming=streaming)


def test_streaming_hands_over_no_frame_of_a_refused_origin():
    position = POSITIONS["first of everything"]
    sunk = []
    with pytest.raises(RuntimeError, match=BEYOND):
        _forecast(
            _config(),
            {1: (position, _above(_limit(position)))},
            origins=ORIGINS,
            streaming=True,
            sunk=sunk,
        )
    assert [i for i, _ in sunk] == [0]


def test_the_factor_is_read_from_the_configuration():
    """Twice the factor, twice the room: the same value is refused under one and not the other."""
    position = POSITIONS["first of everything"]
    value = _above(_limit(position))
    with pytest.raises(RuntimeError, match=BEYOND):
        _forecast(_config(), {0: (position, value)})
    frames = _forecast(_config(**{FIELD: 2 * RATIO}), {0: (position, value)})
    assert np.asarray(frames[0][REG[position[3]]].values).max() == value


def test_a_factor_that_is_not_a_whole_number_is_used_as_it_is():
    """A factor of 1.5: the limit is 1.5 times the largest training value, not 1 times it."""
    position = POSITIONS["first of everything"]
    config = _config(**{FIELD: 1.5})
    limit = _limit(position, ratio=1.5)
    assert limit > LARGEST[REG[position[3]]]
    frames = _forecast(config, {0: (position, limit)})
    assert np.asarray(frames[0][REG[position[3]]].values).max() == limit
    with pytest.raises(RuntimeError, match=BEYOND):
        _forecast(config, {0: (position, _above(limit))})


def test_each_run_reports_how_far_the_forecast_is_from_the_training_maximum(caplog):
    position = POSITIONS["first of everything"]
    with caplog.at_level(logging.INFO, logger="views_hydranet.utils.training_support"):
        _forecast(_config(), {0: (position, np.float32(2.0))})
    lines = [r.getMessage() for r in caplog.records if "largest training value" in r.getMessage()]
    assert len(lines) == 1 and "Origin 1/1" in lines[0]
    assert f"{REG[0]} {2.0 / LARGEST[REG[0]]:.3g}" in lines[0]


# ── point mode: the draws, and the collapsed value ───────────────────────────────────────────


@BOTH_PATHS
@pytest.mark.parametrize("method", ["arithmetic_mean", "median"])
def test_one_draw_above_the_limit_is_refused_in_point_mode(method, streaming):
    """A median over three draws would hide one of them, so the draws are compared first."""
    position = POSITIONS["last draw"]
    config = _config(evaluation_mode="point", aggregate_method=method)
    with pytest.raises(RuntimeError, match=AT_INVERSION):
        _forecast(config, {0: (position, _above(_limit(position)))}, streaming=streaming)


def _draw_value_whose_mean_rounds_above_it():
    """
    A float32 value v for which the float32 mean of DRAWS copies of v is larger than v.
    Mathematically the mean of equal draws is the draw; in float32 the sum is rounded.
    """
    candidates = np.random.default_rng(0).uniform(1.0, 2.0, 100_000).astype(np.float32)
    means = np.mean(np.repeat(candidates[:, None], DRAWS, axis=1), axis=-1)
    above = candidates[means > candidates]
    assert above.size, "no such float32 value found; the test cannot construct its case"
    return above[0]


@BOTH_PATHS
@pytest.mark.parametrize("target", range(len(REG)), ids=REG)
def test_a_collapsed_value_above_the_limit_is_refused_although_every_draw_is_at_it(
    target, streaming
):
    """
    The only way the value after the collapse can be above a limit that every draw respects is
    rounding. One such case is constructed, so that the check after the collapse is exercised.
    """
    value = _draw_value_whose_mean_rounds_above_it()
    cell = (0, 1, 0, target, slice(None))  # every draw of one cell of one target
    largest = {**LARGEST, REG[target]: float(value)}
    stochastic = _config(**{FIELD: 1.0})
    frames = _forecast(stochastic, {0: (cell, value)}, streaming=streaming, largest=largest)
    assert np.asarray(frames[0][REG[target]].values).max() == value

    point = _config(**{FIELD: 1.0}, evaluation_mode="point", aggregate_method="arithmetic_mean")
    with pytest.raises(RuntimeError, match=AT_COLLAPSE):
        _forecast(point, {0: (cell, value)}, streaming=streaming, largest=largest)


@BOTH_PATHS
def test_the_collapsed_value_is_checked_in_every_origin(streaming):
    value = _draw_value_whose_mean_rounds_above_it()
    cell = (0, 1, 0, 0, slice(None))
    largest = {**LARGEST, REG[0]: float(value)}
    point = _config(**{FIELD: 1.0}, evaluation_mode="point", aggregate_method="arithmetic_mean")
    with pytest.raises(RuntimeError, match=f"Origin 2/2.*{AT_COLLAPSE}"):
        _forecast(point, {1: (cell, value)}, origins=ORIGINS, streaming=streaming, largest=largest)


# ── a ranking body is outside the rule ───────────────────────────────────────────────────────


def test_a_ranking_body_is_not_held_to_the_rule_and_the_log_says_so(caplog):
    config = {k: v for k, v in _config(body=RANKING_BODY).items() if k != FIELD}
    position = POSITIONS["first of everything"]
    score = _above(_limit(position)) * np.float32(1000)
    with caplog.at_level(logging.INFO, logger="views_hydranet.utils.inference_orchestrator"):
        frames = _forecast(config, {0: (position, score)}, largest=None)
    assert np.asarray(frames[0][REG[0]].values).max() == score
    assert any(
        "ADR-082" in r.getMessage() and "not applied" in r.getMessage() for r in caplog.records
    )


# ── through the real manager ─────────────────────────────────────────────────────────────────

EVALUATED = "test_longer_than_forecast"
FORECAST = next(name for name, table in TABLES.items() if table.run_type == "forecasting")
FAR_BELOW = 1e-12  # the trained months are made this much smaller in the data of the run


def _with_small_training_months(table, later_months_times=1.0):
    """
    The table's data, with every value of the trained months made tiny. The model's forecast is
    then far above 1000 times the largest training value OF THIS DATA.
    """
    frame = make_frame(table).copy()
    months = frame.index.get_level_values("month_id")
    trained = (months >= table.train[0]) & (months <= table.train[1])
    assert frame.loc[trained, FEATURES].to_numpy().max() > 0
    frame.loc[trained, FEATURES] = frame.loc[trained, FEATURES] * FAR_BELOW
    frame.loc[~trained, FEATURES] = frame.loc[~trained, FEATURES] * later_months_times
    return frame


def _replace_the_data_of_the_run(run, table, frame):
    frame.to_parquet(run.manager._model_path.data_raw / f"{table.run_type}_viewser_df.parquet")


@pytest.fixture
def trained_run(tmp_path):
    def train_table(name):
        return train(TABLES[name], tmp_path / name)

    return train_table


def test_the_fixture_tables_are_what_these_tests_need():
    assert TABLES[EVALUATED].run_type != "forecasting"
    assert TABLES[EVALUATED].frame[1] > TABLES[EVALUATED].train[1]


@pytest.mark.parametrize("path", [evaluate, evaluate_in_memory], ids=["streaming", "in memory"])
def test_an_evaluation_is_refused_when_the_forecast_is_far_above_the_training_data(
    path, trained_run
):
    table = TABLES[EVALUATED]
    run = trained_run(EVALUATED)
    assert path(run), "the unchanged data must give a forecast that is delivered"
    _replace_the_data_of_the_run(run, table, _with_small_training_months(table))
    with pytest.raises(RuntimeError, match=BEYOND):
        path(run)


def test_values_after_the_trained_months_do_not_raise_the_limit(trained_run):
    """
    The data of an evaluation run holds the test months too. If they counted, the larger values
    there would raise the limit and this forecast would be delivered.
    """
    table = TABLES[EVALUATED]
    run = trained_run(EVALUATED)
    _replace_the_data_of_the_run(
        run, table, _with_small_training_months(table, later_months_times=1000.0)
    )
    with pytest.raises(RuntimeError, match=BEYOND):
        evaluate(run)


def test_a_forecast_run_is_refused_when_the_forecast_is_far_above_the_training_data(trained_run):
    table = TABLES[FORECAST]
    run = trained_run(FORECAST)
    assert forecast(run), "the unchanged data must give a forecast that is delivered"
    _replace_the_data_of_the_run(run, table, _with_small_training_months(table))
    with pytest.raises(RuntimeError, match=BEYOND):
        forecast(run)


def test_a_target_with_no_positive_value_in_the_trained_months_stops_the_run(trained_run):
    table = TABLES[EVALUATED]
    run = trained_run(EVALUATED)
    frame = make_frame(table).copy()
    months = frame.index.get_level_values("month_id")
    frame.loc[(months >= table.train[0]) & (months <= table.train[1]), FEATURES[1]] = 0.0
    _replace_the_data_of_the_run(run, table, frame)
    with pytest.raises(ValueError, match=f"{FEATURES[1]}.*no positive value"):
        evaluate(run)


def _trained_months_of(table, frame):
    months = frame.index.get_level_values("month_id")
    return (months >= table.train[0]) & (months <= table.train[1])


@pytest.mark.parametrize("target", FEATURES)
def test_each_target_is_compared_with_its_own_training_maximum(target, trained_run):
    """
    The trained months of ONE target are made tiny. That target is refused and no other is
    named: each largest training value reaches the check under its own target's name.
    """
    table = TABLES[EVALUATED]
    run = trained_run(EVALUATED)
    frame = make_frame(table).copy()
    trained = _trained_months_of(table, frame)
    frame.loc[trained, target] = frame.loc[trained, target] * FAR_BELOW
    _replace_the_data_of_the_run(run, table, frame)
    with pytest.raises(RuntimeError, match=BEYOND) as refused:
        evaluate(run)
    named = [t for t in FEATURES if f"{t}: largest forecast value" in str(refused.value)]
    assert named == [target]


def test_the_trained_months_are_the_ones_the_model_records_not_the_ones_the_config_names(
    trained_run,
):
    """
    The model's record is authoritative (#695). The last three months of the config's training
    range hold ordinary values and every earlier one tiny values. With a record that covers the
    whole range the forecast is delivered; with a record that ends three months earlier, the
    same forecast on the same data is refused.
    """
    table = TABLES[EVALUATED]
    run = trained_run(EVALUATED)
    first, last = table.train
    recorded = (first, last - 3)
    assert recorded[0] < recorded[1]
    frame = make_frame(table).copy()
    months = frame.index.get_level_values("month_id")
    frame.loc[months <= recorded[1], FEATURES] = frame.loc[months <= recorded[1], FEATURES] * (
        FAR_BELOW
    )
    _replace_the_data_of_the_run(run, table, frame)
    assert tuple(run.model.train_months) == (first, last)
    assert evaluate_in_memory(run), "with the full record this forecast must be delivered"
    run.model.train_months = recorded
    with pytest.raises(RuntimeError, match=BEYOND):
        evaluate_in_memory(run)


@pytest.mark.parametrize("path", [evaluate, evaluate_in_memory], ids=["streaming", "in memory"])
def test_a_ranking_body_goes_through_the_manager_without_the_rule(path, tmp_path):
    """
    Trained and evaluated through the real manager, on data whose trained months are tiny and
    hold no positive value of one target. A body that estimates its target is stopped on such
    data (tests above). A ranking body's scores are delivered: the rule is not applied to it,
    and no largest training value is read for it (ADR-082 section 2, point 5).
    """
    table = TABLES[EVALUATED]
    config = {k: v for k, v in make_config(table).items() if k != FIELD}
    config.update(body=RANKING_BODY, loss_reg_y_max=262143.0, transformations={"log1p": FEATURES})
    run = train(table, tmp_path, config=config)
    frame = _with_small_training_months(table)
    frame.loc[_trained_months_of(table, frame), FEATURES[1]] = 0.0
    _replace_the_data_of_the_run(run, table, frame)
    assert path(run)


def _handed_to_the_orchestrator(path, run):
    """The largest training values the manager hands over while `path(run)` runs."""
    handed = []
    build = InferenceOrchestrator.__init__

    def recording(orchestrator, *args, **kwargs):
        handed.append(kwargs["largest_training_values"])
        build(orchestrator, *args, **kwargs)

    with patch.object(InferenceOrchestrator, "__init__", recording):
        assert path(run)
    (values,) = handed
    return values


@pytest.mark.parametrize("transform", ["identity", "log1p", "asinh"])
@pytest.mark.parametrize("case", ["streaming", "in memory", "forecast"])
def test_the_manager_hands_over_the_largest_values_of_the_recorded_months_in_own_units(
    case, transform, tmp_path
):
    """
    The model's record starts two months after the config's training range and, for an
    evaluation, ends three months before it. Larger values lie in the months outside the record
    on both sides, and the largest values inside it lie in its first and its last month. What
    the manager hands over must be the largest value of each target inside the record, as the
    data states it, on every path a run can take.
    """
    table = TABLES[FORECAST if case == "forecast" else EVALUATED]
    first, last = table.train
    # A forecast needs a model trained up to the newest month, so only the start is moved there.
    recorded = (first + 2, last if case == "forecast" else last - 3)
    frame = make_frame(table).copy()
    frame.loc[(first + 1, 2), FEATURES[0]] = 900.0  # before the record
    if recorded[1] < last:
        frame.loc[(last - 1, 2), FEATURES[1]] = 800.0  # after the record, in the config's range
    frame.loc[(recorded[0], 2), FEATURES[0]] = 70.0  # the record's first month
    frame.loc[(recorded[1], 2), FEATURES[2]] = 60.0  # the record's last month
    config = {**make_config(table), "transformations": {transform: FEATURES}}
    # What is handed over is under test, not the rule: a network of two lessons may forecast
    # anything.
    config["max_forecast_to_training_ratio"] = 1e30
    run = train(table, tmp_path, frame=frame, config=config)

    if case == "in memory":
        run.model.train_months = recorded
    else:
        rewrite_record(tmp_path, list(recorded))
    path = {"streaming": evaluate, "in memory": evaluate_in_memory, "forecast": forecast}[case]
    handed = _handed_to_the_orchestrator(path, run)

    months = frame.index.get_level_values("month_id")
    in_record = (months >= recorded[0]) & (months <= recorded[1])
    expected = {target: float(frame.loc[in_record, target].max()) for target in FEATURES}
    assert expected[FEATURES[0]] == 70.0 and expected[FEATURES[2]] == 60.0
    assert expected[FEATURES[1]] < 70.0
    assert list(handed) == FEATURES
    for target in FEATURES:
        assert handed[target] == pytest.approx(expected[target], rel=1e-6), target
