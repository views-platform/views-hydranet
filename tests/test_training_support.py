"""
The training-support rule by itself (ADR-082, story #714).

A forecast is refused when any value of a regression target is larger than a factor times the
largest value of that target in the months the model was trained on. Two functions do it:

* ``largest_training_values``: the largest value of each target over the training months, in
  the target's own units, read from the scaled history of the run;
* ``refuse_forecast_beyond``: logs and raises when a forecast value is above the limit.

These tests use the real ``FeatureScaler`` and the real ``VolumeHandler``. No limit is written
as a number that the code could also contain: each is computed from the data of the test.
"""

import logging

import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_inference_memory_hygiene import MEMORY_CFG
from views_hydranet.utils.feature_scaler import FeatureScaler
from views_hydranet.utils.training_support import (
    largest_training_values,
    refuse_forecast_beyond,
)
from views_hydranet.utils.volume_handler import PRED_PREFIX, VolumeHandler

REG = list(MEMORY_CFG["regression_targets"])
CLS = list(MEMORY_CFG["classification_targets"])
MONTHS = list(range(100, 110))
TRAINED = (103, 106)  # the months the model records as trained on
DRAWS = 3
STEPS = 2
BEYOND = "beyond what the training data supports"
TRANSFORMS_UNDER_TEST = ["log1p", "asinh", "identity"]


def _config(transform="log1p"):
    return {**MEMORY_CFG, "transformations": {transform: list(REG)}}


def _frame():
    """
    A 2x2 grid over ten months. Each target has its own largest value inside the trained
    months, a larger one BEFORE them and a still larger one AFTER them.
    """
    rows = []
    for month in MONTHS:
        for r in range(2):
            for c in range(2):
                rows.append(
                    {
                        "month_id": month,
                        "priogrid_gid": r * 2 + c + 1,
                        "row": float(r),
                        "col": float(c),
                        "lr_ged_sb": 1.0 + 0.5 * (r + c),
                        "lr_ged_ns": 0.25,
                        "lr_ged_os": 0.0,
                    }
                )
    df = pd.DataFrame(rows)

    def plant(month, unit, target, value):
        df.loc[(df.month_id == month) & (df.priogrid_gid == unit), target] = value

    plant(105, 2, "lr_ged_sb", 40.0)  # inside the trained months
    plant(104, 3, "lr_ged_ns", 7.0)
    plant(106, 4, "lr_ged_os", 3.0)
    plant(101, 1, "lr_ged_sb", 900.0)  # before the first trained month
    plant(100, 4, "lr_ged_ns", 800.0)
    plant(102, 2, "lr_ged_os", 700.0)
    plant(108, 3, "lr_ged_sb", 5000.0)  # after the last trained month
    plant(109, 1, "lr_ged_ns", 6000.0)
    plant(107, 2, "lr_ged_os", 7000.0)
    return df


def _history(transform="log1p", frame=None):
    config = _config(transform)
    scaler = FeatureScaler(config)
    df = _frame() if frame is None else frame
    return VolumeHandler.from_df(scaler.fit_transform(df), config), scaler


def _largest_in_frame(frame, target, months=TRAINED):
    held = frame[frame.month_id.between(*months)]
    return float(held[target].max())


def _channel(handler, name):
    """Every value of one named channel, as an array."""
    index = [slice(None)] * np.asarray(handler.data).ndim
    index[handler.get_axis_idx("C")] = list(handler.channel_map).index(name)
    return np.asarray(handler.data)[tuple(index)]


# ── FeatureScaler.to_own_units ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("transform", TRANSFORMS_UNDER_TEST)
def test_to_own_units_agrees_with_the_volume_inversion(transform):
    """One column's values come back exactly as `inverse_transform_volume` brings them back."""
    history, scaler = _history(transform)
    inverted = scaler.inverse_transform_volume(history)
    for target in REG:
        scaled = _channel(history, target)
        np.testing.assert_array_equal(
            scaler.to_own_units(target, scaled), _channel(inverted, target)
        )
        assert scaler.to_own_units(target, scaled).dtype == scaled.dtype


def test_to_own_units_agrees_with_the_volume_inversion_for_a_column_listed_twice():
    """
    A column listed under two transforms: the volume inversion reads the last one. The largest
    training value must be brought back the same way as the forecast it is compared with.
    """
    config = {**MEMORY_CFG, "transformations": {"log1p": list(REG), "asinh": [REG[0]]}}
    scaler = FeatureScaler(config)
    history = VolumeHandler.from_df(scaler.fit_transform(_frame()), config)
    scaled = _channel(history, REG[0])
    assert not np.array_equal(np.expm1(scaled), np.sinh(scaled)), "the two inverses must differ"
    np.testing.assert_array_equal(
        scaler.to_own_units(REG[0], scaled),
        _channel(scaler.inverse_transform_volume(history), REG[0]),
    )


def test_each_target_is_brought_back_by_its_own_transform():
    """Three targets under three transforms: each comes back by the one that lists it."""
    config = {
        **MEMORY_CFG,
        "transformations": {"log1p": [REG[0]], "asinh": [REG[1]], "identity": [REG[2]]},
    }
    scaler = FeatureScaler(config)
    frame = _frame()
    history = VolumeHandler.from_df(scaler.fit_transform(frame.copy()), config)
    inverted = scaler.inverse_transform_volume(history)
    for target in REG:
        np.testing.assert_array_equal(
            scaler.to_own_units(target, _channel(history, target)), _channel(inverted, target)
        )
    largest = largest_training_values(history, scaler, targets=REG, train_months=TRAINED)
    for target in REG:
        assert largest[target] == pytest.approx(_largest_in_frame(frame, target), rel=1e-6)


def test_to_own_units_refuses_a_column_with_no_transform():
    _, scaler = _history()
    with pytest.raises(ValueError, match="no transform"):
        scaler.to_own_units("lr_not_configured", np.zeros(2, dtype=np.float32))


def test_to_own_units_refuses_before_the_scaler_is_fitted():
    with pytest.raises(RuntimeError, match="FITTED"):
        FeatureScaler(_config()).to_own_units(REG[0], np.zeros(2, dtype=np.float32))


# ── largest_training_values ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("transform", TRANSFORMS_UNDER_TEST)
def test_the_largest_value_of_each_target_over_the_trained_months(transform):
    """Own units, one value per target, and only the trained months count."""
    frame = _frame()
    history, scaler = _history(transform, frame)
    largest = largest_training_values(history, scaler, targets=REG, train_months=TRAINED)
    assert list(largest) == REG
    for target in REG:
        assert isinstance(largest[target], float)
        assert largest[target] == pytest.approx(_largest_in_frame(frame, target), rel=1e-6)
        # the fixture must be able to show a leak: larger values exist outside the trained months
        assert _largest_in_frame(frame, target, (MONTHS[0], TRAINED[0] - 1)) > largest[target]
        assert _largest_in_frame(frame, target, (TRAINED[1] + 1, MONTHS[-1])) > largest[target]


@pytest.mark.parametrize("month", TRAINED, ids=["first trained month", "last trained month"])
def test_the_first_and_the_last_trained_month_count(month):
    """The largest value of the trained months sits in their first, or in their last, month."""
    frame = _frame()
    frame.loc[(frame.month_id == month) & (frame.priogrid_gid == 3), "lr_ged_sb"] = 600.0
    assert _largest_in_frame(frame, "lr_ged_sb") == 600.0
    history, scaler = _history("identity", frame)
    largest = largest_training_values(history, scaler, targets=REG, train_months=TRAINED)
    assert largest["lr_ged_sb"] == 600.0


@pytest.mark.parametrize("transform", TRANSFORMS_UNDER_TEST)
def test_it_equals_what_the_volume_inversion_gives_for_the_same_months(transform):
    """Exactly equal, so that a forecast equal to the training maximum has a ratio of 1."""
    history, scaler = _history(transform)
    first = MONTHS.index(TRAINED[0])
    last = MONTHS.index(TRAINED[1])
    trained_only = scaler.inverse_transform_volume(history.slice_time(first, last + 1))
    largest = largest_training_values(history, scaler, targets=REG, train_months=TRAINED)
    for target in REG:
        assert largest[target] == float(_channel(trained_only, target).max())


def test_a_torch_history_gives_the_same_values():
    history, scaler = _history()
    as_torch = VolumeHandler(
        data=torch.from_numpy(np.asarray(history.data).copy()),
        axes=history.axes,
        channel_map=history.channel_map,
        time_col=history.time_col,
        id_col=history.id_col,
        spatial_cols=history.spatial_cols,
        identity_cols=history.identity_cols,
        feature_cols=history.feature_cols,
    )
    assert largest_training_values(
        as_torch, scaler, targets=REG, train_months=TRAINED
    ) == largest_training_values(history, scaler, targets=REG, train_months=TRAINED)


@pytest.mark.parametrize(
    "train_months",
    [
        (MONTHS[0] - 1, TRAINED[1]),
        (TRAINED[0], MONTHS[-1] + 1),
        (MONTHS[-1] + 5, MONTHS[-1] + 9),
        (TRAINED[1], TRAINED[0]),
    ],
    ids=[
        "starts before the data",
        "ends after the data",
        "wholly outside the data",
        "last month before the first",
    ],
)
def test_a_history_that_does_not_hold_every_trained_month_is_refused(train_months):
    history, scaler = _history()
    with pytest.raises(ValueError, match="does not hold every month"):
        largest_training_values(history, scaler, targets=REG, train_months=train_months)


def test_a_target_that_is_not_a_channel_of_the_history_is_refused():
    history, scaler = _history()
    with pytest.raises(ValueError, match="not a channel"):
        largest_training_values(history, scaler, targets=[*REG, "lr_absent"], train_months=TRAINED)


@pytest.mark.parametrize("transform", ["asinh", "identity"])
def test_a_negative_value_in_the_trained_months_is_refused(transform):
    frame = _frame()
    frame.loc[(frame.month_id == 104) & (frame.priogrid_gid == 1), "lr_ged_ns"] = -2.0
    history, scaler = _history(transform, frame)
    with pytest.raises(ValueError, match="lr_ged_ns.*negative"):
        largest_training_values(history, scaler, targets=REG, train_months=TRAINED)


def test_a_negative_value_outside_the_trained_months_is_not_this_rule_s_business():
    frame = _frame()
    frame.loc[(frame.month_id == 108) & (frame.priogrid_gid == 1), "lr_ged_ns"] = -2.0
    history, scaler = _history("identity", frame)
    largest_training_values(history, scaler, targets=REG, train_months=TRAINED)


def test_a_target_with_no_positive_value_in_the_trained_months_is_refused():
    frame = _frame()
    frame.loc[frame.month_id.between(*TRAINED), "lr_ged_os"] = 0.0
    history, scaler = _history("log1p", frame)
    with pytest.raises(ValueError, match="lr_ged_os.*no positive value"):
        largest_training_values(history, scaler, targets=REG, train_months=TRAINED)


def test_a_value_that_is_not_a_number_in_the_trained_months_is_refused():
    """A NaN in the scaled history must not slip through a comparison that is false for NaN."""
    history, scaler = _history("log1p")
    data = np.asarray(history.data)
    index = [slice(None)] * data.ndim
    index[history.get_axis_idx("T")] = MONTHS.index(TRAINED[0])
    index[history.get_axis_idx("C")] = list(history.channel_map).index("lr_ged_sb")
    data[tuple(index)] = np.nan
    with pytest.raises(ValueError, match="lr_ged_sb"):
        largest_training_values(history, scaler, targets=REG, train_months=TRAINED)


def test_an_infinite_value_in_the_trained_months_is_refused():
    """An infinite largest value would make every limit infinite, and the rule could not fire."""
    history, scaler = _history("identity")
    data = np.asarray(history.data)
    index = [0] * data.ndim
    index[history.get_axis_idx("T")] = MONTHS.index(TRAINED[1])
    index[history.get_axis_idx("C")] = list(history.channel_map).index("lr_ged_ns")
    data[tuple(index)] = np.inf
    with pytest.raises(ValueError, match="lr_ged_ns.*no positive value that is a finite number"):
        largest_training_values(history, scaler, targets=REG, train_months=TRAINED)


# ── refuse_forecast_beyond ───────────────────────────────────────────────────────────────────


def _forecast(point=False):
    """
    A forecast volume in the targets' own units, all zeros in the prediction channels, built by
    the real handler: identity watermark channels first, then one channel per target.
    """
    history, scaler = _history("identity")
    window = history.extrapolate_time(STEPS)
    draws = np.zeros((STEPS, 2, 2, len(REG) + len(CLS), DRAWS), dtype=np.float32)
    forecast = scaler.inverse_transform_volume(window.wrap_predictions(draws, REG + CLS))
    return forecast.collapse_to_point("arithmetic_mean") if point else forecast


def _positions(forecast, target):
    """Every position of one target's channel, as full indices into the volume's data."""
    c_axis = forecast.get_axis_idx("C")
    channel = list(forecast.channel_map).index(PRED_PREFIX + target)
    shape = list(np.asarray(forecast.data).shape)
    shape[c_axis] = 1
    for position in np.ndindex(*shape):
        yield (*position[:c_axis], channel, *position[c_axis + 1 :])


LARGEST = {"lr_ged_sb": 4.0, "lr_ged_ns": 0.5, "lr_ged_os": 16.0}
RATIO = 1000.0


def _limit(target):
    limit = RATIO * LARGEST[target]
    assert float(np.float32(limit)) == limit, "the fixture needs a limit float32 can hold exactly"
    return np.float32(limit)


def _check(forecast, **overrides):
    arguments = dict(
        largest_in_training=LARGEST, ratio=RATIO, targets=REG, context="Origin 1/1, test"
    )
    refuse_forecast_beyond(forecast, **{**arguments, **overrides})


@pytest.mark.parametrize("point", [False, True], ids=["draws", "point"])
def test_a_value_at_the_limit_is_delivered_and_the_next_one_up_is_refused(point):
    """The boundary, at every position of every regression target in turn."""
    forecast = _forecast(point)
    data = np.asarray(forecast.data)
    assert data.ndim == (4 if point else 5)
    for target in REG:
        at_limit = _limit(target)
        above = np.nextafter(at_limit, np.float32(np.inf))
        count = 0
        for position in _positions(forecast, target):
            data[position] = at_limit
            _check(forecast)
            data[position] = above
            with pytest.raises(RuntimeError, match=f"{BEYOND}.*{target}"):
                _check(forecast)
            data[position] = 0.0
            count += 1
        assert count == STEPS * 2 * 2 * (1 if point else DRAWS)


@pytest.mark.parametrize("point", [False, True], ids=["draws", "point"])
def test_a_forecast_with_every_value_at_the_limit_is_delivered(point):
    """Each value is compared by itself. Many values at the limit do not add up to a refusal."""
    forecast = _forecast(point)
    for target in REG:
        for position in _positions(forecast, target):
            np.asarray(forecast.data)[position] = _limit(target)
    _check(forecast)


def test_the_error_names_the_value_the_training_maximum_and_how_many_times():
    """ADR-082 section 2, point 2: the error names the target, the value and the reference."""
    forecast = _forecast()
    largest = {**LARGEST, "lr_ged_ns": 3.5}
    np.asarray(forecast.data)[next(_positions(forecast, "lr_ged_ns"))] = 8750.0
    with pytest.raises(RuntimeError) as refused:
        _check(forecast, largest_in_training=largest)
    message = str(refused.value)
    assert "lr_ged_ns: largest forecast value 8750 is 2500 times" in message
    assert "the largest training value 3.5" in message
    assert f"The limit is {RATIO:g} times" in message


def test_the_error_gives_each_refused_target_its_own_numbers():
    forecast = _forecast()
    np.asarray(forecast.data)[next(_positions(forecast, "lr_ged_sb"))] = 8000.0
    np.asarray(forecast.data)[next(_positions(forecast, "lr_ged_os"))] = 48000.0
    with pytest.raises(RuntimeError) as refused:
        _check(forecast)
    message = str(refused.value)
    assert "lr_ged_sb: largest forecast value 8000 is 2000 times the largest training value 4" in (
        message
    )
    assert (
        "lr_ged_os: largest forecast value 48000 is 3000 times the largest training value 16"
        in (message)
    )


def test_the_limit_is_not_rounded_to_the_forecast_s_number_type():
    """
    A limit that lies between two float32 values: the lower one is delivered and the upper one
    is refused. Comparing a float32 array with the limit would round the limit and get one wrong.
    """
    upper = np.float32(39104984.0)
    lower = np.nextafter(upper, np.float32(0))
    target = REG[0]
    largest = {**LARGEST, target: (float(lower) + float(upper)) / 2 / RATIO}
    assert float(lower) < RATIO * largest[target] < float(upper)

    forecast = _forecast()
    position = next(_positions(forecast, target))
    np.asarray(forecast.data)[position] = lower
    _check(forecast, largest_in_training=largest)
    np.asarray(forecast.data)[position] = upper
    with pytest.raises(RuntimeError, match=BEYOND):
        _check(forecast, largest_in_training=largest)


def test_every_target_beyond_its_limit_is_named_and_the_others_are_not():
    forecast = _forecast()
    for target in ("lr_ged_sb", "lr_ged_os"):
        position = next(_positions(forecast, target))
        np.asarray(forecast.data)[position] = np.nextafter(_limit(target), np.float32(np.inf))
    with pytest.raises(RuntimeError) as refused:
        _check(forecast)
    message = str(refused.value)
    assert BEYOND in message and "Origin 1/1, test" in message
    assert "lr_ged_sb" in message and "lr_ged_os" in message and "lr_ged_ns" not in message
    assert f"{RATIO:g}" in message


def test_each_target_is_held_to_its_own_limit():
    """A value that is fine for the target with the largest limit is refused for the smallest."""
    forecast = _forecast()
    value = np.nextafter(_limit("lr_ged_ns"), np.float32(np.inf))
    assert value < _limit("lr_ged_os")
    np.asarray(forecast.data)[next(_positions(forecast, "lr_ged_os"))] = value
    _check(forecast)
    np.asarray(forecast.data)[next(_positions(forecast, "lr_ged_ns"))] = value
    with pytest.raises(RuntimeError, match=f"{BEYOND}.*lr_ged_ns"):
        _check(forecast)


def test_only_the_targets_own_channels_are_compared():
    """
    The volume also carries month and cell-id channels and the gate channels. With a small
    training maximum their values lie above the limit; they are not forecasts of a target.
    """
    forecast = _forecast()
    tiny = {target: 1e-6 for target in REG}
    data = np.asarray(forecast.data)
    month_channel = _channel(forecast, forecast.time_col)
    assert month_channel.max() > RATIO * 1e-6
    for name in CLS:
        index = [slice(None)] * data.ndim
        index[forecast.get_axis_idx("C")] = list(forecast.channel_map).index(PRED_PREFIX + name)
        data[tuple(index)] = 1.0
    _check(forecast, largest_in_training=tiny)


def test_a_value_that_is_not_a_number_is_refused():
    forecast = _forecast()
    np.asarray(forecast.data)[next(_positions(forecast, REG[1]))] = np.nan
    with pytest.raises(RuntimeError, match=BEYOND):
        _check(forecast)


def test_a_target_without_a_largest_training_value_is_refused_not_skipped():
    forecast = _forecast()
    partial = {target: LARGEST[target] for target in REG[:-1]}
    with pytest.raises(ValueError, match=f"no largest training value.*{REG[-1]}"):
        _check(forecast, largest_in_training=partial)
    with pytest.raises(ValueError, match="no largest training value"):
        _check(forecast, largest_in_training={})


def test_every_call_reports_how_far_the_forecast_is_from_the_training_maximum(caplog):
    forecast = _forecast()
    np.asarray(forecast.data)[next(_positions(forecast, "lr_ged_sb"))] = 2.0
    with caplog.at_level(logging.INFO, logger="views_hydranet.utils.training_support"):
        _check(forecast)
    lines = [r.getMessage() for r in caplog.records if "largest training value" in r.getMessage()]
    assert len(lines) == 1
    assert "Origin 1/1, test" in lines[0]
    assert f"lr_ged_sb {2.0 / LARGEST['lr_ged_sb']:.3g}" in lines[0]


@pytest.mark.parametrize("transform", TRANSFORMS_UNDER_TEST)
def test_a_forecast_equal_to_the_training_maximum_has_a_ratio_of_exactly_one(transform):
    """
    Through the real inversion: the scaled training maximum, forecast as it is, comes back as
    exactly the largest training value. With a factor of 1 it is delivered, not refused.
    """
    history, scaler = _history(transform)
    largest = largest_training_values(history, scaler, targets=REG, train_months=TRAINED)
    first, last = MONTHS.index(TRAINED[0]), MONTHS.index(TRAINED[1])
    trained = history.slice_time(first, last + 1)
    draws = np.zeros((STEPS, 2, 2, len(REG) + len(CLS), DRAWS), dtype=np.float32)
    for k, target in enumerate(REG):
        draws[0, 0, 0, k, 0] = _channel(trained, target).max()
    forecast = scaler.inverse_transform_volume(
        history.extrapolate_time(STEPS).wrap_predictions(draws, REG + CLS)
    )
    for target in REG:
        assert float(_channel(forecast, PRED_PREFIX + target).max()) == largest[target]
    refuse_forecast_beyond(
        forecast, largest_in_training=largest, ratio=1.0, targets=REG, context="ratio one"
    )
