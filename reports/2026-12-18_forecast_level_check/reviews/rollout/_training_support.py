# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""
What the training data supports, and the refusal of a forecast far outside it (ADR-082).

A model that has diverged can forecast values that are finite and absurd. The rule here stops
such a forecast. It does not bound or replace anything:

    a forecast is refused when any value of a regression target is larger than a factor times
    the largest value of that target in the months the model was trained on.

Two functions, used in this order:

1. ``largest_training_values`` is called once per run by the manager, which knows the months the
   model records as its training months. It returns ``{target: largest value}`` in each
   target's own units.
2. ``refuse_forecast_beyond`` is called by the orchestrator for every origin, after the
   inversion to the targets' own units, and again after the collapse over draws.

The factor is the configuration field ``max_forecast_to_training_ratio``. It is passed in by the
caller and is not stored here.

The rule is for targets that cannot be negative, and for a body whose output estimates its
target. A ranking body's scores are outside it (ADR-082 section 2, point 5).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch

from views_hydranet.utils.volume_handler import PRED_PREFIX

if TYPE_CHECKING:
    from views_hydranet.utils.feature_scaler import FeatureScaler
    from views_hydranet.utils.volume_handler import VolumeHandler

logger = logging.getLogger(__name__)


def _one_channel(volume: "VolumeHandler", channel: str, time_steps: slice = slice(None)):
    """One named channel of a volume as a VIEW (no copy), optionally for a run of time steps.

    Axes and the channel are looked up by name: with draws present the channel axis is not the
    last one.
    """
    index: list = [slice(None)] * volume.data.ndim
    index[volume.get_axis_idx("T")] = time_steps
    index[volume.get_axis_idx("C")] = volume.channel_map.index(channel)
    return volume.data[tuple(index)]


def largest_training_values(
    history: "VolumeHandler",
    scaler: "FeatureScaler",
    *,
    targets: Sequence[str],
    train_months: tuple[int, int],
) -> dict[str, float]:
    """The largest value of each target over the months the model was trained on.

    Args:
        history: the scaled history volume of this run. It may hold months before and after the
            training months; only the training months are read.
        scaler: the fitted scaler of this run, which brings a value back to the target's units.
        targets: the regression targets.
        train_months: ``(first, last)`` as the model records them.

    Returns:
        ``{target: largest value}`` in each target's own units, in the order of ``targets``.

    Raises:
        ValueError: the history does not hold every training month; a target is not a channel of
            the history; a target has a negative value, or no positive value, in the training
            months. Each of these means the reference of ADR-082 cannot be formed.
    """
    first, last = int(train_months[0]), int(train_months[1])
    months = history.month_ids()
    held = np.flatnonzero((months >= first) & (months <= last))
    wanted = np.arange(first, last + 1)
    if (
        held.size == 0
        or held.size != wanted.size
        or not np.array_equal(months[held[0] : held[-1] + 1], wanted)
    ):
        err_msg = (
            f"The history of this run does not hold every month the model was trained on "
            f"({first}-{last}): it holds {int(months[0])}-{int(months[-1])}. The largest training "
            f"value of ADR-082 cannot be formed from part of the training months."
        )

        logger.error(err_msg)

        raise ValueError(err_msg)
    # One contiguous run of time steps, so the reductions below read a view of the history.
    trained = slice(int(held[0]), int(held[-1]) + 1)

    largest: dict[str, float] = {}
    for target in targets:
        if target not in history.channel_map:
            err_msg = (
                f"Regression target {target!r} is not a channel of the history "
                f"({list(history.channel_map)}), so its largest training value cannot be read."
            )

            logger.error(err_msg)

            raise ValueError(err_msg)

        values = _one_channel(history, target, trained)
        extremes = [values.min(), values.max()]
        if torch.is_tensor(history.data):
            extremes = [extreme.cpu().numpy() for extreme in extremes]
        # Brought back in the history's own number type, as the forecast is, so that a forecast
        # equal to the training maximum is exactly 1 times it.
        smallest, biggest = (float(x) for x in scaler.to_own_units(target, np.array(extremes)))

        # Written so that a NaN fails both: `nan >= 0` and `nan > 0` are False.
        if not (smallest >= 0):
            err_msg = (
                f"Target {target!r} has a negative or non-numeric value ({smallest}) in the "
                f"training months {first}-{last}. ADR-082 compares a forecast with a multiple of "
                f"the largest training value, which means nothing for a quantity that can be "
                f"negative. The ADR must be amended before such a target is used."
            )

            logger.error(err_msg)

            raise ValueError(err_msg)
        if not (biggest > 0 and np.isfinite(biggest)):
            err_msg = (
                f"Target {target!r} has no positive value that is a finite number in the training "
                f"months {first}-{last} (largest: {biggest}), so no forecast of it could be "
                f"compared with anything."
            )

            logger.error(err_msg)

            raise ValueError(err_msg)

        largest[target] = biggest
    return largest


def refuse_forecast_beyond(
    forecast: "VolumeHandler",
    *,
    largest_in_training: dict[str, float],
    ratio: float,
    targets: Sequence[str],
    context: str,
) -> None:
    """Stop the run if a forecast value is above ``ratio`` times the largest training value.

    Every value of each target's own prediction channel is looked at: every time step, every
    cell of the grid and every draw. The month, cell-id and gate channels are not forecasts of a
    target and are not looked at. Nothing in ``forecast`` is changed.

    Args:
        forecast: the prediction volume, in the targets' own units.
        largest_in_training: from ``largest_training_values``.
        ratio: the configuration's ``max_forecast_to_training_ratio``.
        targets: the regression targets; each must have a largest training value.
        context: which origin and which stage, for the log and the error.

    Raises:
        ValueError: a target has no largest training value.
        RuntimeError: a forecast value is above its limit, or is not a number.
    """
    missing = [target for target in targets if target not in largest_in_training]
    if missing:
        err_msg = (
            f"{context}: no largest training value was given for {missing}. A target without "
            f"one would go unchecked, so the forecast is refused instead."
        )

        logger.error(err_msg)

        raise ValueError(err_msg)

    # One number per target, as Python floats. Comparing the float32 volume with the limit
    # would round the limit to float32, and `factor * largest` can lie above float32's range.
    largest_forecast = {
        target: float(_one_channel(forecast, PRED_PREFIX + target).max()) for target in targets
    }
    multiples = {t: largest_forecast[t] / largest_in_training[t] for t in targets}
    logger.info(
        f"📏 {context}: largest forecast value as a multiple of the largest training value: "
        + ", ".join(f"{t} {multiples[t]:.3g}" for t in targets)
        + f" (refused above {ratio:g})."
    )

    # `not (x <= limit)`, so that a NaN is refused too.
    beyond = [t for t in targets if not (largest_forecast[t] <= ratio * largest_in_training[t])]
    if beyond:
        err_msg = (
            f"[FATAL] {context}: forecast beyond what the training data supports (ADR-082). "
            + "; ".join(
                f"{t}: largest forecast value {largest_forecast[t]:.6g} is {multiples[t]:.6g} "
                f"times the largest training value {largest_in_training[t]:.6g}"
                for t in beyond
            )
            + f". The limit is {ratio:g} times (max_forecast_to_training_ratio). A model that "
            f"forecasts such values has diverged. Nothing is bounded or replaced; the run stops."
        )

        logger.error(err_msg)

        raise RuntimeError(err_msg)
