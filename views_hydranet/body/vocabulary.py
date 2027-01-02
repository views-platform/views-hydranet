"""The one setting that names the regression body, and its values (ADR-081, issue #633).

A config names its body with ``body``. Each value is spelled ``<loss>_<activation>_<emit>`` in
full and matched whole, never split on the underscores (ADR-081 §2). Until 2026-11-20 three
settings did this together — ``loss_reg``, ``output_distribution`` and ``reg_activation`` — and
27 of 37 configs named a loss that did not train. A config that still writes any of the three is
refused, and the error names the value to write instead (owner decision, 2026-11-20).

``distribution`` and ``loss_name`` below are what a value fixes, read by the code that builds the
head and the loss. They are not settings: nothing can write them except this table.

Torch-free: the config schema imports this.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BodyName:
    """What one ``body`` value fixes.

    ``distribution`` is what the head emits: ``"standard"`` is one number per cell and no draws;
    otherwise the name of a distribution family. ``loss_name`` is the regression loss in
    ``LOSS_REG_REGISTRY`` that trains a point body; ``None`` for a distribution, which trains on
    its own likelihood.

    ``output_estimates_target`` says whether the body's output is an estimate of the target in the
    target's transformed space (log1p of a count). Only then does the forecast invert the
    transform to give counts. A ranking body outputs a score whose ORDER is what was trained; its
    size is not a count, and inverting it (``expm1``) overflows float32 above ~88.7 to ``+inf``
    (views-models#729, smoke run 1: 37-44% of cells). Its score is emitted as it is (ADR-081,
    amendment 2026-12-04). Declared per row, never derived, so a new row has to state it.

    ``forecast_in_target_units`` says whether the forecast loop hands over its values in the
    target's own units (deaths). A distribution body does: each value is a draw, kept as drawn
    and fed back, so it is never converted to log1p and back (views-hydranet#723, #730; a drawn
    25 was delivered as 24.999998). Such a forecast is not inverted afterwards. A point body's
    values are in the model's space, and are inverted if they estimate the target. Declared per
    row as well (ADR-081, amendment 2026-12-19).
    """

    value: str
    distribution: str
    loss_name: str | None
    output_estimates_target: bool
    forecast_in_target_units: bool
    #: What a point body's head applies to its raw output: ``"softplus"``, or ``"identity"`` for
    #: nothing. ``None`` for a distribution, which brings its own.
    activation: str | None = None

    @property
    def has_distribution(self) -> bool:
        return self.loss_name is None


#: The declared values (ADR-081 §2). Adding a row is a decision with an owner and a stated reason,
#: not a config edit.
BODY_NAMES: dict[str, BodyName] = {
    row.value: row
    for row in (
        # No activation on the estimate: a softplus is flat far below zero, and a head that got
        # there never came back once batch normalisation was gone (ADR-085, #865).
        BodyName(
            "mse_identity_point",
            "standard",
            "mse",
            output_estimates_target=True,
            forecast_in_target_units=False,
            activation="identity",
        ),
        BodyName(
            "listwise_softplus_point",
            "standard",
            "listwise_level",
            output_estimates_target=False,
            forecast_in_target_units=False,
            activation="softplus",
        ),
        # Added 2026-12-03 (owner, views-models#729): the ranking loss with each rating level
        # weighted by its level number r (about log2(1 + deaths)) instead of 2^r - 1 (about the
        # deaths), so the largest events do not dominate the loss. A valid-but-untried
        # combination added when an experiment needs it (ADR-081 §2, owner rule 2026-11-24).
        BodyName(
            "listwise_loggain_softplus_point",
            "standard",
            "listwise_level_loggain",
            output_estimates_target=False,
            forecast_in_target_units=False,
            activation="softplus",
        ),
        BodyName(
            "nll_softplus_nb",
            "nb",
            None,
            output_estimates_target=True,
            forecast_in_target_units=True,
        ),
        BodyName(
            "nll_softplus_truncated_nb",
            "truncated_nb",
            None,
            output_estimates_target=True,
            forecast_in_target_units=True,
        ),
        BodyName(
            "nll_softplus_mixture_nb",
            "mixture_nb",
            None,
            output_estimates_target=True,
            forecast_in_target_units=True,
        ),
        # Added 2026-12-21 (owner, views-hydranet#800 and #801): the size of an event as a
        # lognormal, read as whole deaths; the gate says whether there is one. ADR-083.
        BodyName(
            "nll_softplus_lognormal",
            "lognormal",
            None,
            output_estimates_target=True,
            forecast_in_target_units=True,
        ),
    )
}

#: Bodies this package had, and why each is gone. A config or a saved model that names one is
#: refused with the reason.
REMOVED_BODIES: dict[str, str] = {
    "mse_softplus_point": (
        "It put a softplus on an estimate of log1p of deaths, and without batch normalisation "
        "such a head dies (ADR-085). 'mse_identity_point' replaces it: train the model again. "
        "The last version of this package that can load a model saved with it is 0.3.1."
    ),
}

#: The regression losses that rank rather than fit a value: their body is the ranking body, they
#: need `loss_reg_y_max`, a log1p target and one channel per target. One place, so a new ranking
#: loss cannot be missed by one of the checks that read it.
RANKING_LOSSES: tuple[str, ...] = ("listwise_level", "listwise_level_loggain")

#: The three settings `body` replaced. A config that writes any of them is refused.
OLD_BODY_SETTINGS: tuple[str, ...] = ("loss_reg", "output_distribution", "reg_activation")


def body_value_for_old_spelling(loss_reg: object, output_distribution: object) -> str | None:
    """The ``body`` value that the old pair of settings trained, or None if no value matches.

    A distribution trained its likelihood whatever ``loss_reg`` said, so ``loss_reg`` decides only
    on ``"standard"``. Used for the refusal message and for a saved record written before #633.
    A ``"standard"`` head of that time applied softplus, so squared error gives a removed body.
    """
    if output_distribution in (None, "standard"):
        if loss_reg == "mse":
            return "mse_softplus_point"
        for row in BODY_NAMES.values():
            if row.distribution == "standard" and row.loss_name == loss_reg:
                return row.value
        return None
    for row in BODY_NAMES.values():
        if row.distribution == output_distribution:
            return row.value
    return None


def check_body(value: object) -> None:
    """Raise ``ValueError`` unless ``value`` is a declared body; the message lists all (#602)."""
    if isinstance(value, str) and value in BODY_NAMES:
        return
    declared = list(BODY_NAMES)
    if value is None or (isinstance(value, str) and value.startswith("__MISSING_")):
        err_msg = f"'body' is required. Declared bodies: {declared} (ADR-081)."
    else:
        err_msg = f"body={value!r} is not a declared body. Declared bodies: {declared} (ADR-081)."
        if isinstance(value, str) and value in REMOVED_BODIES:
            err_msg += f" {value!r} was removed. {REMOVED_BODIES[value]}"
    logger.error(err_msg)
    raise ValueError(err_msg)


def refuse_old_body_settings(config: dict) -> None:
    """Raise ``ValueError`` if ``config`` writes any of the three settings that ``body`` replaced.

    The message names the ``body`` value to write when the old settings determine one.
    """
    old = [key for key in OLD_BODY_SETTINGS if key in config]
    if not old:
        return
    err_msg = (
        f"{old} {'is' if len(old) == 1 else 'are'} no longer accepted: one setting, 'body', names "
        f"the regression body (ADR-081, views-hydranet issue #633). Declared bodies: "
        f"{list(BODY_NAMES)}."
    )
    loss_reg = config.get("loss_reg")
    replacement = body_value_for_old_spelling(
        loss_reg, config.get("output_distribution", "standard")
    )
    # A distribution beside a loss other than 'mse' trained the likelihood and threw the named loss
    # away (the ranking loss beside 'nb' was refused for that until #633). Suggesting the
    # distribution's body would repeat the swap, so no value is suggested (code review of #633).
    if replacement in REMOVED_BODIES:
        err_msg += f" These settings trained body={replacement!r}. {REMOVED_BODIES[replacement]}"
        replacement = None
    if replacement is not None and BODY_NAMES[replacement].has_distribution:
        if loss_reg not in (None, "mse"):
            replacement = None
    if replacement is not None and "body" not in config:
        err_msg += f" These settings trained body={replacement!r}; write that and delete them."
    logger.error(err_msg)
    raise ValueError(err_msg)


def body_name(config: dict) -> BodyName:
    """What this config's ``body`` fixes. The one reader: every package site that needs the
    body's distribution or loss calls this. Raises on a missing or undeclared value and on any of
    the three old settings, so no reader can fall back to a default."""
    refuse_old_body_settings(config)
    value = config.get("body")
    check_body(value)
    return BODY_NAMES[value]
