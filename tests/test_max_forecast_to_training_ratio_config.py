"""
The factor of ADR-082 is a required configuration field for a body that estimates its target.

`max_forecast_to_training_ratio` has no default: each model states it (owner decision,
2026-12-14). A body that estimates its target cannot be configured without it. A ranking body,
which the rule does not cover (#711), cannot be configured with it, because it would do nothing
there and read as if it did.
"""

import pytest
from pydantic import ValidationError

from views_hydranet.body.vocabulary import BODY_NAMES
from views_hydranet.utils.config_initializer import ConfigInitializer, HydraNetConfig

FIELD = "max_forecast_to_training_ratio"
ESTIMATING = sorted(v for v, row in BODY_NAMES.items() if row.output_estimates_target)
RANKING = sorted(v for v, row in BODY_NAMES.items() if not row.output_estimates_target)


def _config(valid_config_dict, body, **overrides):
    """A valid configuration for `body`, without the factor unless `overrides` gives it."""
    config = {k: v for k, v in valid_config_dict.items() if k != FIELD}
    config["body"] = body
    row = BODY_NAMES[body]
    if row.has_distribution:
        config["forecast_composition"] = "soft_gate"
    if not row.output_estimates_target:
        config["loss_reg_y_max"] = 262143.0
    return {**config, **overrides}


def test_the_bodies_under_test_are_all_of_them():
    assert ESTIMATING and RANKING
    assert set(ESTIMATING) | set(RANKING) == set(BODY_NAMES)


@pytest.mark.parametrize("body", ESTIMATING)
def test_a_body_that_estimates_its_target_is_refused_without_the_factor(valid_config_dict, body):
    with pytest.raises(ValidationError, match=f"requires '{FIELD}'"):
        HydraNetConfig(**_config(valid_config_dict, body))


@pytest.mark.parametrize("body", ESTIMATING)
def test_a_body_that_estimates_its_target_is_accepted_with_the_factor(valid_config_dict, body):
    config = HydraNetConfig(**_config(valid_config_dict, body, **{FIELD: 1000}))
    assert config.max_forecast_to_training_ratio == 1000.0
    assert config.model_dump()[FIELD] == 1000.0


@pytest.mark.parametrize("body", RANKING)
def test_a_ranking_body_is_accepted_without_the_factor(valid_config_dict, body):
    assert (
        HydraNetConfig(**_config(valid_config_dict, body)).max_forecast_to_training_ratio is None
    )


@pytest.mark.parametrize("body", RANKING)
def test_a_ranking_body_is_refused_with_the_factor(valid_config_dict, body):
    with pytest.raises(ValidationError, match=f"{FIELD}.*does not apply"):
        HydraNetConfig(**_config(valid_config_dict, body, **{FIELD: 1000}))


@pytest.mark.parametrize(
    "value", [0.5, 0, -3, float("inf"), float("nan")], ids=["0.5", "0", "-3", "inf", "nan"]
)
def test_a_factor_below_one_or_not_finite_is_refused(valid_config_dict, value):
    with pytest.raises(ValidationError, match=FIELD):
        HydraNetConfig(**_config(valid_config_dict, ESTIMATING[0], **{FIELD: value}))


@pytest.mark.parametrize("value", [1.0, 1.5, 5, 1000, 20000.0])
def test_the_factor_that_was_stated_is_the_factor_that_comes_out(valid_config_dict, value):
    """No value is replaced by another one on the way through the configuration."""
    stated = _config(valid_config_dict, ESTIMATING[0], **{FIELD: value})
    assert HydraNetConfig(**stated).max_forecast_to_training_ratio == value
    assert ConfigInitializer(stated).get_config()[FIELD] == value


def test_a_factor_of_exactly_one_is_accepted(valid_config_dict):
    HydraNetConfig(**_config(valid_config_dict, ESTIMATING[0], **{FIELD: 1.0}))


def test_the_shared_fixture_states_the_factor(valid_config_dict):
    """The fixture configures a body that estimates its target, so it needs the field."""
    assert BODY_NAMES[valid_config_dict["body"]].output_estimates_target
    assert FIELD in valid_config_dict
