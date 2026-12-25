"""The guard of compose2.py that refuses a result with a score that is not a number."""

import numpy as np
import pytest
from compose2 import threshold_of, without_value


def rows(change=None):
    base = [
        {"arm": "delivered", "exp_any": 1.0, "brier_any": 0.1, "exp_total": 5.0},
        {"arm": "body", "exp_any": 2.0, "brier_any": 0.2, "exp_total": 6.0},
        {
            "arm": "anchored_pw",
            "exp_any": 3.0,
            "brier_any": 0.3,
            "exp_total": 7.0,
            "body_exp_any": 4.0,
        },
        {
            "arm": "hurdle_pw",
            "exp_any": 3.0,
            "brier_any": 0.3,
            "exp_total": 7.0,
            "body_exp_any": 4.0,
        },
    ]
    for (arm, col), v in (change or {}).items():
        for r in base:
            if r["arm"] == arm:
                if v is ...:
                    del r[col]
                else:
                    r[col] = v
    return base


def test_a_complete_result_passes():
    assert without_value(rows()) == []


@pytest.mark.parametrize("arm", ["delivered", "body", "anchored_pw", "hurdle_pw"])
@pytest.mark.parametrize("col", ["exp_any", "brier_any", "exp_total"])
@pytest.mark.parametrize("value", [np.nan, np.inf, ...])
def test_a_score_every_arm_owes(arm, col, value):
    assert without_value(rows({(arm, col): value})) == [f"{arm}: {col}"]


@pytest.mark.parametrize("arm", ["anchored_pw", "hurdle_pw"])
@pytest.mark.parametrize("value", [np.nan, ...])
def test_the_size_only_number_is_owed_by_arms_that_change_sizes(arm, value):
    assert without_value(rows({(arm, "body_exp_any"): value})) == [f"{arm}: body_exp_any"]


def test_the_size_only_number_on_another_arm_is_refused():
    assert without_value(rows({("body", "body_exp_any"): 1.0})) == ["unexpected: body_exp_any"]


@pytest.mark.parametrize(
    "rule", ["soft", "threshold_gate", "threshold_gate:0", "threshold_gate:1", "soft_gate:0.2"]
)
def test_bad_rules_are_refused(rule):
    with pytest.raises(ValueError):
        threshold_of(rule)


def test_rules():
    assert threshold_of("soft_gate") == 0.0 and threshold_of("threshold_gate:0.2") == 0.2
