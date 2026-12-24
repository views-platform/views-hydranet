"""The rule on made-up scores."""

import numpy as np
import pandas as pd
import pytest
from verdict import LEVELS, judge


def _scores(**change):
    rng = np.random.default_rng(0)
    base = {"crps_p50": 1.0, "crps_p80": 1.0, "mcb_any": 1.0} | {f"apc_{v}": 0.5 for v in LEVELS}
    rows = [
        {"step": s, "origin": o}
        | {k: v + change.get(k, 0) * (s <= 20) + 0.01 * rng.normal() for k, v in base.items()}
        for s in range(1, 37)
        for o in range(13)
    ]
    return pd.DataFrame(rows)


BETTER = {"crps_p50": -0.1, "crps_p80": -0.1, "mcb_any": -0.1}


def test_better_in_20_months_is_counted():
    held = judge(_scores(), _scores(**BETTER))
    assert all(held[k] >= 20 for k in ("crps_p50", "crps_p80", "calibration", "ap"))


@pytest.mark.parametrize("level", LEVELS)
def test_a_lower_ap_at_any_one_level_costs_the_month(level):
    held = judge(_scores(), _scores(**BETTER, **{f"apc_{level}": -0.1}))
    assert held["ap"] <= 16


@pytest.mark.parametrize(
    ("score", "name"),
    [("crps_p50", "crps_p50"), ("crps_p80", "crps_p80"), ("mcb_any", "calibration")],
)
def test_a_higher_error_costs_the_month(score, name):
    held = judge(_scores(), _scores(**(BETTER | {score: 0.1})))
    assert held[name] <= 16
    assert all(held[k] >= 20 for k in ("crps_p50", "crps_p80", "calibration") if k != name)
