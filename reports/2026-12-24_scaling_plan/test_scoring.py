"""Known-answer tests for the scores.

Run: conda run --no-capture-output -n views-hydranet-env python -m pytest -q \
     reports/2026-12-24_scaling_plan/test_scoring.py
"""

import numpy as np
import pytest
from scoring import (
    ap_star,
    concentration,
    firing_and_size,
    levels,
    reliability,
    resolution,
    threshold_crps,
)
from sklearn.metrics import average_precision_score

S = 16


def _world(n=20_000, seed=0):
    """Cells with their own chance and size; draws and record from the same distribution."""
    rng = np.random.default_rng(seed)
    p = 1 / (1 + np.exp(-rng.normal(-3, 1.5, n)))
    size = np.exp(rng.normal(1.5, 1.0, n))
    x = np.where(
        rng.random((n, S + 1)) < p[:, None],
        np.ceil(size[:, None] * rng.exponential(1, (n, S + 1))),
        0,
    )
    return p, x[:, :S], x[:, S], rng


def test_levels_come_from_the_events_of_the_fit_period():
    y = np.r_[np.zeros(900), np.arange(1, 101)]
    assert levels(y) == {"any": 1.0, "p50": 50.5, "p80": 80.2, "p95": 95.05}


def test_ap_is_one_for_a_perfect_order_and_zero_on_average_for_a_random_one():
    p, _, y, rng = _world(2000)
    assert ap_star(y > 0, y) == pytest.approx(1)
    assert np.mean([ap_star(y > 0, rng.random(2000)) for _ in range(300)]) == pytest.approx(
        0, abs=0.004
    )
    assert np.isnan(ap_star(np.zeros(5, bool), np.arange(5)))


def test_ap_agrees_with_sklearn_without_ties_and_with_the_average_over_orders_with_ties():
    rng = np.random.default_rng(1)
    y, x = rng.random(400) < 0.1, rng.random(400)
    n, size = y.sum(), 400
    chance = (n - 1) / (size - 1) + (1 / np.arange(1, size + 1)).sum() * (size - n) / (
        size * (size - 1)
    )
    assert ap_star(y, x) == pytest.approx((average_precision_score(y, x) - chance) / (1 - chance))
    tied = np.round(x * 4)
    broken = [ap_star(y, tied + 1e-6 * rng.random(400)) for _ in range(4000)]
    assert ap_star(y, tied) == pytest.approx(np.mean(broken), abs=0.002)


def test_ap_sees_a_displaced_forecast():
    p, draws, y, _ = _world()
    good, moved = (ap_star(y > 0, d.mean(axis=1)) for d in (draws, np.roll(draws, 90, axis=0)))
    assert abs(moved) < 0.02 and good > moved + 0.1


def test_threshold_crps_by_hand_and_against_the_integral():
    # draws 2 and 6, record 5, level 4: only the scale above 4 counts, so draws 4 and 6
    assert threshold_crps(np.array([[2.0, 6.0]]), np.array([5.0]), 4.0)[0] == pytest.approx(1 - 1)
    rng = np.random.default_rng(2)
    x, y = rng.gamma(1, 10, 4000), 17.0
    z = np.linspace(8, 400, 4001)
    gap = (np.searchsorted(np.sort(x), z, side="right") / len(x) - (y <= z)) ** 2
    integral = ((gap[1:] + gap[:-1]) / 2).sum() * (z[1] - z[0])
    assert threshold_crps(x[None], np.array([y]), 8.0)[0] == pytest.approx(integral, rel=0.01)


@pytest.mark.parametrize("level", [1, 5, 20])
def test_threshold_crps_prefers_the_right_forecast_on_average(level):
    _, draws, y, _ = _world(200_000)
    right = threshold_crps(draws, y, level).mean()
    for wrong in (0.3 * draws, 3 * draws, np.zeros_like(draws), np.roll(draws, 90, axis=0)):
        assert threshold_crps(wrong, y, level).mean() > right


def test_a_change_only_below_the_level_does_not_move_the_score():
    _, draws, y, _ = _world(2000)
    low = np.where(draws < 10, 0, draws)
    np.testing.assert_allclose(threshold_crps(low, y, 10), threshold_crps(draws, y, 10))
    assert (threshold_crps(low, y, 1) != threshold_crps(draws, y, 1)).any()


def test_a_cell_below_the_level_in_forecast_and_record_scores_zero():
    draws, y = np.zeros((3, S)), np.array([0.0, 3.0, 0.0])
    draws[2] = 4.0
    np.testing.assert_array_equal(threshold_crps(draws, y, 5.0), 0.0)


def test_concentration():
    y = np.arange(1000.0)
    share, effective = concentration(np.ones(1000), y)
    assert share == pytest.approx(0.1) and effective == pytest.approx(1000)
    share, effective = concentration(np.where(y == 999, 1.0, 0), y)
    assert share == 1 and effective == pytest.approx(1)


def test_right_chances_stay_under_the_floor_and_wrong_ones_do_not():
    p, _, _, rng = _world()
    y = rng.random(len(p)) < p
    fine = reliability(p, y, rng)
    assert fine["mcb"] < fine["mcb_floor"]
    assert fine["brier"] == pytest.approx(fine["mcb"] - fine["dsc"] + fine["unc"])
    for wrong in (p**2, np.sqrt(p)):
        r = reliability(wrong, y, rng)
        assert r["mcb"] > 3 * r["mcb_floor"]
        assert r["dsc"] == pytest.approx(fine["dsc"])  # a rescaling keeps what the order knows


def test_resolution_of_a_perfect_a_random_and_a_noisy_order():
    rng = np.random.default_rng(3)
    y = np.ceil(np.exp(rng.normal(2, 1.5, 600)))
    y[:200] = 0
    ratio, share, at = resolution(y, y)
    assert at == ratio[0] and (share == 1).all()
    _, share, _ = resolution(y, np.ones(600))
    assert (share == 0.5).all()
    # noise of sd 1 on the log scale: right with chance Phi(log ratio / sqrt 2), 0.7 at 2.1 times
    at = np.median([resolution(y, np.log(y + 1e-9) + rng.normal(0, 1, 600))[2] for _ in range(20)])
    assert at == pytest.approx(2.1, abs=0.3)
    # only the order of the score matters
    x = np.log(y + 1e-9) + rng.normal(0, 1, 600)
    assert resolution(y, x)[2] == resolution(y, np.exp(3 * x))[2]


def test_firing_and_size_see_errors_that_cancel_in_the_total():
    _, draws, y, _ = _world(200_000)
    fine = firing_and_size(draws, y)
    assert fine["activation_ratio"] == pytest.approx(1, abs=0.03)
    half = draws * 2
    half[:, ::2] = 0  # fires half as often, twice as large: the total is unchanged
    wrong = firing_and_size(half, y)
    assert half.sum() == pytest.approx(draws.sum(), rel=0.03)
    assert wrong["activation_ratio"] == pytest.approx(0.5, abs=0.03)
    big = firing_and_size(3 * draws, y)
    assert big["size_ratio"] == pytest.approx(3 * fine["size_ratio"])
