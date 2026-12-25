"""Known answers for the two functions that carry the predictions of LOG_LINK.md section 8."""

import numpy as np
import pytest
from score_predictions import share, slope


def test_a_mean_of_a_tenth_of_the_recorded_deaths_reads_as_ten_percent_with_no_spread():
    y = np.array([[200.0, 0.0, 500.0], [300.0, 150.0, 0.0]])
    use = y > 0
    pct, lo, hi, cells = share(y / 10, y, use, np.random.default_rng(0))
    assert (pct, lo, hi, cells) == pytest.approx((10.0, 10.0, 10.0, 3))


def test_cells_outside_the_group_do_not_count():
    y = np.array([[200.0, 400.0]])
    mu = np.array([[100.0, 4000.0]])
    pct, _, _, cells = share(mu, y, np.array([[True, False]]), np.random.default_rng(0))
    assert (pct, cells) == pytest.approx((50.0, 1))


def test_the_interval_comes_from_the_cells_and_holds_the_ratio_of_the_sums():
    y = np.array([[100.0, 100.0, 100.0, 100.0]])
    mu = np.array([[10.0, 10.0, 90.0, 90.0]])
    pct, lo, hi, _ = share(mu, y, y > 0, np.random.default_rng(0))
    assert pct == pytest.approx(50.0)
    assert 10.0 <= lo < 50.0 < hi <= 90.0


def test_no_recorded_deaths_gives_no_number():
    pct, *_ = share(
        np.ones((1, 2)), np.zeros((1, 2)), np.ones((1, 2), bool), np.random.default_rng(0)
    )
    assert np.isnan(pct)


@pytest.mark.parametrize("b", [0.2, 1.0])
def test_the_slope_of_a_power_of_last_month_is_that_power(b):
    last = np.array([20.0, 50.0, 200.0, 500.0, 2000.0, 5000.0, 3.0])
    got, d, classes = slope(last, 2.0 * (1 + last) ** b, last)
    assert (got, d, classes) == pytest.approx((b, np.log(2.0), 6))


def test_classes_below_ten_do_not_enter_the_slope():
    last = np.array([20.0, 200.0, 2000.0, 0.0, 1.0, 5.0])
    value = np.concatenate([(1 + last[:3]) ** 0.5, [1e6, 1e6, 1e6]])
    assert slope(last, value, last)[0] == pytest.approx(0.5)


def test_fewer_than_three_classes_give_no_slope():
    last = np.array([20.0, 200.0])
    assert np.isnan(slope(last, last, last)[0])
