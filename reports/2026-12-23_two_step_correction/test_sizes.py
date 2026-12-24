"""Known-answer tests for the size step (story T3, #850).

Run: conda run --no-capture-output -n views-hydranet-env python -m pytest -q \
     reports/2026-12-23_two_step_correction/test_sizes.py
"""

import numpy as np
import pytest
from chance import TooFewPairs
from sizes import (
    METHODS,
    chance_and_size,
    fair_crps_of_sizes,
    ranks,
    size_only,
    sizes_once_per_cell_month,
)

S = 16


def _cells(n=20_000, seed=0, own=S):
    """Draws of n cells, each with its own typical size, plus one more draw per cell."""
    rng = np.random.default_rng(seed)
    centre = rng.normal(1.5, 0.8, n)
    x = np.exp(centre[:, None] + 0.7 * rng.normal(size=(n, S + 1)))
    draws = x[:, :S].copy()
    draws[:, own:] = 0
    return draws, x[:, S], rng


@pytest.mark.parametrize("name", METHODS)
def test_a_correct_forecast_is_left_nearly_unchanged(name):
    draws, y, rng = _cells()
    out = size_only(draws, METHODS[name](draws, y, rng), rng)
    assert out.mean() == pytest.approx(draws.mean(), rel=0.05)
    for q in (0.1, 0.5, 0.9, 0.99):
        assert np.quantile(out, q) == pytest.approx(np.quantile(draws, q), rel=0.07)


def test_regression_finds_the_known_line():
    draws, extra, rng = _cells()
    fit = METHODS["a"](draws, np.exp(0.4 + 1.3 * np.log(extra)), rng)
    assert fit.a == pytest.approx(0.4, abs=0.05)
    assert fit.b == pytest.approx(1.3, abs=0.04)


def test_mapping_finds_a_known_curve_that_is_not_a_line():
    def bend(x):
        return np.exp(np.log(x) + 0.25 * np.log(x) ** 2)

    draws, extra, rng = _cells()
    draws, extra = np.maximum(draws, 1), np.maximum(extra, 1)
    fit = METHODS["b"](draws, bend(extra), rng)
    x = np.quantile(draws, [0.2, 0.5, 0.9, 0.99])
    np.testing.assert_allclose(fit.map(x), bend(x), rtol=0.1)


def test_recalibration_makes_the_ranks_flat():
    draws, _, rng = _cells()
    # recorded sizes sit high among the draws: rank level with density 2u
    level = np.sqrt(rng.uniform(size=len(draws)))
    y = np.sort(draws, axis=1)[np.arange(len(draws)), (level * S).astype(int)]
    assert ranks(draws, y, rng).mean() == pytest.approx(2 / 3, abs=0.02)
    out = size_only(draws, METHODS["c"](draws, y, rng), rng)
    u = ranks(out, y, rng)
    assert u.mean() == pytest.approx(0.5, abs=0.02)


def test_ranks_of_a_calibrated_forecast_are_flat_also_with_ties_and_few_draws():
    rng = np.random.default_rng(1)
    x = rng.poisson(2, size=(50_000, S + 1)) + 1.0
    draws = x[:, :S].copy()
    draws[:, 3:] = 0
    share = np.histogram(ranks(draws, x[:, S], rng), bins=10, range=(0, 1))[0] / len(x)
    np.testing.assert_allclose(share, 0.1, atol=0.01)


def test_the_fit_uses_the_same_fair_crps_as_the_evaluation():
    rng = np.random.default_rng(2)
    d, y = np.sort(rng.gamma(1, 5, (50, S)), axis=1), rng.gamma(1, 5, 50)
    pairs = np.abs(d[:, :, None] - d[:, None, :]).sum((1, 2)) / (2 * S * (S - 1))
    expected = np.abs(d - y[:, None]).mean(1) - pairs
    np.testing.assert_allclose(fair_crps_of_sizes(d, np.full(50, S), y), expected)


def test_the_fair_crps_ignores_the_padding_of_cells_with_fewer_draws():
    d = np.array([[2.0, 6.0, 0.0, 0.0]])
    # |2-5| and |6-5| average to 2; the pair term is |2-6| * 2 / (2 * 2 * 1) = 2
    assert fair_crps_of_sizes(d, np.array([2]), np.array([5.0]))[0] == pytest.approx(0.0)


@pytest.mark.parametrize("name", METHODS)
def test_size_only_keeps_every_zero_and_every_non_zero(name):
    draws, y, rng = _cells(n=3000, own=5)
    draws[:500] = 0
    fit = METHODS[name](draws[500:], 3 * y[500:], rng)
    out = size_only(draws, fit, rng)
    np.testing.assert_array_equal(out > 0, draws > 0)


@pytest.mark.parametrize("name", ["a", "b"])
def test_a_larger_draw_never_becomes_smaller_than_a_smaller_one(name):
    draws, y, rng = _cells(n=3000)
    fit = METHODS[name](draws, 3 * y, rng)
    grid = np.geomspace(0.5 * draws.min(), 100 * draws.max(), 2000)
    assert (np.diff(fit.map(grid)) >= 0).all()


def test_above_the_largest_size_in_the_fit_mapping_keeps_the_ratio():
    draws, y, rng = _cells(n=3000)
    fit = METHODS["b"](draws, 3 * y, rng)
    top = draws.max()
    ratio = fit.map(np.array([top]))[0] / top
    np.testing.assert_allclose(
        fit.map(np.array([10 * top, 1000 * top])) / top, [10 * ratio, 1000 * ratio]
    )


def test_recalibration_stays_within_a_cells_own_draws():
    draws, y, rng = _cells(n=3000)
    out = size_only(draws, METHODS["c"](draws, 50 * y, rng), rng)
    assert (out <= draws.max(axis=1, keepdims=True) * (1 + 1e-9)).all()


@pytest.mark.parametrize("name", METHODS)
def test_too_few_cells_is_refused(name):
    draws, y, rng = _cells(n=99)
    with pytest.raises(TooFewPairs):
        METHODS[name](draws, y, rng)


@pytest.mark.parametrize("name", METHODS)
def test_a_fit_cell_without_deaths_or_without_a_draw_is_refused(name):
    draws, y, rng = _cells(n=300)
    y[0] = 0
    with pytest.raises(ValueError, match="deaths"):
        METHODS[name](draws, y, rng)
    draws, y, rng = _cells(n=300)
    draws[0] = 0
    with pytest.raises(ValueError, match="non-zero draw"):
        METHODS[name](draws, y, rng)


def test_chance_decides_how_many_draws_are_non_zero():
    draws, y, rng = _cells(n=6000)
    draws[3000:] = 0
    p = np.tile([0.1, 0.8], 3000)
    out = chance_and_size(
        draws, p, METHODS["a"](draws[:3000], y[:3000], rng), np.array([4.0]), rng
    )
    for part in (slice(0, 3000), slice(3000, 6000)):
        nz = (out[part] > 0).mean(axis=1)
        assert nz[0::2].mean() == pytest.approx(0.1, abs=0.01)
        assert nz[1::2].mean() == pytest.approx(0.8, abs=0.01)


def test_opened_cells_take_sizes_from_the_list_and_other_cells_from_their_own_draws():
    rng = np.random.default_rng(3)
    draws = np.zeros((400, S))
    draws[:200, 4] = 7.0
    out = chance_and_size(draws, np.ones(400), None, np.array([100.0, 200.0]), rng)
    assert set(np.unique(out[:200])) == {7.0}
    assert set(np.unique(out[200:])) == {100.0, 200.0}
    assert (out[200:] == 100).mean() == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("name", ["a", "b"])
def test_own_draws_are_corrected_in_the_combined_arm_and_the_list_is_not(name):
    draws, y, rng = _cells(n=2000)
    fit = METHODS[name](draws, 5 * y, rng)
    cells = np.zeros((2, S))
    cells[0, 0] = 7.0
    out = chance_and_size(cells, np.ones(2), fit, np.array([100.0]), rng)
    np.testing.assert_allclose(out[0], fit.map(np.array([7.0]))[0])
    np.testing.assert_allclose(out[1], 100.0)


def test_each_cell_and_month_is_listed_once():
    month = np.array([457, 457, 458, 457])
    cell = np.array([1, 1, 1, 2])
    size = np.array([5.0, 5.0, 9.0, 3.0])
    assert sorted(sizes_once_per_cell_month(month, cell, size)) == [3.0, 5.0, 9.0]


def test_two_different_recorded_sizes_for_one_cell_and_month_are_refused():
    with pytest.raises(ValueError, match="different"):
        sizes_once_per_cell_month(np.array([457, 457]), np.array([1, 1]), np.array([5.0, 6.0]))
