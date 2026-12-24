"""Known-answer tests for the size step (story T3, #850).

Run: conda run --no-capture-output -n views-hydranet-env python -m pytest -q \
     reports/2026-12-23_two_step_correction/test_sizes.py
"""

from types import SimpleNamespace

import numpy as np
import pytest
import sizes
from chance import TooFewPairs
from sizes import (
    METHODS,
    QuantileMap,
    Recalibration,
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
    x = 1 + np.exp(centre[:, None] + 0.7 * rng.normal(size=(n, S + 1)))
    draws = x[:, :S].copy()
    draws[:, own:] = 0
    return draws, x[:, S], rng


@pytest.mark.parametrize("name", METHODS)
def test_a_correct_forecast_is_left_nearly_unchanged(name):
    draws, y, rng = _cells()
    out = size_only(draws, METHODS[name](draws, y, rng), rng)
    assert out.mean() == pytest.approx(draws.mean(), rel=0.05)
    # 10%: method c spreads the lowest slot from size 1 to the cell's smallest draw, which lowers
    # the small sizes a little even when nothing is wrong
    for q in (0.1, 0.5, 0.9, 0.99):
        assert np.quantile(out, q) == pytest.approx(np.quantile(draws, q), rel=0.1)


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
    draws, y, rng = _cells(n=100)
    with pytest.raises(TooFewPairs):
        METHODS[name](draws[:99], y[:99], rng)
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


def test_each_own_size_is_picked_equally_often():
    cell = np.zeros((2500, S))
    cell[:, [1, 5, 6, 9]] = [3.0, 1.0, 4.0, 2.0]
    rng = np.random.default_rng(4)
    out = chance_and_size(cell, np.ones(2500), None, np.array([99.0]), rng)
    values, counts = np.unique(out, return_counts=True)
    assert values.tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(counts / out.size, 0.25, atol=0.01)


def test_the_regression_leaves_out_and_counts_cells_with_one_own_size():
    draws, y, rng = _cells(n=1000)
    without = METHODS["a"](draws[300:], y[300:], rng)
    draws[:300, 1:] = 0
    fit = METHODS["a"](draws, y, rng)
    assert fit.cells_left_out == 300
    assert (fit.a, fit.b) == (without.a, without.b)


def test_a_regression_that_has_not_converged_is_refused(monkeypatch):
    stopped = SimpleNamespace(x=[0.0, 0.0], success=False, message="stopped")
    monkeypatch.setattr(sizes, "minimize", lambda *args, **kwargs: stopped)
    with pytest.raises(RuntimeError, match="converge"):
        METHODS["a"](*_cells(n=200))


def test_below_the_smallest_size_in_the_fit_mapping_keeps_the_ratio():
    fit = QuantileMap((np.log(4.0), np.log(8.0)), (np.log(12.0), np.log(16.0)))
    np.testing.assert_allclose(fit.map(np.array([1.0, 2.0, 4.0, 8.0])), [3.0, 6.0, 12.0, 16.0])


def test_mid_levels_by_hand():
    values, level = sizes._mid_levels(np.array([2.0, 1.0, 1.0, 5.0]), np.ones(4))
    assert values.tolist() == [1, 2, 5]
    np.testing.assert_allclose(level, [0.25, 0.625, 0.875])


def test_in_the_mapping_each_cell_weighs_the_same_whatever_its_number_of_draws():
    draws = np.zeros((200, S))
    draws[:100, 0] = 2.0
    draws[100:] = 10.0
    y = np.repeat([4.0, 30.0], 100)
    fit = METHODS["b"](draws, y, np.random.default_rng(5))
    np.testing.assert_allclose(fit.map(np.array([2.0, 10.0])), [4.0, 30.0])


@pytest.mark.parametrize(
    ("level", "size"), [(1 / 3, 2.0), (0.5, 4.0), (1 / 6, 2**0.5), (0.9, 8.0)]
)
def test_recalibration_reads_between_a_cells_own_sizes(level, size):
    draws = np.zeros((3, S))
    draws[:, [2, 7]] = [8.0, 2.0]
    out = Recalibration((level,)).sizes(draws, np.random.default_rng(6))
    np.testing.assert_allclose(out, size)


def test_recalibration_refuses_a_draw_between_zero_and_one():
    with pytest.raises(ValueError, match="whole numbers"):
        Recalibration((0.5,)).sizes(np.full((3, S), 0.2), np.random.default_rng(7))


@pytest.mark.parametrize("name", ["a", "b"])
def test_size_only_corrects_each_draw_where_it_stands(name):
    draws, y, rng = _cells(n=500)
    fit = METHODS[name](draws, 3 * y, rng)
    np.testing.assert_array_equal(size_only(draws, fit, rng), fit.map(draws))
