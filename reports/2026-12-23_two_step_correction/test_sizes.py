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
    fair_crps_of_sizes,
    ranks,
    redraw,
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
    out = METHODS[name](draws, y, rng).correct(draws)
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
    out = METHODS["c"](draws, y, rng).correct(draws)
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
    out = fit.correct(draws)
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
    out = METHODS["c"](draws, 50 * y, rng).correct(draws)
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


def test_each_cell_and_month_is_listed_once():
    month = np.array([457, 457, 458, 457])
    cell = np.array([1, 1, 1, 2])
    size = np.array([5.0, 5.0, 9.0, 3.0])
    assert sorted(sizes_once_per_cell_month(month, cell, size)) == [3.0, 5.0, 9.0]


def test_two_different_recorded_sizes_for_one_cell_and_month_are_refused():
    with pytest.raises(ValueError, match="different"):
        sizes_once_per_cell_month(np.array([457, 457]), np.array([1, 1]), np.array([5.0, 6.0]))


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


def test_recalibration_refuses_a_draw_between_zero_and_one():
    with pytest.raises(ValueError, match="whole numbers"):
        Recalibration((0.5,)).correct(np.full((3, S), 0.2))


@pytest.mark.parametrize("name", ["a", "b"])
def test_size_only_corrects_each_draw_where_it_stands(name):
    draws, y, rng = _cells(n=500)
    fit = METHODS[name](draws, 3 * y, rng)
    np.testing.assert_array_equal(fit.correct(draws), fit.map(draws))


def test_chance_decides_how_many_draws_are_non_zero():
    draws, _, rng = _cells(n=6000)
    draws[1500:3000, 3:] = 0
    draws[3000:] = 0
    p = np.tile([0.1, 0.8], 3000)
    share = (redraw(draws, p, np.array([4.0]), rng) > 0).mean(axis=1)
    for part in (slice(0, 1500), slice(1500, 3000), slice(3000, 6000)):
        assert share[part][0::2].mean() == pytest.approx(0.1, abs=0.015)
        assert share[part][1::2].mean() == pytest.approx(0.8, abs=0.015)
    # as many as independent draws would give, not a fixed number: 16 * 0.8 * 0.2 = 2.56
    assert (16 * share[1::2]).var() == pytest.approx(2.56, rel=0.1)


def test_own_sizes_are_kept_once_each_before_any_is_repeated():
    rng = np.random.default_rng(3)
    draws = np.zeros((3000, S))
    draws[:, [1, 5, 6, 9]] = [3.0, 1.0, 4.0, 2.0]
    few = redraw(draws, np.full(3000, 0.12), np.array([99.0]), rng)
    for row in few[(few > 0).sum(axis=1) <= 4]:
        values = row[row > 0]
        assert len(set(values)) == len(values)
    every = redraw(draws, np.ones(3000), np.array([99.0]), rng)
    assert all(set(row) == {1.0, 2.0, 3.0, 4.0} for row in every)
    for out in (few, every):
        values, counts = np.unique(out[out > 0], return_counts=True)
        assert values.tolist() == [1, 2, 3, 4]
        np.testing.assert_allclose(counts / counts.sum(), 0.25, atol=0.02)


def test_a_cell_with_only_zero_draws_takes_its_sizes_from_the_list():
    out = redraw(
        np.zeros((400, S)), np.ones(400), np.array([100.0, 200.0]), np.random.default_rng(3)
    )
    assert set(np.unique(out)) == {100.0, 200.0}
    assert (out == 100).mean() == pytest.approx(0.5, abs=0.05)


def test_a_forecast_that_is_already_right_loses_little():
    # the first version picked own sizes with repeats, which alone cost 4% in fair CRPS
    rng = np.random.default_rng(8)
    n = 150_000
    p = rng.uniform(0.2, 0.7, n)
    size = np.exp(rng.normal(1.5, 0.8, n))[:, None]
    x = np.where(
        rng.random((n, S + 1)) < p[:, None], np.ceil(size * rng.exponential(1, (n, S + 1))), 0
    )
    draws, y = x[:, :S], x[:, S]

    def crps(d):
        return fair_crps_of_sizes(np.sort(d, axis=1), np.full(n, S), y).mean()

    before = crps(draws)
    pairs = (y > 0) & (draws > 0).any(axis=1)
    for name in METHODS:
        fit = METHODS[name](draws[pairs], y[pairs], rng)
        assert crps(fit.correct(draws)) == pytest.approx(before, rel=0.01)
    opened = y[(y > 0) & (draws == 0).all(axis=1)]
    assert crps(redraw(draws, p, opened, rng)) == pytest.approx(before, rel=0.025)


def test_recalibration_leaves_draws_alone_when_the_ranks_are_flat_whatever_their_number():
    flat = Recalibration(tuple(((np.arange(5000) + 0.5) / 5000).tolist()))
    draws = np.zeros((3, S))
    draws[0, 4], draws[1, [2, 9]], draws[2] = 7.0, [9.0, 2.0], np.arange(2, S + 2)
    np.testing.assert_allclose(flat.correct(draws), draws)


def test_recalibration_reads_between_a_cells_own_sizes():
    draws = np.zeros((1, S))
    draws[0, [2, 7]] = [8.0, 2.0]  # at levels 2/3 and 1/3
    for level, size in ((0.5, 4.0), (1 / 3, 2.0), (1 / 6, 2**0.5), (0.9, 8.0)):
        out = Recalibration((level,)).correct(draws)
        np.testing.assert_allclose(out[0, [2, 7]], size)
    # recorded sizes in the upper half only: the lower draw moves up, the upper one is at the top
    out = Recalibration((0.5, 1.0)).correct(draws)
    assert out[0, 7] > 2 and out[0, 2] == pytest.approx(8)


# --- added 2026-12-26 after three independent reviews; each failed before its repair ---


def test_each_draw_is_non_zero_on_its_own_not_the_first_ones():
    # PLAN.md section 2: each of the 16 draws is non-zero independently. Packing them into the
    # first columns makes every total over cells (a country, the world) wrong.
    rng = np.random.default_rng(11)
    draws = np.zeros((4000, S))
    draws[:, :3] = [2.0, 5.0, 9.0]
    out = redraw(draws, np.full(4000, 0.10), np.array([4.0]), rng)
    per_draw = (out > 0).sum(axis=0)  # of 4000 cells; independent gives 400, sd 19
    assert per_draw.min() > 320 and per_draw.max() < 480
    totals = out.sum(axis=0)
    assert totals.max() / totals.min() < 1.6


def _right_forecast(n, seed, tail=1.5):
    """A forecast that is exactly right, with a heavy tail: the recorded size is one more draw."""
    rng = np.random.default_rng(seed)
    centre = 1 + 2 * rng.pareto(tail, n)
    x = np.ceil(centre[:, None] * rng.exponential(1, (n, S + 1)))
    return x[:, :S], x[:, S]


def test_one_huge_recorded_size_does_not_move_the_mapping_of_large_draws():
    draws, y = _right_forecast(1400, 7, tail=2.0)
    huge = y.copy()
    huge[17] = 113_395.0
    top = np.array([draws.max(), 10 * draws.max()])
    before = QuantileMap.fit(draws, y, None).map(top)
    after = QuantileMap.fit(draws, huge, None).map(top)
    np.testing.assert_allclose(after / before, 1.0, atol=0.15)


def test_the_mapping_of_a_right_forecast_does_not_pull_its_largest_draws_down():
    ratios = []
    for seed in range(30):
        draws, y = _right_forecast(300, seed)
        top = np.array([draws.max()])
        ratios.append(QuantileMap.fit(draws, y, None).map(top)[0] / top[0])
    assert 0.8 < np.median(ratios) < 1.25


@pytest.mark.parametrize("name", ["a", "b", "c"])
def test_a_missing_draw_is_refused_not_read_as_zero(name):
    draws, y, rng = _cells(n=300)
    fit = METHODS[name](draws, y, rng)
    draws[5, 0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        fit.correct(draws)
    with pytest.raises(ValueError, match="missing"):
        METHODS[name](draws, y, rng)


def test_redraw_refuses_a_missing_draw():
    draws = np.ones((4, S))
    draws[2, 3] = np.nan
    with pytest.raises(ValueError, match="missing"):
        redraw(draws, np.full(4, 0.5), np.array([4.0]), np.random.default_rng(0))
