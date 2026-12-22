"""Known-answer tests for the hurdle experiment's evaluation (story F2, #841).

Each test builds a made-up forecast whose right answer is known, and checks the module returns it.
Run: conda run --no-capture-output -n views-hydranet-env python -m pytest -q \
     reports/2026-12-22_hurdle_experiment/eval/test_hurdle_eval.py
"""

import numpy as np
import pytest
from hurdle_eval import fair_crps, match_cells, score_origin

T, N, S = 36, 400, 16
RNG = np.random.default_rng(0)


def _truth():
    # 60 active cells with heavy-tailed counts, the rest zero, varying by month.
    y = np.zeros((T, N))
    active = RNG.choice(N, 60, replace=False)
    y[:, active] = RNG.negative_binomial(0.5, 0.01, size=(T, 60))
    return y


def _history(y):
    # the 12 months up to the last known month: reuse the first 12 forecast months' pattern
    return y[:12].copy()


def _perfect(y):
    return np.repeat(y[:, :, None], S, axis=2)


def _rows_by_step(rows):
    return {r["step"]: r for r in rows}


def test_a_perfect_forecast_has_level_one_ap_one_and_zero_crps():
    y = _truth()
    rows = score_origin(_perfect(y), y, _history(y), origin=0, target="lr_sb_best")
    assert len(rows) == T and [r["step"] for r in rows] == list(range(1, T + 1))
    for r in rows:
        assert r["world_ratio"] == pytest.approx(1.0)
        for g in ("top10", "next90", "other_active"):
            if r[f"level_{g}_recorded"] > 0:
                assert r[f"level_{g}_ratio"] == pytest.approx(1.0)
        assert r["ap_draws"] == pytest.approx(1.0)
        assert r["crps_all"] == pytest.approx(0.0)
        assert r["crps_events"] == pytest.approx(0.0)


def test_a_tenth_of_the_truth_gives_level_one_tenth_in_every_group():
    y = _truth()
    rows = score_origin(_perfect(y) / 10.0, y, _history(y), origin=0, target="lr_sb_best")
    for r in rows:
        assert r["world_ratio"] == pytest.approx(0.1)
        for g in ("top10", "next90", "other_active"):
            if r[f"level_{g}_recorded"] > 0:
                assert r[f"level_{g}_ratio"] == pytest.approx(0.1)
        for b in ("0", "1_3", "4_100", "gt100"):
            if r[f"lastmonth_{b}_recorded"] > 0:
                assert r[f"lastmonth_{b}_ratio"] == pytest.approx(0.1)


def test_shuffled_cells_keep_the_world_total_and_lose_ap():
    y = _truth()
    d = _perfect(y)
    perm = RNG.permutation(N)
    rows = score_origin(d[:, perm, :], y, _history(y), origin=0, target="lr_sb_best")
    for r in rows:
        assert r["world_ratio"] == pytest.approx(1.0)
        assert r["ap_draws"] < 0.6


def test_an_error_at_one_step_shows_only_at_that_step():
    y = _truth()
    d = _perfect(y)
    d[17] *= 3.0  # step 18 only
    rows = _rows_by_step(score_origin(d, y, _history(y), origin=0, target="lr_sb_best"))
    assert rows[18]["world_ratio"] == pytest.approx(3.0)
    for h in (1, 6, 12, 17, 19, 24, 36):
        assert rows[h]["world_ratio"] == pytest.approx(1.0)


def test_each_row_names_its_origin_and_type_so_nothing_is_pooled():
    # An error in one (origin, type) cannot leak into another: each call scores one of each.
    y = _truth()
    good = score_origin(_perfect(y), y, _history(y), origin=3, target="lr_sb_best")
    bad = score_origin(_perfect(y) * 2, y, _history(y), origin=7, target="lr_ns_best")
    assert {(r["origin"], r["target"]) for r in good} == {(3, "lr_sb_best")}
    assert {(r["origin"], r["target"]) for r in bad} == {(7, "lr_ns_best")}
    assert all(r["world_ratio"] == pytest.approx(1.0) for r in good)
    assert all(r["world_ratio"] == pytest.approx(2.0) for r in bad)


def test_exceedance_counts_match_the_known_answer():
    y = np.zeros((T, N))
    y[:, :5] = 2000.0  # five cells above 1,000 every month
    d = np.zeros((T, N, S))
    d[:, :5, :8] = 2000.0  # half the draws above 1,000 in those five cells
    rows = score_origin(d, y, np.zeros((12, N)), origin=0, target="lr_sb_best")
    for r in rows:
        assert r["exceed_1000_recorded"] == 5
        assert r["exceed_1000_forecast"] == pytest.approx(2.5)


def test_the_world_interval_comes_from_the_per_draw_totals():
    y = np.ones((T, N))
    d = np.zeros((T, N, S))
    for s in range(S):
        d[:, :, s] = s  # per-draw world total = s * N
    r = score_origin(d, y, np.zeros((12, N)), origin=0, target="lr_sb_best")[0]
    totals = np.arange(S) * N
    assert r["world_forecast_q05"] == pytest.approx(np.quantile(totals, 0.05))
    assert r["world_forecast_q95"] == pytest.approx(np.quantile(totals, 0.95))


def test_a_calibrated_forecast_has_a_flat_pit():
    # truth drawn from the same distribution as the draws -> PIT uniform.
    rng = np.random.default_rng(1)
    lam = rng.gamma(1.0, 5.0, size=(T, N))
    d = rng.poisson(lam[:, :, None], size=(T, N, 200)).astype(float)
    y = rng.poisson(lam).astype(float)
    rows = score_origin(d, y, np.zeros((12, N)), origin=0, target="lr_sb_best")
    assert np.median([r["pit_noncalibration"] for r in rows]) < 0.03


def test_fair_crps_matches_the_pairwise_definition():
    rng = np.random.default_rng(2)
    x = rng.poisson(3.0, size=(50, 7)).astype(float)
    y = rng.poisson(3.0, size=50).astype(float)
    m = x.shape[1]
    brute = np.abs(x - y[:, None]).mean(1) - np.abs(x[:, :, None] - x[:, None, :]).sum((1, 2)) / (
        2 * m * (m - 1)
    )
    np.testing.assert_allclose(fair_crps(x, y), brute, rtol=1e-12, atol=1e-12)


def test_gate_and_body_level_are_scored_when_given():
    y = _truth()
    body_level = y / 4.0
    gate_p = (y > 0).astype(float)
    rows = score_origin(
        _perfect(y),
        y,
        _history(y),
        origin=0,
        target="lr_sb_best",
        gated_body_mean=body_level,
        gate_prob=gate_p,
    )
    for r in rows:
        assert r["world_body_mean_ratio"] == pytest.approx(0.25)
        assert r["ap_gate"] == pytest.approx(1.0)


def test_a_forecast_cell_with_no_truth_raises():
    with pytest.raises(ValueError, match="no recorded value"):
        match_cells(np.array([1, 2, 3, 99]), np.array([1, 2, 3, 4]))


def test_matched_cells_keep_the_forecast_order():
    idx = match_cells(np.array([30, 10, 20]), np.array([10, 20, 30, 40]))
    np.testing.assert_array_equal(idx, [2, 0, 1])


# ── membership, boundaries and masks (added after the guard audit of #845) ──────────


def _one(d, y, hist, **kw):
    return score_origin(d, y, hist, origin=0, target="lr_sb_best", **kw)[0]


def test_groups_come_from_history_ranked_largest_first():
    hist = np.tile(np.arange(N, dtype=float), (12, 1))  # cell N-1 is the largest
    y = np.zeros((T, N))
    y[:, N - 10 :] = 1.0  # deaths only in the 10 cells with the largest history
    y[:, :10] = 5.0  # and in 10 quiet-looking cells (history 0..9, cell 0 has history 0)
    r = _one(np.repeat(y[:, :, None], S, 2), y, hist)
    assert r["level_top10_recorded"] == 10.0
    assert r["level_next90_recorded"] == 0.0
    assert r["level_top10_cells"] == 10 and r["level_next90_cells"] == 90
    assert r["level_quiet_cells"] == 1  # only cell 0 has history 0
    cells = sum(r[f"level_{g}_cells"] for g in ("top10", "next90", "other_active", "quiet"))
    assert cells == N


def test_groups_are_not_taken_from_the_truth():
    hist = np.zeros((12, N))
    hist[:, :10] = 100.0  # history's top 10: cells 0-9
    y = np.zeros((T, N))
    y[:, 10:20] = 1000.0  # truth's top 10: cells 10-19
    y[:, :10] = 1.0
    r = _one(np.repeat(y[:, :, None], S, 2), y, hist)
    assert r["level_top10_recorded"] == 10.0


def test_last_month_bins_use_the_last_known_month_with_inclusive_edges():
    hist = np.zeros((12, N))
    hist[-1, :7] = 3.0  # 1-3 bin, upper edge
    hist[-1, 7:12] = 100.0  # 4-100 bin, upper edge
    hist[0, 12:] = 50.0  # first month only: must not count
    y = np.ones((T, N))
    r = _one(np.ones((T, N, S)), y, hist)
    assert r["lastmonth_1_3_cells"] == 7
    assert r["lastmonth_4_100_cells"] == 5
    assert r["lastmonth_0_cells"] == N - 12


def test_exceedance_is_strictly_above_the_threshold():
    y = np.zeros((T, N))
    y[:, 0] = 1000.0
    d = np.full((T, N, S), 1000.0)
    r = _one(d, y, np.zeros((12, N)))
    assert r["exceed_1000_recorded"] == 0
    assert r["exceed_1000_forecast"] == 0.0


def test_event_pit_is_computed_on_cells_with_deaths_only():
    y = _truth()
    d = np.repeat(y[:, :, None], S, 2)
    d[:, y[0] == 0, :] = 10.0  # badly wrong on the zero cells only (y is zero there each month)
    rows = score_origin(d, y, _history(y), origin=0, target="lr_sb_best")
    assert max(r["pit_noncalibration_events"] for r in rows) < 0.1
    assert min(r["pit_noncalibration"] for r in rows) > 0.1


def test_ap_and_brier_use_the_chance_of_any_death_not_the_mean():
    y = np.zeros((T, N))
    y[:, :50] = 1.0
    d = np.zeros((T, N, S))
    d[:, :50, :] = 1.0  # event cells: P=1, mean=1
    d[:, 50:, 0] = 1000.0  # zero cells: P=1/16, mean=62.5
    r = _one(d, y, np.zeros((12, N)))
    assert r["ap_draws"] == pytest.approx(1.0)
    assert r["brier_draws"] == pytest.approx((N - 50) * (1 / 16) ** 2 / N)


def test_crps_events_is_averaged_over_cells_with_deaths_only():
    y = _truth()
    d = np.repeat(y[:, :, None], S, 2)
    d[:, y[0] == 0, :] = 7.0
    r = _one(d, y, _history(y))
    assert r["crps_events"] == pytest.approx(0.0)
    assert r["crps_all"] > 0


def test_the_cell_forecast_is_the_mean_of_the_draws():
    y = np.full((T, N), 10.0)
    d = np.zeros((T, N, S))
    d[:, :, 0] = 160.0  # mean 10, median 0
    assert _one(d, y, np.zeros((12, N)))["world_ratio"] == pytest.approx(1.0)


def test_gate_scores_come_from_the_gate_not_the_draws():
    y = _truth()
    perm = RNG.permutation(N)
    d = np.repeat(y[:, perm, None], S, 2)  # draws in the wrong cells
    gate = (y > 0).astype(float)
    r = _one(d, y, _history(y), gate_prob=gate, gated_body_mean=y / 4.0)
    assert r["ap_gate"] == pytest.approx(1.0)
    assert r["brier_gate"] == pytest.approx(0.0)
    assert r["level_top10_body_mean_ratio"] == pytest.approx(0.25)
    half = _one(d, y, _history(y), gate_prob=np.full((T, N), 0.5))
    assert half["brier_gate"] == pytest.approx(0.25)


def test_last_month_bins_include_their_lower_edges():
    hist = np.zeros((12, N))
    hist[-1, :2] = 1.0
    hist[-1, 2:5] = 4.0
    hist[-1, 5:9] = 101.0
    r = _one(np.ones((T, N, S)), np.ones((T, N)), hist)
    assert (r["lastmonth_1_3_cells"], r["lastmonth_4_100_cells"], r["lastmonth_gt100_cells"]) == (
        2,
        3,
        4,
    )
