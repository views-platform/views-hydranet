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
