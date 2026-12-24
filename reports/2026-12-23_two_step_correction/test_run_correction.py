"""The runner on small made-up forecasts (story T4, #851)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "2026-12-22_hurdle_experiment" / "eval")]
import run_correction as rc  # noqa: E402
from chance import Chance  # noqa: E402

TRAINED_TO, ORIGINS, T, N, S = 456, 5, 4, 3000, 16


def _forecasts(seed=0, target="lr_sb_best"):
    rng = np.random.default_rng(seed)
    last = TRAINED_TO + np.arange(ORIGINS)
    # one recorded series, so that a month seen from two origins has one value
    chance = 1 / (1 + np.exp(-rng.normal(-2, 1.5, N)))
    size = np.exp(rng.normal(1.5, 0.8, N))
    months = np.arange(TRAINED_TO - 35, TRAINED_TO + ORIGINS + T)
    series = np.where(
        rng.random((len(months), N)) < chance,
        np.ceil(3 * size * rng.exponential(1, (len(months), N))),
        0,
    )
    at = {m: i for i, m in enumerate(months)}
    y = np.stack([[series[at[m + h]] for h in range(1, T + 1)] for m in last])
    history = np.stack([series[at[m] - 35 : at[m] + 1] for m in last])
    draws = np.where(
        (chance > 0.2)[None, None, :, None] & (rng.random((ORIGINS, T, N, S)) < chance[:, None]),
        np.ceil(size[:, None] * rng.exponential(1, (ORIGINS, T, N, S))),
        0,
    ).astype(np.float32)
    gate = np.broadcast_to(chance, (ORIGINS, T, N)).copy()
    gate[-1] = np.nan  # the last origin has no gate file
    country = np.arange(N) % 40 - 1.0
    return rc.Forecasts(target, last, np.arange(N), country, draws, gate, y, history)


@pytest.fixture(scope="module")
def f():
    return _forecasts()


def _chain(f):
    return lambda month, step: (
        rc.fit_step(f, step, month, TRAINED_TO)[0],
        rc.opened_sizes(f, month, TRAINED_TO),
    )


def test_changing_recorded_deaths_after_the_forecast_month_changes_no_corrected_draw(f):
    month, o, step = 459, 3, 2
    later = _forecasts()
    for i, last in enumerate(later.last_known):
        for h in range(1, T + 1):
            if last + h > month:
                later.y[i, h - 1] = 7 + later.y[i, h - 1]
    for arm in [*rc.SIZE_ARMS, *rc.CHANCE_ARMS]:
        one, two = (rc.correct(g, o, step, arm, *_chain(g)(month, step)) for g in (f, later))
        np.testing.assert_array_equal(one, two)


def test_changing_one_recorded_month_that_is_known_does_change_the_fit(f):
    known = _forecasts()
    known.y[0, 1] = 5 * known.y[0, 1]  # origin 456, step 2: month 458
    assert (
        rc.fit_step(f, 2, 459, TRAINED_TO)[0]["a"]
        != rc.fit_step(known, 2, 459, TRAINED_TO)[0]["a"]
    )


def test_a_fit_for_one_step_ignores_the_other_steps(f):
    other = _forecasts()
    other.y[:, 2] *= 4
    other.draws[:, 2] *= 9
    assert rc.fit_step(f, 2, 460, TRAINED_TO)[0] == rc.fit_step(other, 2, 460, TRAINED_TO)[0]


def test_what_is_scored_and_what_is_listed_as_left_out(f):
    rows, skipped = rc.score_run(f, _chain(f))
    got = {(r["arm"], r["origin"] + 121, r["step"]) for r in rows}
    for o, month in enumerate(f.last_known):
        for step in range(1, T + 1):
            known = month - step >= TRAINED_TO
            assert ("uncorrected", month, step) in got
            assert (("size_b", month, step) in got) == known
            assert (("chance", month, step) in got) == (known and f.has_gate[o])
    listed = {(s["arm"], s["origin"] + 121, s["step"]) for s in skipped}
    assert not listed & got
    assert len(listed) + len(got) == ORIGINS * T * (3 + len(rc.SIZE_ARMS) + len(rc.CHANCE_ARMS))
    reasons = {s["reason"] for s in skipped if s["origin"] + 121 == 460 and s["step"] == 1}
    assert reasons == {"no gate file for this origin"}


def test_size_only_leaves_average_precision_exactly_as_it_was(f):
    rows, _ = rc.score_run(f, _chain(f))
    ap = {(r["arm"], r["origin"], r["step"]): r["ap_draws"] for r in rows}
    pairs = [(v, ap["uncorrected", k[1], k[2]]) for k, v in ap.items() if k[0] in rc.SIZE_ARMS]
    assert pairs and all(a == b for a, b in pairs)


def test_the_correction_repairs_a_known_shortfall(f):
    # recorded sizes are 3 times the draws', and cells below the threshold have deaths too
    rows, _ = rc.score_run(f, _chain(f))
    ratio = {(r["arm"], r["origin"], r["step"]): r["world_ratio"] for r in rows}
    key = (459 - 121, 1)
    assert ratio["uncorrected", *key] < 0.4
    assert ratio["chance_size_a", *key] == pytest.approx(1, abs=0.25)
    assert ratio["chance_size_b", *key] == pytest.approx(1, abs=0.25)


def test_the_opened_list_holds_each_recorded_cell_and_month_once(f):
    got = rc.opened_sizes(f, 458, TRAINED_TO)
    expected = {}
    for o, last in enumerate(f.last_known):
        for h in range(1, T + 1):
            if last + h <= 458:
                for c in np.flatnonzero((f.y[o, h - 1] > 0) & (f.draws[o, h - 1].sum(1) == 0)):
                    expected[last + h, c] = f.y[o, h - 1, c]
    assert sorted(got) == sorted(expected.values())


def test_saved_fits_give_the_same_corrected_draws(f):
    fits, opened = _chain(f)(460, 2)
    again = rc.fits_from_json(json.loads(json.dumps(rc.fits_to_json(fits))))
    assert again == fits
    for arm in [*rc.SIZE_ARMS, *rc.CHANCE_ARMS]:
        np.testing.assert_array_equal(
            rc.correct(f, 3, 2, arm, fits, opened), rc.correct(f, 3, 2, arm, again, opened)
        )


def test_fits_that_know_the_future_of_an_origin_are_refused(f, tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "load", lambda *a: f)
    path = tmp_path / "fits.json"
    path.write_text(json.dumps({"month": 457, "types": dict.fromkeys(rc.TARGETS, {})}))
    with pytest.raises(ValueError, match="later than the forecast"):
        rc.apply("run", "truth", str(tmp_path / "out"), str(path))


def test_country_crps_adds_cells_up_before_scoring_and_leaves_out_cells_without_a_country():
    draws = np.array([[1.0, 1.0], [2.0, 2.0], [9.0, 9.0], [5.0, 5.0]])
    y = np.array([4.0, 1.0, 100.0, 5.0])
    # country 7: forecast 3, recorded 5; country 8: exact; the cell worth 100 has no country
    assert rc.country_crps(draws, y, np.array([7.0, 7.0, -1.0, 8.0])) == pytest.approx(1.0)


def test_conflictology_draws_only_from_the_cells_own_past(f):
    ref = dict(rc._references(f, 2))
    for c in range(0, N, 500):
        assert set(np.unique(ref["conflictology"][:, c])) <= set(np.unique(f.history[2][:, c]))
    np.testing.assert_array_equal(ref["persistence"][3, :, 0], f.history[2][-1])
    assert isinstance(_chain(f)(460, 1)[0]["chance"], Chance)
