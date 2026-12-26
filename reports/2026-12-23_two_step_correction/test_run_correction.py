"""The runner on small made-up forecasts (story T4, #851)."""

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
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
    # the gate is wrong by a different, known amount at each step: logit gate = logit chance - step
    logit = np.log(chance / (1 - chance))
    gate = np.stack([1 / (1 + np.exp(-(logit - h))) for h in range(1, T + 1)])
    gate = np.broadcast_to(gate, (ORIGINS, T, N)).copy()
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


def test_each_step_has_its_own_chance_fit_from_its_own_gate(f):
    for step in (1, 2, 3):
        fit = rc.fit_step(f, step, 460, TRAINED_TO)[0]["chance"]
        assert fit.a == pytest.approx(step, abs=0.25)
        # and it is applied to that step's gate: the corrected share of non-zero draws is right
        out = rc.correct(f, 3, step, "chance", *_chain(f)(460, step))
        assert (out > 0).mean() == pytest.approx((f.y > 0).mean(), rel=0.06)


def test_saved_fits_applied_to_a_later_run_equal_a_direct_correction(f, tmp_path, monkeypatch):
    later = _forecasts()
    later.last_known = later.last_known + 20
    runs = {"old": f, "new": later}
    monkeypatch.setattr(rc, "load", lambda run, truth, target: runs[run])
    monkeypatch.setattr(rc, "TARGETS", ("lr_sb_best",))
    path = tmp_path / "fits.json"
    month = TRAINED_TO + ORIGINS + T
    rc.freeze("old", "truth", str(path), TRAINED_TO, month)
    rc.apply("new", "truth", str(tmp_path / "out"), str(path))
    rows = pd.read_csv(tmp_path / "out" / "rows.csv").set_index(["arm", "origin", "step"])
    opened = rc.opened_sizes(f, month, TRAINED_TO)
    for step in range(1, T + 1):
        fits, _ = rc.fit_step(f, step, month, TRAINED_TO)
        for arm in [*rc.SIZE_ARMS, *rc.CHANCE_ARMS]:
            total = rc.correct(later, 1, step, arm, fits, opened).mean(axis=1).sum()
            origin = later.last_known[1] - 121
            assert rows.loc[(arm, origin, step), "world_forecast"] == pytest.approx(total)


def test_the_cell_groups_use_the_last_12_months_and_conflictology_the_last_36(f):
    rows = rc._score(f, 1, "uncorrected", {1: f.draws[1, 0].astype(float)})
    quiet = f.history[1][-12:].sum(axis=0) == 0
    assert rows[0]["level_quiet_cells"] == quiet.sum()
    marked = _forecasts()
    marked.history = np.broadcast_to(np.arange(36.0)[None, :, None], marked.history.shape)
    drawn = dict(rc._references(marked, 0))["conflictology"]
    share = np.bincount(drawn.astype(int).ravel(), minlength=36) / drawn.size
    np.testing.assert_allclose(share, 1 / 36, rtol=0.1)


def _npy(a):
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


def _npz(**arrays):
    b = io.BytesIO()
    np.savez(b, **arrays)
    return b.getvalue()


def test_load_puts_every_value_at_its_own_month_cell_and_type(tmp_path):
    """Every value in the files is a code for where it belongs, in the real file layout."""
    cells = {101: (1, 1), 102: (1, 7), 103: (5, 2), 104: (300, 650)}  # row, col

    def recorded(month, cell, k):
        return 1000 * month + 10 * (cell - 100) + k

    truth = pd.DataFrame(
        [
            (m, c, *(recorded(m, c, k) for k in range(3)), *rowcol, float(c))
            for m in range(400, 475)
            for c, rowcol in cells.items()
        ],
        columns=["month_id", "priogrid_id", *rc.TARGETS, "row", "col", "c_id"],
    ).sample(frac=1, random_state=0)
    truth.set_index(["month_id", "priogrid_id"]).to_parquet(tmp_path / "truth.parquet")
    run, stage = tmp_path / "run", tmp_path / "stage"
    (run / "draws").mkdir(parents=True)
    (run / "body_mean_x").mkdir()
    prefix = "predictions_validation_20990101_000000"
    for i, last in enumerate((456, 457)):
        time = np.tile(np.arange(last + 1, last + 4), 4)
        unit = np.repeat(list(cells), 3)
        for k, target in enumerate(rc.TARGETS):
            folder = stage / prefix / f"origin_{i}" / target
            folder.mkdir(parents=True)
            draws = np.stack([recorded(time, unit, k) + 0.25 * s for s in range(2)], axis=1)
            (folder / "identifiers.npz").write_bytes(_npz(time=time, unit=unit))
            (folder / "y_pred.npy").write_bytes(_npy(draws))
    h, w = np.arange(360)[None, :, None, None], np.arange(720)[None, None, :, None]
    step, kind = np.arange(3)[:, None, None, None], np.arange(3)[None, None, None, :]
    gate = np.broadcast_to(h + w / 1000 + 1000.0 * step + 10_000.0 * kind, (3, 360, 720, 3))
    np.savez(run / "body_mean_x" / "bodymean_origin336.npz", gate=gate, origin=336)
    tar = run / "draws" / f"{prefix}_lr.tar"
    with tarfile.open(tar, "w") as archive:
        archive.add(stage / prefix, arcname=prefix)
    subprocess.run(["zstd", "-q", "--rm", str(tar)], check=True)

    for k, target in enumerate(rc.TARGETS):
        f = rc.load(str(run), str(tmp_path / "truth.parquet"), target)
        assert f.last_known.tolist() == [456, 457] and f.cells.tolist() == list(cells)
        assert f.country.tolist() == list(cells) and f.has_gate.tolist() == [False, True]
        for o, last in enumerate(f.last_known):
            for j, cell in enumerate(f.cells):
                ahead = [recorded(last + s, cell, k) for s in (1, 2, 3)]
                assert f.y[o, :, j].tolist() == ahead
                assert f.draws[o, :, j, 1].tolist() == [v + 0.25 for v in ahead]
                past = [recorded(m, cell, k) for m in range(last - 35, last + 1)]
                assert f.history[o, :, j].tolist() == past
                row, col = cells[cell]
                spot = (360 - row) + (col - 1) / 1000 + 10_000 * k
                if o == 1:
                    np.testing.assert_allclose(f.gate[1, :, j], spot + 1000 * np.arange(3))
