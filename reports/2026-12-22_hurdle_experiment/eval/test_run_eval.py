"""The runner against tiny made-up run folders in the real archive layout (story F3, #842)."""

import io
import subprocess
import tarfile

import numpy as np
import pandas as pd
import pytest
import run_eval

CELLS = np.array([101, 102, 103, 104])
GRID = {101: (1, 1), 102: (1, 7), 103: (5, 2), 104: (300, 650)}  # (row, col), not symmetric
FIRST_LAST_KNOWN = 132  # origin 11: 12 months of history (121-132) in the truth file


def _npy(a):
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


def _npz(**kw):
    b = io.BytesIO()
    np.savez(b, **kw)
    return b.getvalue()


def _truth_values():
    rng = np.random.default_rng(0)
    months = np.arange(121, FIRST_LAST_KNOWN + 3 + 37)
    # a different recorded series per type and cell
    return months, {
        t: {c: rng.poisson(2.0 + 3 * k, size=len(months)).astype(float) for c in CELLS}
        for k, t in enumerate(run_eval.TARGETS)
    }


def _make_run(
    tmp_path, n_origins=2, scales=None, body=False, body_origin_shift=0, corrupt_pairs=False
):
    scales = scales or [1.0] * n_origins
    months_all, truth = _truth_values()
    rows = [
        (m, c, *(truth[t][c][i] for t in run_eval.TARGETS), *GRID[c])
        for i, m in enumerate(months_all)
        for c in CELLS
    ]
    df = pd.DataFrame(
        rows,
        columns=["month_id", "priogrid_id", *run_eval.TARGETS, "row", "col"],
    ).set_index(["month_id", "priogrid_id"])
    truth_path = tmp_path / "truth.parquet"
    df.to_parquet(truth_path)

    run = tmp_path / "run"
    (run / "draws").mkdir(parents=True)
    prefix = "predictions_calibration_20990101_000000"
    staging = tmp_path / "stage"
    for k in range(n_origins):
        last_known = FIRST_LAST_KNOWN + k
        origin = last_known - 121
        months = np.arange(last_known + 1, last_known + 37)
        for t in run_eval.TARGETS:
            unit = np.repeat(CELLS, len(months)).astype(np.int32)  # cell-major, as the archive
            time = np.tile(months, len(CELLS)).astype(np.int32)
            if corrupt_pairs and k == 0 and t == "lr_sb_best":
                time[1] = time[0]  # one (month, cell) pair twice, another missing
            vals = np.array([truth[t][c][m - 121] for c, m in zip(unit, time)])
            y = np.repeat((vals * scales[k])[:, None], 4, axis=1).astype(np.float32)
            d = staging / prefix / f"origin_{k}" / t
            d.mkdir(parents=True, exist_ok=True)
            (d / "identifiers.npz").write_bytes(_npz(time=time, unit=unit))
            (d / "y_pred.npy").write_bytes(_npy(y))
        if body:
            bdir = run / "body_mean_calibration_x"
            bdir.mkdir(exist_ok=True)
            h = np.arange(360)[:, None]
            w = np.arange(720)[None, :]
            gate = np.stack([(h * 1000 + w + 1e6 * kk) for kk in range(3)], -1)  # code (h, w, k)
            gate = np.broadcast_to(gate.astype(np.float32), (36, 360, 720, 3))
            mu = np.ones((36, 3, 360, 720), dtype=np.float32)
            np.savez_compressed(
                bdir / f"bodymean_origin{origin}.npz",
                mu=mu,
                gate=gate,
                origin=np.int64(origin + body_origin_shift),
            )
    tar = run / "draws" / f"{prefix}_lr.tar"
    with tarfile.open(tar, "w") as tf:
        tf.add(staging / prefix, arcname=prefix)
    subprocess.run(["zstd", "-q", "--rm", str(tar)], check=True)
    return run, truth_path


def _capture(monkeypatch):
    calls = []
    real = run_eval.score_origin

    def spy(draws, truth, history, **kw):
        calls.append({"truth": truth, "history": history, **kw})
        return real(draws, truth, history, **kw)

    monkeypatch.setattr(run_eval, "score_origin", spy)
    return calls


def test_a_perfect_run_scores_level_one_for_every_origin_step_and_type(tmp_path):
    run, truth = _make_run(tmp_path)
    run_eval.main(str(run), str(truth), str(tmp_path / "out"))
    rows = pd.read_csv(tmp_path / "out" / "rows.csv")
    assert len(rows) == 2 * 36 * 3
    assert set(rows["origin"]) == {11, 12}  # last known month minus 121
    for t in run_eval.TARGETS:  # each type read from its own truth column
        assert np.allclose(rows[rows.target == t]["world_ratio"], 1.0), t


def test_the_history_window_is_the_12_months_up_to_the_last_known_month(tmp_path, monkeypatch):
    calls = _capture(monkeypatch)
    run, truth = _make_run(tmp_path, n_origins=1)
    run_eval.main(str(run), str(truth), str(tmp_path / "out"))
    _, tv = _truth_values()
    for call in calls:
        t = call["target"]
        expected = np.array([[tv[t][c][m - 121] for c in CELLS] for m in range(121, 133)])
        np.testing.assert_array_equal(call["history"], expected)
        fc = np.array([[tv[t][c][m - 121] for c in CELLS] for m in range(133, 169)])
        np.testing.assert_array_equal(call["truth"], fc)


def test_the_body_mean_is_read_at_each_cell_s_flipped_grid_position_and_type(
    tmp_path, monkeypatch
):
    calls = _capture(monkeypatch)
    run, truth = _make_run(tmp_path, n_origins=1, body=True)
    run_eval.main(str(run), str(truth), str(tmp_path / "out"))
    for k, call in enumerate(calls):
        for j, c in enumerate(CELLS):
            row, col = GRID[c]
            h, w = 359 - (row - 1), col - 1
            assert call["gate_prob"][0, j] == h * 1000 + w + 1e6 * k
            assert call["gated_body_mean"][0, j] == call["gate_prob"][0, j]


def test_a_body_file_for_another_origin_stops_the_run(tmp_path):
    run, truth = _make_run(tmp_path, n_origins=1, body=True, body_origin_shift=1)
    with pytest.raises(ValueError, match="holds origin"):
        run_eval.main(str(run), str(truth), str(tmp_path / "out"))


def test_the_report_shows_the_median_and_range_over_origins(tmp_path):
    run, truth = _make_run(tmp_path, n_origins=3, scales=[1.0, 1.0, 4.0])
    run_eval.main(str(run), str(truth), str(tmp_path / "out"))
    report = (tmp_path / "out" / "REPORT.md").read_text()
    assert "| 36 | 1 [1, 4]" in report  # world_ratio column: median 1, not the mean 2


def test_a_scaled_run_shows_the_scale(tmp_path):
    run, truth = _make_run(tmp_path, scales=[0.5, 0.5])
    run_eval.main(str(run), str(truth), str(tmp_path / "out"))
    assert np.allclose(pd.read_csv(tmp_path / "out" / "rows.csv")["world_ratio"], 0.5)


def test_a_forecast_cell_missing_from_the_truth_stops_the_run(tmp_path):
    run, truth = _make_run(tmp_path)
    df = pd.read_parquet(truth).drop(index=104, level="priogrid_id")
    df.to_parquet(truth)
    with pytest.raises(ValueError, match="no recorded value"):
        run_eval.main(str(run), str(truth), str(tmp_path / "out"))


def test_a_history_month_missing_from_the_truth_stops_the_run(tmp_path):
    run, truth = _make_run(tmp_path)
    pd.read_parquet(truth).drop(index=125, level="month_id").to_parquet(truth)
    with pytest.raises(ValueError, match="history months missing"):
        run_eval.main(str(run), str(truth), str(tmp_path / "out"))


def test_a_forecast_month_missing_from_the_truth_stops_the_run(tmp_path):
    run, truth = _make_run(tmp_path)
    pd.read_parquet(truth).drop(index=140, level="month_id").to_parquet(truth)
    with pytest.raises(ValueError, match="forecast months missing"):
        run_eval.main(str(run), str(truth), str(tmp_path / "out"))


def test_a_missing_recorded_value_stops_the_run(tmp_path):
    run, truth = _make_run(tmp_path)
    df = pd.read_parquet(truth)
    df.loc[(140, 102), "lr_ns_best"] = np.nan
    df.to_parquet(truth)
    with pytest.raises(ValueError, match="recorded values missing"):
        run_eval.main(str(run), str(truth), str(tmp_path / "out"))


def test_a_draws_file_with_a_missing_month_cell_pair_stops_the_run(tmp_path):
    run, truth = _make_run(tmp_path, corrupt_pairs=True)
    with pytest.raises(ValueError, match="pairs are missing"):
        run_eval.main(str(run), str(truth), str(tmp_path / "out"))
