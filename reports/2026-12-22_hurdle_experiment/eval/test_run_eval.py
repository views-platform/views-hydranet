"""The runner against a tiny made-up run folder in the real archive layout (story F3, #842)."""

import io
import subprocess
import tarfile

import numpy as np
import pandas as pd
import pytest
import run_eval

CELLS = np.array([101, 102, 103, 104])
GRID = {101: (1, 1), 102: (1, 2), 103: (2, 1), 104: (2, 2)}  # (row, col)


def _npy(a):
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


def _npz(**kw):
    b = io.BytesIO()
    np.savez(b, **kw)
    return b.getvalue()


def _make_run(tmp_path, origins=(0, 1), scale=1.0, missing_cell=False):
    months_all = np.arange(121, 121 + max(origins) + 12 + 40)
    truth_rows = []
    rng = np.random.default_rng(0)
    truth = {c: rng.poisson(3.0, size=len(months_all)).astype(float) for c in CELLS}
    for i, m in enumerate(months_all):
        for c in CELLS:
            r, col = GRID[c]
            truth_rows.append((m, c, truth[c][i], 0.0, 0.0, r, col))
    df = pd.DataFrame(
        truth_rows,
        columns=[
            "month_id",
            "priogrid_id",
            "lr_sb_best",
            "lr_ns_best",
            "lr_os_best",
            "row",
            "col",
        ],
    ).set_index(["month_id", "priogrid_id"])
    if missing_cell:
        df = df.drop(index=104, level="priogrid_id")
    truth_path = tmp_path / "truth.parquet"
    df.to_parquet(truth_path)

    run = tmp_path / "run"
    (run / "draws").mkdir(parents=True)
    prefix = "predictions_calibration_20990101_000000"
    staging = tmp_path / "stage"
    for k in origins:
        last_known = 121 + 11 + k  # leaves 12 months of history in the truth file
        months = np.arange(last_known + 1, last_known + 37)
        for t in run_eval.TARGETS:
            # cell-major rows, as the real archive has them
            unit = np.repeat(CELLS, len(months)).astype(np.int32)
            time = np.tile(months, len(CELLS)).astype(np.int32)
            vals = np.array(
                [truth[c][m - 121] if t == "lr_sb_best" else 0.0 for c, m in zip(unit, time)]
            )
            y = np.repeat((vals * scale)[:, None], 4, axis=1).astype(np.float32)
            d = staging / prefix / f"origin_{k}" / t
            d.mkdir(parents=True, exist_ok=True)
            (d / "identifiers.npz").write_bytes(_npz(time=time, unit=unit))
            (d / "y_pred.npy").write_bytes(_npy(y))
    tar = run / "draws" / f"{prefix}_lr.tar"
    with tarfile.open(tar, "w") as tf:
        tf.add(staging / prefix, arcname=prefix)
    subprocess.run(["zstd", "-q", "--rm", str(tar)], check=True)
    return run, truth_path


def test_a_perfect_run_scores_level_one_for_every_origin_step_and_type(tmp_path):
    run, truth = _make_run(tmp_path)
    run_eval.main(str(run), str(truth), str(tmp_path / "out"))
    rows = pd.read_csv(tmp_path / "out" / "rows.csv")
    assert len(rows) == 2 * 36 * 3
    assert set(rows["origin"]) == {11, 12}  # last known month minus 121
    sb = rows[rows.target == "lr_sb_best"]
    assert np.allclose(sb["world_ratio"], 1.0)
    assert (tmp_path / "out" / "REPORT.md").read_text().count("| 36 |") >= 3


def test_a_scaled_run_shows_the_scale(tmp_path):
    run, truth = _make_run(tmp_path, scale=0.5)
    run_eval.main(str(run), str(truth), str(tmp_path / "out"))
    sb = pd.read_csv(tmp_path / "out" / "rows.csv").query("target == 'lr_sb_best'")
    assert np.allclose(sb["world_ratio"], 0.5)


def test_a_forecast_cell_missing_from_the_truth_stops_the_run(tmp_path):
    run, truth = _make_run(tmp_path, missing_cell=True)
    with pytest.raises(ValueError, match="no recorded value"):
        run_eval.main(str(run), str(truth), str(tmp_path / "out"))


def test_a_history_month_missing_from_the_truth_stops_the_run(tmp_path):
    run, truth = _make_run(tmp_path)
    df = pd.read_parquet(truth)
    df = df.drop(index=125, level="month_id")  # inside the 12 months before origin 11
    df.to_parquet(truth)
    with pytest.raises(ValueError, match="history months missing"):
        run_eval.main(str(run), str(truth), str(tmp_path / "out"))
