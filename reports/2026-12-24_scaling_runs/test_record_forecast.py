"""The recorder on a small made-up forecast (#847).

Run: conda run --no-capture-output -n views-hydranet-env python -m pytest -q \
     reports/2026-12-24_scaling_runs/test_record_forecast.py
"""

import numpy as np
import pandas as pd
import pytest
from record_forecast import TYPES, Recorder, check, land_cells

MONTHS, PASSES, PER_PASS, ORIGINS = 3, 2, 2, (335, 336)
CELLS = {101: (1, 1), 102: (1, 7), 103: (5, 2), 104: (300, 650), 105: (301, 650)}  # row, col


@pytest.fixture
def run(tmp_path):
    """A recorded forecast and its draws, made as the package makes them."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        [(m, c, *rc) for m in (1, 2) for c, rc in CELLS.items()],
        columns=["month_id", "priogrid_id", "row", "col"],
    ).sample(frac=1, random_state=1)
    data.set_index(["month_id", "priogrid_id"]).to_parquet(tmp_path / "d.parquet")
    ids, h, w = land_cells(tmp_path / "d.parquet")
    record, draws = tmp_path / "record", tmp_path / "draws"
    recorder = Recorder(record, h, w, MONTHS, PER_PASS)
    record.mkdir()
    np.savez(record / "cells.npz", priogrid_id=ids, h=h, w=w)
    said = {}
    for i, origin in enumerate(ORIGINS):
        y = np.zeros((3, MONTHS, len(ids), PASSES * PER_PASS), np.float32)
        for p in range(PASSES):
            for k in range(PER_PASS):
                for m in range(1, MONTHS + 1):
                    reg = rng.gamma(1, 2, (1, 6, 360, 720)).astype(np.float32) + 1e-6
                    gate = rng.uniform(0.01, 0.6, (1, 3, 360, 720)).astype(np.float32)
                    where = f"forecast, origin {origin}, pass {p}, trajectory {k}, month {m}"
                    recorder.add(where, reg, gate)
                    column = p * PER_PASS + k
                    said[origin, column, m] = reg[0][:, h, w], gate[0][:, h, w]
                    y[:, m - 1, :, column] = np.where(gate[0][:, h, w] >= 0.2, 5, 0)
        for v, target in enumerate(TYPES):
            folder = draws / f"origin_{i}" / target
            folder.mkdir(parents=True)
            unit, month = (
                np.repeat(ids, MONTHS),
                np.tile(np.arange(MONTHS) + origin + 122, len(ids)),
            )
            np.savez(folder / "identifiers.npz", unit=unit, time=month)
            np.save(folder / "y_pred.npy", y[v].transpose(1, 0, 2).reshape(-1, y.shape[-1]))
    return record, draws, said, recorder


def test_every_number_is_saved_at_its_own_draw_month_type_and_cell(run):
    record, _, said, _ = run
    for (origin, column, m), (reg, gate) in said.items():
        f = np.load(record / f"origin{origin}_t{column}.npz")
        np.testing.assert_allclose(
            1 / (1 + np.exp(-f["logit_gate"][m - 1].astype(float))), gate, rtol=5e-3
        )
        np.testing.assert_allclose(np.exp(f["log_mu"][m - 1].astype(float)), reg[0::2], rtol=1e-2)
        np.testing.assert_allclose(
            np.exp(f["log_theta"][m - 1].astype(float)), reg[1::2], rtol=1e-2
        )


def test_grid_rows_count_from_the_north(run):
    record, *_ = run
    cells = np.load(record / "cells.npz")
    assert cells["priogrid_id"].tolist() == list(CELLS)
    assert cells["h"].tolist() == [359, 359, 355, 60, 59]
    assert cells["w"].tolist() == [0, 6, 1, 649, 649]


def test_the_check_passes_on_a_true_record(run, capsys):
    check(*map(str, run[:2]))
    assert "CHECK PASSED: 2 origins, 3 months, 4 draws" in capsys.readouterr().out


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_the_check_fails_when_months_types_or_cells_are_shifted(run, axis):
    record, draws, *_ = run
    for path in record.glob("origin*_t*.npz"):
        f = dict(np.load(path))
        f["logit_gate"] = np.roll(f["logit_gate"], 1, axis=axis)
        np.savez(path, **f)
    with pytest.raises(SystemExit, match="FAIL"):
        check(str(record), str(draws))


def test_the_check_fails_when_draws_are_swapped_or_an_origin_is_missing(run):
    record, draws, *_ = run
    a, b = record / "origin335_t0.npz", record / "origin335_t1.npz"
    a.rename(record / "x.npz"), b.rename(a), (record / "x.npz").rename(b)
    with pytest.raises(SystemExit, match="FAIL"):
        check(str(record), str(draws))
    for path in record.glob("origin336_*"):
        path.unlink()
    with pytest.raises(SystemExit, match="1 recorded origins, 2 forecast"):
        check(str(record), str(draws))


def test_a_wrong_order_or_an_unknown_label_stops_the_run(run):
    recorder = run[3]
    reg, gate = np.ones((1, 6, 360, 720)), np.full((1, 3, 360, 720), 0.5)
    recorder.add("forecast, origin 1, pass 0, trajectory 0, month 1", reg, gate)
    with pytest.raises(RuntimeError, match="arrived inside"):
        recorder.add("forecast, origin 1, pass 0, trajectory 1, month 2", reg, gate)
    with pytest.raises(RuntimeError, match="ended before"):
        recorder.add("forecast, origin 2, pass 0, trajectory 0, month 1", reg, gate)
    with pytest.raises(RuntimeError, match="unknown forecast label"):
        recorder.add("something else", reg, gate)
