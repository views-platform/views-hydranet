"""The scoring script on a small made-up run in the real file layout."""

import io
import json
import subprocess
import tarfile

import numpy as np
import pandas as pd
import pytest
import score_run as sr

FIRST, MONTHS, CELLS, S = 457, 3, np.arange(1001, 1301), 16


def _bytes(save, *args, **kw):
    b = io.BytesIO()
    save(b, *args, **kw)
    return b.getvalue()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Two origins. The forecast is the record itself in every draw; the gate says where it is."""
    tmp = tmp_path_factory.mktemp("run")
    rng = np.random.default_rng(0)
    months = np.arange(FIRST - 60, FIRST + MONTHS + 2)
    busy = rng.random(len(CELLS)) < 0.3
    deaths = np.where(
        busy & (rng.random((3, len(months), len(CELLS))) < 0.6),
        rng.geometric(0.1, (3, len(months), len(CELLS))),
        0,
    )
    table = pd.DataFrame(
        {
            "month_id": np.repeat(months, len(CELLS)),
            "priogrid_id": np.tile(CELLS, len(months)),
            **{t: deaths[k].ravel() for k, t in enumerate(sr.TARGETS)},
        }
    ).sample(frac=1, random_state=0)
    table.to_parquet(tmp / "deaths.parquet", row_group_size=5000, index=False)
    record, stage = tmp / "record", tmp / "stage"
    record.mkdir()
    np.savez(record / "cells.npz", priogrid_id=CELLS)
    for i in (1, 0):
        last = FIRST - 1 + i
        ahead = np.arange(last + 1, last + 1 + MONTHS)
        y = deaths[:, ahead - months[0]]
        for k, target in enumerate(sr.TARGETS):
            folder = stage / "predictions_x" / f"origin_{i}" / target
            folder.mkdir(parents=True)
            unit, time = np.repeat(CELLS, MONTHS), np.tile(ahead, len(CELLS))
            (folder / "identifiers.npz").write_bytes(_bytes(np.savez, unit=unit, time=time))
            values = np.repeat(y[k].T.reshape(-1, 1), S, axis=1).astype(np.float32)
            (folder / "y_pred.npy").write_bytes(_bytes(np.save, values))
        for t in range(S):
            logit = np.where(y > 0, 6.0, -6.0).transpose(1, 0, 2).astype(np.float16)
            np.savez(record / f"origin{last - 121}_t{t}.npz", logit_gate=logit)
    with tarfile.open(tmp / "draws.tar", "w") as archive:
        archive.add(stage / "predictions_x", arcname="predictions_x")
    subprocess.run(["zstd", "-q", str(tmp / "draws.tar")], check=True)
    args = [str(tmp / "draws.tar.zst"), str(tmp / "deaths.parquet"), str(record), FIRST]
    sr.main(*args, str(tmp / "out"))
    return tmp, args, months, deaths


def test_a_perfect_forecast_scores_perfectly_for_every_type_origin_and_month(run):
    rows = pd.read_csv(run[0] / "out" / "rows.csv")
    assert rows.groupby("arm").size().to_dict() == dict.fromkeys(rows.arm.unique(), 3 * 2 * MONTHS)
    model = rows[rows.arm == "model"]
    for name in ("any", "p50", "p80", "p95"):
        found = model[model[f"n_{name}"] > 0]  # no such event in a month: AP is not defined
        assert len(found) > 12 and np.allclose(found[f"ap_{name}"], 1)
        assert np.allclose(found[f"apc_{name}"], 1)
        assert np.allclose(model[f"crps_{name}"], 0)
    assert np.allclose(model.activation_ratio, 1) and np.allclose(model.size_ratio, 1)
    gate = rows[rows.arm == "gate"]
    assert np.allclose(gate.ap_any, 1) and np.allclose(gate.activation_ratio, 1, atol=0.05)
    others = rows[~rows.arm.isin(["model", "gate"])]
    assert (others.ap_any < 0.8).all() and (others.crps_any > 0).all()


def test_levels_use_only_the_48_months_before_the_test_period(run):
    tmp, _, months, deaths = run
    saved = json.loads((tmp / "out" / "levels.json").read_text())
    before = (months >= FIRST - 48) & (months < FIRST)
    for k, target in enumerate(sr.TARGETS):
        events = deaths[k][before]
        assert saved[target]["p80"] == np.percentile(events[events > 0], 80)


def test_references_know_only_the_past():
    history = np.arange(36.0)[:, None] + np.array([[0, 100]])
    made = sr.references(history, 4, 5000, np.random.default_rng(0))
    assert (made["persistence"][:, 0] == 35).all() and (made["persistence"][:, 1] == 135).all()
    assert np.allclose(made["mean_12_months"][:, 0], 29.5)
    drawn = made["conflictology"]
    assert set(np.unique(drawn[:, 0])) == set(range(36))
    assert set(np.unique(drawn[:, 1])) == set(range(100, 136))


def test_a_missing_month_or_an_early_forecast_stops_the_run(run, tmp_path):
    _, args, *_ = run
    with pytest.raises(ValueError, match="before 458"):
        sr.main(*args[:3], FIRST + 1, str(tmp_path / "a"))
    table = pd.read_parquet(args[1])
    table[table.month_id < FIRST + MONTHS].to_parquet(tmp_path / "short.parquet")
    with pytest.raises(ValueError, match="without recorded deaths"):
        sr.main(args[0], str(tmp_path / "short.parquet"), args[2], FIRST, str(tmp_path / "b"))


def test_one_lucky_large_draw_does_not_lead_the_ranking_by_chance():
    draws = np.zeros((40, S))
    draws[0, 0] = 5000.0  # a quiet cell
    draws[1:11, :12] = 3.0  # cells with a real chance
    y = np.zeros(40)
    y[1:11] = 3
    row = sr.score_month(draws, y, {"any": 1.0}, np.random.default_rng(0))
    assert row["apc_any"] == pytest.approx(1) and row["ap_any"] < 0.9
