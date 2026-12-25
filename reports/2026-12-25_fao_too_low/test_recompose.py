"""recompose.py on small made-up runs with known answers."""

import json

import numpy as np
import pandas as pd
import pytest

import recompose
from compose2 import DRAWS

CELLS, MONTHS, LAST = 3000, 3, 499
IDS = np.arange(CELLS) * 2 + 1000


def make(
    tmp_path,
    body="nb",
    cell_major=True,
    logit=-3.0,
    log_mu=-1.0,
    log_theta=-0.5,
    plant=None,
    active=120,
):
    """A record, the recorded deaths and the run's own (empty) draws. `plant`: (cell, month) made certain and large."""
    rng = np.random.default_rng(1)
    record, draws = tmp_path / "record", tmp_path / "draws"
    record.mkdir(parents=True)
    np.savez(record / "cells.npz", priogrid_id=IDS)
    (record / "model.json").write_text(json.dumps({"body": body}))
    for t in range(DRAWS):
        shape = (MONTHS, 3, CELLS)
        z = logit + rng.normal(0, 1.5, shape)
        mu = log_mu + rng.normal(0, 1, shape)
        if plant:
            z[plant[1], :, plant[0]], mu[plant[1], :, plant[0]] = 12.0, np.log(500.0)
        th = np.full(shape, log_theta)
        parts = (
            {"log_mu": mu, "log_theta": th}
            if body == "nb"
            else {
                "logit_w": np.zeros(shape),
                "log_mu1": mu,
                "log_theta1": th,
                "log_mu2": mu - 2,
                "log_theta2": th,
            }
        )
        np.savez(
            record / f"origin5_t{t}.npz",
            logit_gate=z.astype(np.float16),
            **{n: a.astype(np.float16) for n, a in parts.items()},
        )
    months = np.arange(LAST - 40, LAST + 1)
    frame = pd.DataFrame(
        {"month_id": np.repeat(months, CELLS), "priogrid_id": np.tile(IDS, len(months))}
    )
    for k, name in enumerate(recompose.TARGETS):  # `active` + 10k cells with deaths every month
        frame[name] = np.tile((np.arange(CELLS) < active + 10 * k) * 3.0, len(months))
    deaths = tmp_path / "deaths.parquet"
    frame.to_parquet(deaths)
    time, unit = np.arange(LAST + 1, LAST + 1 + MONTHS), IDS
    for name in recompose.TARGETS:
        folder = draws / "origin_0" / name
        folder.mkdir(parents=True)
        if cell_major:
            np.savez(
                folder / "identifiers.npz", time=np.tile(time, CELLS), unit=np.repeat(unit, MONTHS)
            )
        else:
            np.savez(
                folder / "identifiers.npz", time=np.repeat(time, CELLS), unit=np.tile(unit, MONTHS)
            )
        np.save(folder / "y_pred.npy", np.zeros((CELLS * MONTHS, DRAWS), np.float32))
    return record, deaths, draws


def run(tmp_path, *a, **k):
    record, deaths, draws = make(tmp_path, **k)
    recompose.main(record, deaths, draws, tmp_path / "out", *a)
    return tmp_path / "out"


def cube(out, target, cell_major=True):
    y = np.load(out / "origin_0" / target / "y_pred.npy")
    return (
        y.reshape(CELLS, MONTHS, DRAWS)
        if cell_major
        else y.reshape(MONTHS, CELLS, DRAWS).transpose(1, 0, 2)
    )


@pytest.mark.parametrize("body", ["nb", "mixture_nb"])
def test_layout_counts_and_the_number_of_cells(tmp_path, body):
    out = run(tmp_path, body=body)
    for k, target in enumerate(recompose.TARGETS):
        old = tmp_path / "draws" / "origin_0" / target
        new = out / "origin_0" / target
        assert (new / "identifiers.npz").read_bytes() == (old / "identifiers.npz").read_bytes()
        y = np.load(new / "y_pred.npy")
        assert y.shape == (CELLS * MONTHS, DRAWS) and y.dtype == np.float32
        assert (y >= 0).all() and (y == np.round(y)).all()
        cells = (cube(out, target) > 0).sum(0)  # [month, draw]
        wanted = 120 + 10 * k
        assert abs(cells.mean() - wanted) < 4 * np.sqrt(wanted / cells.size), (
            target,
            cells.mean(),
        )
    s = pd.read_csv(out / "summary.csv")
    assert len(s) == 3 * MONTHS
    assert np.allclose(s.cells_expected, s.cells_last_12) and (s.cells_before_p50 == 0).all()
    assert set(s.loc[s.type == "ns", "cells_last_12"]) == {130.0}
    assert (s.deaths_last_12 == 3 * s.cells_last_12).all()


@pytest.mark.parametrize("body", ["nb", "mixture_nb"])
def test_the_deaths_are_the_bodys(tmp_path, body):
    """Where mu > p' the mean of a draw is the body's mean; the drawn world total must agree with it."""
    out = run(tmp_path, body=body, log_mu=1.0, logit=-4.0)
    s = pd.read_csv(out / "summary.csv")
    y = cube(out, "lr_sb_best").sum(0)  # [month, draw]
    expected = s[s.type == "sb"].deaths_expected.to_numpy()
    assert np.allclose(y.mean(1), expected, rtol=0.25), (y.mean(1), expected)
    record = recompose.Record(tmp_path / "record")
    record.kind = body
    saved = record.load(5)
    mu = record.body(saved, 0, 0).mean().mean(0).sum()
    assert abs(expected[0] / mu - 1) < 0.02  # few cells have mu < p' here


@pytest.mark.parametrize("cell_major", [True, False])
def test_a_planted_cell_and_month_lands_in_its_own_row(tmp_path, cell_major):
    out = run(tmp_path, cell_major=cell_major, plant=(1234, 1))
    for target in recompose.TARGETS:
        y = cube(out, target, cell_major)
        assert (y[1234, 1] > 0).all() and np.median(y[1234, 1]) > 50
        assert np.median(y[1234, 0]) < 50 and np.median(y[1233, 1]) < 50
        assert np.unravel_index(np.median(y, 2).argmax(), y.shape[:2]) == (1234, 1)


def test_the_seed_decides_the_draws(tmp_path):
    a = run(tmp_path / "a")
    b = run(tmp_path / "b")
    c = run(tmp_path / "c", "36", "7")
    read = lambda o: np.load(o / "origin_0" / "lr_os_best" / "y_pred.npy")  # noqa: E731
    assert np.array_equal(read(a), read(b)) and not np.array_equal(read(a), read(c))


def test_the_base_months_change_the_number_of_cells(tmp_path):
    record, deaths, draws = make(tmp_path)
    frame = pd.read_parquet(deaths)
    frame.loc[frame.month_id > LAST - 12, "lr_sb_best"] = (frame.priogrid_id < 1000 + 2 * 60) * 3.0
    frame.to_parquet(deaths)
    recompose.main(record, deaths, draws, tmp_path / "o36")
    recompose.main(record, deaths, draws, tmp_path / "o12", "12")
    sb = lambda o: pd.read_csv(o / "summary.csv").query("type == 'sb'").cells_expected.iloc[0]  # noqa: E731
    assert np.isclose(sb(tmp_path / "o12"), 60) and np.isclose(
        sb(tmp_path / "o36"), (24 * 120 + 12 * 60) / 36
    )


def test_refusals(tmp_path):
    record, deaths, draws = make(tmp_path)
    out = tmp_path / "out"
    ids = draws / "origin_0" / "lr_ns_best" / "identifiers.npz"
    kept = dict(np.load(ids))
    np.savez(ids, time=kept["time"], unit=np.where(kept["unit"] == IDS[5], 7, kept["unit"]))
    with pytest.raises(ValueError, match="a cell that the record does not have"):
        recompose.main(record, deaths, draws, out)
    np.savez(ids, time=kept["time"], unit=np.where(kept["unit"] == IDS[5], IDS[6], kept["unit"]))
    with pytest.raises(ValueError, match="missing or double"):
        recompose.main(record, deaths, draws, out)
    np.savez(ids, time=kept["time"] + 1, unit=kept["unit"])
    with pytest.raises(ValueError, match="same rows"):
        recompose.main(record, deaths, draws, out)
    np.savez(ids, **kept)
    with pytest.raises(ValueError, match="at least 12"):
        recompose.main(record, deaths, draws, out, "6")
    (record / "origin5_t3.npz").rename(tmp_path / "gone.npz")
    with pytest.raises(ValueError, match="expected 16 trajectories"):
        recompose.main(record, deaths, draws, out)
    (tmp_path / "gone.npz").rename(record / "origin5_t3.npz")
    frame = pd.read_parquet(deaths)
    frame[frame.month_id < LAST].to_parquet(tmp_path / "short.parquet")
    with pytest.raises(ValueError, match="end before"):
        recompose.main(record, tmp_path / "short.parquet", draws, out)
    frame[frame.month_id > LAST - 20].to_parquet(tmp_path / "late.parquet")
    with pytest.raises(ValueError, match="without recorded deaths"):
        recompose.main(record, tmp_path / "late.parquet", draws, out)
    (record / "model.json").write_text(json.dumps({"body": "lognormal"}))
    with pytest.raises(ValueError, match="unknown body"):
        recompose.main(record, deaths, draws, out)
    (record / "model.json").write_text(json.dumps({"body": "nb"}))
    recompose.main(record, deaths, draws, out)
    with pytest.raises(ValueError, match="not empty"):
        recompose.main(record, deaths, draws, out)
