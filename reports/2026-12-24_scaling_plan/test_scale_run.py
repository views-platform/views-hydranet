"""The fitting and scoring script on a small made-up run."""

import json

import numpy as np
import pandas as pd
import pytest
import scale_run as sr
import scaling
from score_run import TARGETS, Recorded

FIRST, MONTHS, CELLS = 457, 4, np.arange(1, 1501)
TRUE = {"gate": (-1.0, 0.3), "body": (0.7, 0.2, 0.0)}  # of every type and month


def _make(tmp, seed=0, first=FIRST, origins=6):
    rng = np.random.default_rng(seed)
    months = np.arange(first - 60, first + origins + MONTHS)
    n = len(CELLS)
    z, m = rng.normal(-1.5, 1.5, (3, n)), rng.normal(1.0, 1.0, (3, n))
    chance = scaling.scaled_gate(z, np.array(TRUE["gate"]), 0.0)
    mu, theta = scaling.scaled_body(m, np.full((3, n), -0.5), np.array(TRUE["body"]), 1.0)
    shape = (len(months), 3, n)
    size = scaling.sizes_at(
        rng.random(shape), np.broadcast_to(mu, shape), np.broadcast_to(theta, shape)
    )
    deaths = np.where(rng.random(shape) < chance, size, 0)
    pd.DataFrame(
        {
            "month_id": np.repeat(months, n),
            "priogrid_id": np.tile(CELLS, len(months)),
            **{t: deaths[:, k].ravel() for k, t in enumerate(TARGETS)},
        }
    ).to_parquet(tmp / "deaths.parquet", index=False)
    record = tmp / "record"
    record.mkdir()
    np.savez(record / "cells.npz", priogrid_id=CELLS)
    said = {"logit_gate": z, "log_mu": m, "log_theta": np.full((3, n), -0.5)}
    said = {
        name: np.broadcast_to(v, (MONTHS, 3, n)).astype(np.float16) for name, v in said.items()
    }
    for o in range(first - 122, first - 122 + origins):
        for t in range(sr.DRAWS):
            np.savez(record / f"origin{o}_t{t}.npz", **said)
    return tmp


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return _make(tmp_path_factory.mktemp("a"))


def _pairs(path):
    return sr.Pairs(
        sr.Run(str(path / "record")), Recorded(str(path / "deaths.parquet"), FIRST - 48)
    )


def test_the_known_scaling_is_found(world):
    fit = _pairs(world).fit(0, 10_000)
    z = np.linspace(-4, 2, 20)
    for h in range(MONTHS):
        found = scaling.scaled_gate(z, np.array(fit["gate"][h]), fit["centres"][0])
        assert np.abs(found - scaling.scaled_gate(z, np.array(TRUE["gate"]), 0.0)).max() < 0.05
        mu, _ = scaling.scaled_body(z, z, np.array(fit["body"][h]), fit["centres"][1])
        true, _ = scaling.scaled_body(z, z, np.array(TRUE["body"]), 1.0)
        assert np.abs(np.log(mu / true)).max() < 0.5


@pytest.mark.parametrize("known_to", [459, 460, 462])
def test_no_outcome_after_the_known_month_reaches_a_fit(world, tmp_path, known_to):
    table = pd.read_parquet(world / "deaths.parquet")
    late = table.month_id > known_to
    table.loc[late, list(TARGETS)] = 7.0 + table.loc[late, list(TARGETS)]
    table.to_parquet(tmp_path / "deaths.parquet", index=False)
    (tmp_path / "record").symlink_to(world / "record")
    one, two = _pairs(world).fit(1, known_to), _pairs(tmp_path).fit(1, known_to)
    assert one == two
    assert one != _pairs(world).fit(1, known_to - 1)


def test_a_month_without_its_own_pairs_takes_the_average(world):
    fit = _pairs(world).fit(0, 460)  # month 4 would need outcomes of 460 from three origins
    assert fit["own"]["gate"][3] is None and fit["own"]["gate"][0] is not None
    assert np.abs(np.array(fit["gate"][3]) - fit["gate"][0]).max() < 0.5
    assert np.array(fit["gate"][3])[0] < -0.4


def test_check_freeze_and_apply(world, tmp_path):
    new = tmp_path / "b"
    new.mkdir()
    _make(new, seed=0, first=FIRST + 48)
    run, deaths = str(world / "record"), str(world / "deaths.parquet")
    sr.main("check", run, deaths, str(FIRST), str(tmp_path / "check"))
    rows = pd.read_csv(tmp_path / "check" / "scaled_rows.csv")
    assert sorted(rows.origin.unique()) == [338, 339, 340]
    assert rows.groupby("arm").size().to_dict() == dict.fromkeys(rows.arm.unique(), 3 * 3 * MONTHS)
    sr.main("freeze", run, deaths, str(FIRST), str(tmp_path / "fits.json"))
    sr.main(
        "apply",
        str(new / "record"),
        str(new / "deaths.parquet"),
        str(FIRST + 48),
        str(tmp_path / "out"),
        str(tmp_path / "fits.json"),
    )
    rows = pd.read_csv(tmp_path / "out" / "scaled_rows.csv").groupby("arm").mean(numeric_only=True)
    assert (
        abs(rows.activation_ratio["scaled"] - 1)
        < 0.08
        < abs(rows.activation_ratio["recomposed"] - 1)
    )
    for level in ("any", "p50", "p80"):
        assert rows[f"crps_{level}"]["scaled"] < rows[f"crps_{level}"]["recomposed"]
    assert rows.ap_any["gate"] == pytest.approx(rows.ap_any["gate_after_scaling"], abs=1e-12)
    assert rows.mcb_any["gate_after_scaling"] < 0.2 * rows.mcb_any["gate"]


def test_fits_that_know_the_future_are_refused(world, tmp_path):
    run, deaths = str(world / "record"), str(world / "deaths.parquet")
    sr.main("freeze", run, deaths, str(FIRST), str(tmp_path / "fits.json"))
    assert json.loads((tmp_path / "fits.json").read_text())[TARGETS[0]]["known_to"] == 465
    with pytest.raises(ValueError, match="the fit knows month 465"):
        sr.main(
            "apply", run, deaths, str(FIRST), str(tmp_path / "out"), str(tmp_path / "fits.json")
        )
