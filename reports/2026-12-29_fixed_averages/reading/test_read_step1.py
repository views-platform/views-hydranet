"""Known answers for read_step1.py, on tiny reader folders written here."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import read_step1 as rs

TYPES = ["lr_sb_best", "lr_ns_best", "lr_os_best"]
N = 60
TEST, TRAINING = [20, 21, 22], [10, 11, 12, 13]
MONTHS = TRAINING + TEST
SPAN = ["--test", "20-22", "--training", "10-13", "--resamples", "300"]


@pytest.fixture(scope="module")
def deaths():
    """[month 10..23, type, cell]: cells 0-19 have 500 deaths, 20-39 have 5000, 40-49 have 5, the
    rest none; in every type and month."""
    x = np.zeros((14, 3, N))
    x[:, :, :20], x[:, :, 20:40], x[:, :, 40:50] = 500, 5000, 5
    return x


@pytest.fixture
def parquet(tmp_path, deaths):
    def make(x=deaths):
        month, cell = np.meshgrid(np.arange(10, 24), np.arange(1, N + 1), indexing="ij")
        frame = pd.DataFrame({"month_id": month.ravel(), "priogrid_id": cell.ravel()})
        for k, name in enumerate(TYPES):
            frame[name] = x[:, k].ravel()
        path = tmp_path / "deaths.parquet"
        frame.to_parquet(path)
        return path

    return make


def folder(path, z, body="mse_identity_point", months=MONTHS, ids=None):
    """`z` [start month, type, cell]; two passes that average to it."""
    path.mkdir()
    ids = np.arange(1, N + 1) if ids is None else ids
    np.savez(path / "cells.npz", priogrid_id=ids, h=np.arange(N), w=np.arange(N))
    model = {"body": "point", "body_setting": body, "normalisation": "batch", "types": TYPES,
             "arrays": ["logit_gate", "z"], "passes": 2, "cells": N,
             "last_known_months": months, "origins": [m - 1 for m in months]}  # fmt: skip
    (path / "model.json").write_text(json.dumps(model))
    for i, m in enumerate(months):
        two = np.stack([z[i] - 0.3, z[i] + 0.3]).astype(np.float32)
        np.savez(path / f"month1_origin{m - 1}.npz", z=two, logit_gate=np.zeros_like(two),
                 origin=m - 1, last_known_month=m)  # fmt: skip
    return path


def right(deaths):
    """The outcome itself, for every start month."""
    return np.stack([np.log1p(deaths[m + 1 - 10]) for m in MONTHS])


def run(tmp_path, path, more=(), extra=(), bodies=None, **arms):
    given = [
        f"{n}={folder(tmp_path / n, z, (bodies or {}).get(n, 'mse_identity_point'))}"
        for n, z in arms.items()
    ]
    return rs.main([str(path), str(tmp_path / "out"), *given, *more, *SPAN, *extra])


def six(b, f, x):
    return {"B42": b, "B43": b, "F42": f, "F43": f, "X42": x, "X43": x}


def report(tmp_path):
    return (tmp_path / "out" / "REPORT.txt").read_text()


def test_half_a_unit_everywhere_is_larger_with_c_one_half(tmp_path, parquet, deaths):
    z = right(deaths)
    verdicts, found = run(tmp_path, parquet(), **six(z - 0.5, z, z))
    c = found["C", "F42", "test", "sb", "1000+"]
    assert c["value"] == pytest.approx(0.5, abs=1e-5) and (c["n"], c["cells"]) == (60, 20)
    assert verdicts == ["supported", "supported"]
    assert "H-BN over the two classes: supported" in report(tmp_path)


def test_a_tenth_with_small_noise_is_no_difference_and_refutes(tmp_path, parquet, deaths):
    z = right(deaths)
    noise = np.random.default_rng(0).normal(0, 0.05, z.shape)
    verdicts, _ = run(tmp_path, parquet(), **six(z, z + 0.1 + noise, z + noise))
    assert verdicts == ["refuted", "refuted"]


def test_smaller_estimates_without_it_refute_and_say_it_helps(tmp_path, parquet, deaths):
    z = right(deaths)
    assert run(tmp_path, parquet(), **six(z, z - 0.5, z - 0.6))[0] == ["refuted, and it helps"] * 2


def test_one_seed_large_and_one_zero_is_between(tmp_path, parquet, deaths):
    z = right(deaths)
    arms = six(z - 0.5, z, z) | {"F43": z - 0.5, "X43": z - 0.5}
    assert run(tmp_path, parquet(), **arms)[0] == ["between", "between"]


def test_b_right_on_its_training_months_is_not_a_repair(tmp_path, parquet, deaths):
    z = right(deaths)
    b = z.copy()
    b[len(TRAINING) :] -= 0.5  # too low on the test months only
    verdicts, _ = run(tmp_path, parquet(), **six(b, z, z))
    assert verdicts == ["larger, not a repair"] * 2


def test_a_wide_spread_on_the_training_months_leaves_the_repair_undecided(
    tmp_path, parquet, deaths
):
    z = right(deaths)
    b = z - 0.5
    b[: len(TRAINING), 0, 0], b[: len(TRAINING), 0, 20] = 14, 16  # one cell in each class far up
    verdicts, _ = run(tmp_path, parquet(), **six(b, z, z))
    assert verdicts == ["larger; repair not decided"] * 2


def test_a_replacement_too_high_on_its_training_months_is_not_supported(tmp_path, parquet, deaths):
    z = right(deaths)
    assert (
        run(tmp_path, parquet(), **six(z - 0.5, z + 1, z - 0.5))[0] == ["larger, and too high"] * 2
    )


def test_when_the_replacements_disagree_the_best_decides_and_it_is_said(tmp_path, parquet, deaths):
    z = right(deaths)
    verdicts, _ = run(tmp_path, parquet(), **six(z - 0.5, z - 0.5, z))
    assert verdicts == ["supported", "supported"]
    assert "the two disagree: X larger (+0.50), F no difference (+0.00)" in report(tmp_path)


def test_no_difference_in_one_and_smaller_in_the_other_is_between(tmp_path, parquet, deaths):
    z = right(deaths)
    assert run(tmp_path, parquet(), **six(z, z, z - 0.5))[0] == ["between", "between"]


def test_a_constant_estimate_did_not_train_and_the_other_decides_alone(tmp_path, parquet, deaths):
    z = right(deaths)
    verdicts, _ = run(tmp_path, parquet(), **six(z - 0.5, np.full_like(z, 9.0), z))
    assert verdicts == ["supported", "supported"]
    text = report(tmp_path)
    assert "sign 4" in text and "arm F did not train" in text and "best of F and X: X" in text


def test_an_estimate_that_ignores_last_month_did_not_train(tmp_path, parquet, deaths):
    z = right(deaths)
    other = np.random.default_rng(1).normal(6, 1, z.shape)
    verdicts, _ = run(tmp_path, parquet(), **six(z - 0.5, other, other))
    assert verdicts == ["not answered"] * 2
    assert "sign 5" in report(tmp_path) and "sign 4" not in report(tmp_path)


def test_b_that_did_not_train_leaves_it_not_answered(tmp_path, parquet, deaths):
    z = right(deaths)
    arms = six(z - 0.5, z, z)
    verdicts, _ = run(tmp_path, parquet(), extra=["--untrained", "B43"], **arms)
    assert verdicts == ["not answered"] * 2


def test_a_dead_softplus_run_confirms_the_trap_only_if_x_trained(tmp_path, parquet, deaths):
    z = right(deaths)
    dead = np.where(z > 7, 0.005, 0.0) + np.where(z < 2, z, 0)  # 0 in every large cell
    body = {"T42": rs.SOFTPLUS, "Tx42": rs.SOFTPLUS}
    run(tmp_path, parquet(), bodies=body, T42=z, Tx42=dead, **six(z - 0.5, z, z))
    text = report(tmp_path)
    assert "sign 6" in text and "confirmed in HydraNet (Tx did not train and X did)" in text


def test_a_trained_softplus_run_does_not_confirm_the_trap(tmp_path, parquet, deaths):
    z = right(deaths)
    run(tmp_path, parquet(), bodies={"Tx42": rs.SOFTPLUS}, Tx42=z, **six(z - 0.5, z, z))
    assert "not confirmed (Tx trained)" in report(tmp_path)


def test_an_error_in_one_type_class_and_start_month_shows_only_there(tmp_path, parquet, deaths):
    z = right(deaths)
    f = z.copy()
    f[len(TRAINING) + 1, 1, :20] += 3  # start month 21, non-state, the class 100-999
    run(tmp_path, parquet(), **six(z, z, z) | {"F42": f})
    rows = pd.read_csv(tmp_path / "out" / "start_months.csv")
    rows = rows[(rows.what == "C") & (rows.value.abs() > 1e-5)]
    assert len(rows) == 1
    r = rows.iloc[0]
    assert (r.run, r.type, r["class"], r.last_known_month) == ("F42", "ns", "100-999", 21)
    assert r.value == pytest.approx(3, abs=1e-5)


def test_the_class_comes_from_the_last_known_month_and_the_outcome_from_the_next(
    tmp_path, parquet, deaths
):
    x = deaths.copy()
    x[21 - 10 :, 0, 0] = 0  # cell 1 falls from 500 to 0 in month 21
    z = np.zeros((len(MONTHS), 3, N))
    z[:, :, :50] = np.random.default_rng(0).normal(5, 1, (len(MONTHS), 3, 50))
    _, found = run(tmp_path, parquet(x), B42=z)
    e = found["yardstick: same as last month minus outcome", "record", "test", "sb", "100-999"]
    # start month 20: 20 cells, one of them 500 -> 0; start months 21 and 22: 19 cells, no change
    assert e["n"] == 20 + 19 + 19
    assert e["value"] == pytest.approx(np.log1p(500) / 58)
    # the other types did not change: their classes are their own
    ns = found["yardstick: same as last month minus outcome", "record", "test", "ns", "100-999"]
    assert ns["n"] == 60 and ns["value"] == pytest.approx(0)


def test_the_interval_resamples_cells_and_not_cell_months():
    cell = np.repeat(np.arange(10), 50)
    values = np.repeat(np.random.default_rng(0).normal(0, 1, 10), 50)  # a cell's months are equal
    s = rs.interval(values, cell, 2000)
    by_row = 1.645 * values.std() / np.sqrt(len(values))
    by_cell = 1.645 * values.std() / np.sqrt(10)
    assert (s["high"] - s["low"]) / 2 == pytest.approx(by_cell, rel=0.15)
    assert (s["high"] - s["low"]) / 2 > 4 * by_row


def test_the_words_at_their_borders():
    def s(value, low, high):
        return {"value": value, "low": low, "high": high}

    assert rs.label([s(0.2, 0.01, 0.4)] * 2) == "larger"
    assert rs.label([s(0.2, -0.01, 0.4)] * 2) == "between"
    assert rs.label([s(0.19, 0.18, 0.21)] * 2) == "between"
    assert rs.label([s(0.1, 0.05, 0.19)] * 2) == "no difference"
    assert rs.label([s(-0.2, -0.4, -0.01)] * 2) == "smaller"
    assert rs.label([s(1, 0.9, 1.1)]) == "one seed"
    assert rs.anchor([s(-0.5, -0.6, -0.3), s(-0.3, -0.4, -0.21)]) == "short"
    assert rs.anchor([s(-0.5, -0.6, -0.3), s(-0.3, -0.4, -0.19)]) == "undecided"
    assert rs.anchor([s(0, -0.19, 0.3)] * 2) == "not short"


def test_the_two_classes_together():
    assert rs.overall(["supported", "between"]) == "supported"
    assert rs.overall(["supported", "refuted"]) == "the two classes are reported as they are"
    assert rs.overall(["refuted", "refuted, and it helps"]) == "refuted"
    assert rs.overall(["larger; repair not decided", "between"]).startswith("the two classes")


def test_the_gate_score_is_the_brier_score(tmp_path, parquet, deaths):
    run(tmp_path, parquet(), B42=right(deaths))
    rows = pd.read_csv(tmp_path / "out" / "pooled.csv")
    assert rows[rows.what == "gate Brier score"].value.tolist() == pytest.approx([0.25] * 3)


def test_runs_with_other_cells_or_start_months_are_refused(tmp_path, parquet, deaths):
    z, path = right(deaths), parquet()
    b = folder(tmp_path / "b", z)
    other = folder(tmp_path / "f", z, ids=np.arange(2, N + 2))
    with pytest.raises(SystemExit, match="same cells"):
        rs.main([str(path), str(tmp_path / "o"), f"B42={b}", f"F42={other}", *SPAN])
    short = folder(tmp_path / "x", z[:-1], months=MONTHS[:-1])
    with pytest.raises(SystemExit, match="22"):
        rs.main([str(path), str(tmp_path / "o"), f"B42={b}", f"X42={short}", *SPAN])
    with pytest.raises(SystemExit, match="arm B with seed 43"):
        rs.main([str(path), str(tmp_path / "o"), f"B42={b}", f"F43={b}", *SPAN])


def test_no_home_path_in_the_files():
    for name in ("read_step1.py", "test_read_step1.py"):
        assert "/ho" + "me/" not in (Path(rs.__file__).parent / name).read_text()
