"""The recorder and its check, on made-up forecasts with a known answer."""

import sys
from pathlib import Path

import numpy as np
import pytest
from bodies import NB, Mixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-24_scaling_runs"))
import record_forecast as old  # noqa: E402
import record_forecast2 as new  # noqa: E402

H, W, MONTHS, PER_PASS = 30, 40, 3, 2
CELLS = H * W


def network(rng, per_type):
    """What a network could say for one month: body parameters and gate, as the package passes them."""
    reg = np.exp(rng.normal(-1, 1.5, (1, per_type * 3, H, W)))
    if per_type == 5:
        reg[:, 0::5] = rng.uniform(0.05, 0.95, (1, 3, H, W))  # the weight is a share
        reg[:, 3::5] += reg[:, 1::5]  # mu2 above mu1, as the family orders them
    gate = rng.uniform(0.001, 0.6, (1, 3, H, W))
    return reg, gate


def body_of(reg, v, per_type):
    x = np.log(reg[0, v * per_type : (v + 1) * per_type].reshape(per_type, -1))
    if per_type == 2:
        return NB(x[0], x[1])
    w = reg[0, v * 5].reshape(-1)
    return Mixture(np.log(w) - np.log1p(-w), NB(x[1], x[2]), NB(x[3], x[4]))


def make_run(tmp_path, per_type, rule, seed=0, origins=(7, 8)):
    """A record written by the recorder, and draws made from the same numbers by `rule`."""
    rng = np.random.default_rng(seed)
    hh, ww = np.divmod(np.arange(CELLS), W)
    record, draws = tmp_path / "record", tmp_path / "draws"
    record.mkdir()
    np.savez(record / "cells.npz", priogrid_id=np.arange(CELLS) + 1000, h=hh, w=ww)
    rec = new.Recorder(record, hh, ww, MONTHS, PER_PASS)
    limit = float(rule.partition(":")[2] or 0)
    for origin in origins:
        y = np.zeros((3, MONTHS, CELLS, 2 * PER_PASS))
        for pass_ in range(2):
            for k in range(PER_PASS):
                for month in range(1, MONTHS + 1):
                    reg, gate = network(rng, per_type)
                    rec.add(
                        f"forecast, origin {origin}, pass {pass_}, trajectory {k}, month {month}",
                        reg,
                        gate,
                    )
                    for v in range(3):
                        b, g = body_of(reg, v, per_type), gate[0, v].reshape(-1)
                        size = np.where(
                            rng.random(CELLS) < b.reach(1),
                            b.sizes(rng.random(CELLS), rng.random(CELLS)),
                            0,
                        )
                        on = g >= limit if limit else rng.random(CELLS) < g
                        y[v, month - 1, :, pass_ * PER_PASS + k] = on * size
        for v, target in enumerate(new.TYPES):
            folder = draws / f"origin_{origin}" / target
            folder.mkdir(parents=True)
            np.savez(
                folder / "identifiers.npz",
                time=np.repeat(np.arange(500, 500 + MONTHS), CELLS),
                unit=np.tile(np.arange(CELLS) + 1000, MONTHS),
            )
            np.save(folder / "y_pred.npy", y[v].reshape(MONTHS * CELLS, -1))
    return record, draws


RUNS = [(2, "threshold_gate:0.2"), (2, "soft_gate"), (5, "threshold_gate:0.14"), (5, "soft_gate")]


@pytest.mark.parametrize("per_type,rule", RUNS)
def test_a_record_of_the_same_run_passes(tmp_path, per_type, rule, capsys):
    new.check(*make_run(tmp_path, per_type, rule), rule)
    assert "CHECK PASSED" in capsys.readouterr().out


def change(record, fn):
    for f in sorted(record.glob("origin*_t*.npz")):
        with np.load(f) as z:
            saved = {n: z[n] for n in z.files}
        np.savez_compressed(f, **fn(saved))


@pytest.mark.parametrize("per_type,rule", RUNS)
def test_a_record_moved_by_one_cell_fails(tmp_path, per_type, rule):
    record, draws = make_run(tmp_path, per_type, rule)
    change(record, lambda s: {n: np.roll(a, 1, axis=2) for n, a in s.items()})
    with pytest.raises(SystemExit, match="FAIL"):
        new.check(record, draws, rule)


@pytest.mark.parametrize("per_type,rule", RUNS)
def test_a_record_moved_by_one_month_fails(tmp_path, per_type, rule):
    record, draws = make_run(tmp_path, per_type, rule)
    change(record, lambda s: {n: np.roll(a, 1, axis=0) for n, a in s.items()})
    with pytest.raises(SystemExit, match="FAIL"):
        new.check(record, draws, rule)


@pytest.mark.parametrize("rule", ["threshold_gate:0.14", "soft_gate"])
@pytest.mark.parametrize(
    "a,b", [("logit_w", "log_mu1"), ("log_theta1", "log_mu2"), ("log_mu1", "log_theta1")]
)
def test_mixture_parameters_in_the_wrong_order_fail(tmp_path, rule, a, b):
    record, draws = make_run(tmp_path, 5, rule)
    change(record, lambda s: s | {a: s[b], b: s[a]})
    with pytest.raises(SystemExit, match="FAIL"):
        new.check(record, draws, rule)


def test_the_wrong_rule_fails(tmp_path):
    record, draws = make_run(tmp_path, 2, "soft_gate")
    with pytest.raises(SystemExit, match="FAIL"):
        new.check(record, draws, "threshold_gate:0.2")


def test_trajectories_in_the_wrong_order_fail(tmp_path):
    record, draws = make_run(tmp_path, 5, "soft_gate")
    a, b = record / "origin7_t0.npz", record / "origin7_t1.npz"
    a.rename(record / "x.npz"), b.rename(a), (record / "x.npz").rename(b)
    with pytest.raises(SystemExit, match="FAIL"):
        new.check(record, draws, "soft_gate")


def test_nb_record_equals_the_recorder_already_checked_on_a_pod(tmp_path):
    rng = np.random.default_rng(3)
    hh, ww = np.divmod(np.arange(CELLS), W)
    recs = [
        m.Recorder(tmp_path / n, hh, ww, MONTHS, PER_PASS) for m, n in ((old, "old"), (new, "new"))
    ]
    for month in range(1, MONTHS + 1):
        reg, gate = network(rng, 2)
        for r in recs:
            r.add(f"forecast, origin 5, pass 1, trajectory 1, month {month}", reg, gate)
    with (
        np.load(tmp_path / "old/origin5_t3.npz") as a,
        np.load(tmp_path / "new/origin5_t3.npz") as b,
    ):
        assert sorted(a.files) == sorted(b.files)
        for n in a.files:
            assert np.array_equal(a[n], b[n])


def test_mixture_record_holds_each_parameter_of_each_type(tmp_path):
    hh, ww = np.divmod(np.arange(CELLS), W)
    rec = new.Recorder(tmp_path / "r", hh, ww, 1, 1)
    reg = np.empty((1, 15, H, W))
    for v in range(3):
        for j in range(5):
            reg[0, v * 5 + j] = 0.1 * (v + 1) + 0.01 * (
                j + 1
            )  # w, mu1, theta1, mu2, theta2 of type v
    rec.add("forecast, origin 1, pass 0, trajectory 0, month 1", reg, np.full((1, 3, H, W), 0.5))
    with np.load(tmp_path / "r/origin1_t0.npz") as f:
        for v in range(3):
            base = 0.1 * (v + 1)
            assert 1 / (1 + np.exp(-f["logit_w"][0, v, 0].astype(float))) == pytest.approx(
                base + 0.01, rel=2e-3
            )
            for j, n in enumerate(("log_mu1", "log_theta1", "log_mu2", "log_theta2"), start=2):
                assert np.exp(f[n][0, v, 0].astype(float)) == pytest.approx(
                    base + 0.01 * j, rel=2e-3
                )
    assert (tmp_path / "r/body.txt").read_text() == "mixture_nb\n"


def test_an_unknown_number_of_body_channels_is_refused(tmp_path):
    hh, ww = np.divmod(np.arange(CELLS), W)
    rec = new.Recorder(tmp_path / "r", hh, ww, 1, 1)
    with pytest.raises(RuntimeError, match="unknown body"):
        rec.add(
            "forecast, origin 1, pass 0, trajectory 0, month 1",
            np.ones((1, 9, H, W)),
            np.full((1, 3, H, W), 0.5),
        )


@pytest.mark.parametrize("per_type,rule", RUNS)
def test_a_body_that_is_twice_too_large_fails(tmp_path, per_type, rule):
    record, draws = make_run(tmp_path, per_type, rule)
    change(
        record,
        lambda s: {
            n: a + (np.float16(np.log(2)) if n.startswith("log_mu") else 0) for n, a in s.items()
        },
    )
    with pytest.raises(SystemExit, match="FAIL"):
        new.check(record, draws, rule)
