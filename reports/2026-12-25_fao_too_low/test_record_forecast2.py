"""The recorder and its check, on made-up forecasts with a known answer."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from bodies import NB, Mixture
from scipy.stats import nbinom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-24_scaling_runs"))
import record_forecast as old  # noqa: E402
import record_forecast2 as new  # noqa: E402

H, W, MONTHS, PER_PASS = 30, 40, 3, 2
CELLS = H * W
HH, WW = np.divmod(np.arange(CELLS), W)
RUNS = [("nb", 0.2), ("nb", None), ("mixture_nb", 0.14), ("mixture_nb", None)]


def model(body="nb", limit=None):
    return {
        "body": body,
        "composition": "threshold_gate" if limit else "soft_gate",
        "gate_threshold": limit,
    }


def network(rng, body, same=False):
    """What a network could say for one month: body parameters and gate, as the package passes them."""
    per_type = len(new.BODIES[body])
    reg = np.exp(rng.normal(-1, 1.5, (1, per_type * 3, H, W)))
    if same:
        reg[:] = np.exp(rng.normal(-1, 1.5, (1, per_type * 3, 1, 1)))
    if per_type == 5:
        reg[:, 0::5] = rng.uniform(
            0.05, 0.95, (1, 3, 1, 1) if same else (1, 3, H, W)
        )  # the weight is a share
        reg[:, 3::5] += reg[:, 1::5]  # mu2 above mu1, as the family orders them
    return reg, rng.uniform(0.001, 0.6, (1, 3, H, W))


def body_of(reg, v, body):
    per_type = len(new.BODIES[body])
    x = np.log(reg[0, v * per_type : (v + 1) * per_type].reshape(per_type, -1))
    if per_type == 2:
        return NB(x[0], x[1])
    w = reg[0, v * 5].reshape(-1)
    return Mixture(np.log(w) - np.log1p(-w), NB(x[1], x[2]), NB(x[3], x[4]))


def make_run(tmp_path, body, limit, seed=0, origins=(7, 8), same=False):
    """A record written by the recorder, and draws and gate output made from the same numbers."""
    rng = np.random.default_rng(seed)
    record, draws = tmp_path / "record", tmp_path / "draws"
    record.mkdir()
    np.savez(record / "cells.npz", priogrid_id=np.arange(CELLS) + 1000, h=HH, w=WW)
    rec = new.Recorder(record, HH, WW, MONTHS, PER_PASS, model(body, limit))
    for origin in origins:
        y, said = np.zeros((2, 3, MONTHS, CELLS, 2 * PER_PASS))
        for pass_ in range(2):
            for k in range(PER_PASS):
                for month in range(1, MONTHS + 1):
                    reg, gate = network(rng, body, same)
                    rec.add(
                        f"forecast, origin {origin}, pass {pass_}, trajectory {k}, month {month}",
                        reg,
                        gate,
                    )
                    for v in range(3):
                        b, g = body_of(reg, v, body), gate[0, v].reshape(-1)
                        size = np.where(
                            rng.random(CELLS) < b.reach(1),
                            b.sizes(rng.random(CELLS), rng.random(CELLS)),
                            0,
                        )
                        on = g >= limit if limit else rng.random(CELLS) < g
                        y[v, month - 1, :, pass_ * PER_PASS + k] = on * size
                        said[v, month - 1, :, pass_ * PER_PASS + k] = g
        for v, target in enumerate(new.TYPES):
            for name, values in ((target, y), (target.replace("lr_", "by_"), said)):
                folder = draws / f"origin_{origin}" / name
                folder.mkdir(parents=True)
                np.savez(
                    folder / "identifiers.npz",
                    time=np.repeat(np.arange(500, 500 + MONTHS), CELLS),
                    unit=np.tile(np.arange(CELLS) + 1000, MONTHS),
                )
                np.save(
                    folder / "y_pred.npy", values[v].reshape(MONTHS * CELLS, -1).astype(np.float32)
                )
    return record, draws


def change(record, fn):
    for f in sorted(record.glob("origin*_t*.npz")):
        with np.load(f) as z:
            saved = {n: z[n] for n in z.files}
        np.savez_compressed(f, **fn(saved))


def change_draws(draws, fn, which="lr_"):
    for f in sorted(draws.glob(f"origin_*/{which}*/y_pred.npy")):
        np.save(f, fn(np.load(f)).astype(np.float32))


def fails(record, draws, words):
    with pytest.raises(SystemExit, match=words):
        new.check(record, draws)


# ---------------------------------------------------------------- the check as a whole


@pytest.mark.parametrize("body,limit", RUNS)
def test_a_record_of_the_same_run_passes(tmp_path, body, limit, capsys):
    new.check(*make_run(tmp_path, body, limit))
    assert f"CHECK PASSED: {body}" in capsys.readouterr().out


def test_origins_of_two_digits_are_matched_in_number_order(tmp_path, capsys):
    new.check(*make_run(tmp_path, "nb", None, origins=(9, 10)))
    assert "CHECK PASSED" in capsys.readouterr().out


@pytest.mark.parametrize("body,limit", RUNS)
@pytest.mark.parametrize("axis", [0, 2])
def test_a_record_moved_by_one_month_or_cell_fails(tmp_path, body, limit, axis):
    record, draws = make_run(tmp_path, body, limit)
    change(record, lambda s: {n: np.roll(a, 1, axis=axis) for n, a in s.items()})
    fails(record, draws, "FAIL")


@pytest.mark.parametrize("body,limit", RUNS)
@pytest.mark.parametrize("how", ["cell", "month", "type", "constant"])
def test_a_gate_that_is_not_the_forecasts_own_fails(tmp_path, body, limit, how):
    """The body stays in place; only the recorded gate is wrong."""
    record, draws = make_run(tmp_path, body, limit)

    def wrong(s):
        g = s["logit_gate"]
        new_gate = {
            "cell": np.roll(g, 1, 2),
            "month": np.roll(g, 1, 0),
            "type": np.roll(g, 1, 1),
            "constant": np.full_like(g, -1.0),
        }[how]
        return s | {"logit_gate": new_gate}

    change(record, wrong)
    fails(record, draws, "recorded gate differs")


def test_a_gate_shifted_a_little_fails(tmp_path):
    record, draws = make_run(tmp_path, "nb", None)
    change(record, lambda s: s | {"logit_gate": s["logit_gate"] + np.float16(0.1)})
    fails(record, draws, "recorded gate differs")


@pytest.mark.parametrize("rule", ["threshold_gate", "soft_gate"])
@pytest.mark.parametrize(
    "a,b",
    [
        ("logit_w", "log_mu1"),
        ("log_theta1", "log_mu2"),
        ("log_mu1", "log_theta1"),
        ("log_mu1", "log_mu2"),
    ],
)
def test_mixture_parameters_in_the_wrong_order_fail(tmp_path, rule, a, b):
    record, draws = make_run(tmp_path, "mixture_nb", 0.14 if rule == "threshold_gate" else None)
    change(record, lambda s: s | {a: s[b], b: s[a]})
    fails(record, draws, "FAIL")


def test_nb_parameters_in_the_wrong_order_fail(tmp_path):
    record, draws = make_run(tmp_path, "nb", None)
    change(record, lambda s: s | {"log_mu": s["log_theta"], "log_theta": s["log_mu"]})
    fails(record, draws, "FAIL")


@pytest.mark.parametrize("body,limit", RUNS)
def test_a_body_that_is_twice_too_large_fails(tmp_path, body, limit):
    record, draws = make_run(tmp_path, body, limit)
    change(
        record,
        lambda s: {
            n: a + (np.float16(np.log(2)) if n.startswith("log_mu") else 0) for n, a in s.items()
        },
    )
    fails(record, draws, "FAIL")


@pytest.mark.parametrize("body,limit", RUNS)
def test_draws_twice_too_large_fail_on_their_sizes(tmp_path, body, limit):
    record, draws = make_run(tmp_path, body, limit)
    change_draws(draws, lambda y: 2 * y)
    fails(record, draws, "sizes do not follow")


@pytest.mark.parametrize("body,limit", RUNS)
def test_half_of_the_cells_with_deaths_missing_fails_on_the_count(tmp_path, body, limit):
    record, draws = make_run(tmp_path, body, limit)
    rng = np.random.default_rng(9)
    change_draws(draws, lambda y: y * (rng.random(y.shape) < 0.5))
    fails(record, draws, "cells with deaths")


def test_a_draw_below_the_threshold_fails(tmp_path):
    record, draws = make_run(tmp_path, "nb", 0.2)
    f = draws / "origin_7" / "lr_sb_best" / "y_pred.npy"
    y, gate = np.load(f), np.load(draws / "origin_7" / "by_sb_best" / "y_pred.npy")
    low = np.flatnonzero(gate[:, 0] < 0.1)[:5]
    y[low, 0] = 3
    np.save(f, y)
    fails(record, draws, "below the threshold")


def test_a_moved_record_fails_when_all_cells_have_the_same_body(tmp_path):
    """Then only the gate tells the cells apart; with the gate test passed by construction, the moved-record
    comparison must still see the move."""
    record, draws = make_run(tmp_path, "nb", None, same=True)
    new.check(record, draws)
    change(record, lambda s: {n: np.roll(a, -1, axis=2) for n, a in s.items()})
    change_draws(
        draws,
        lambda g: np.roll(g.reshape(MONTHS, CELLS, -1), -1, axis=1).reshape(g.shape),
        which="by_",
    )
    fails(record, draws, "moved record")


def test_trajectories_in_the_wrong_order_fail(tmp_path):
    record, draws = make_run(tmp_path, "mixture_nb", None)
    a, b = record / "origin8_t2.npz", record / "origin8_t3.npz"
    a.rename(record / "x.npz"), b.rename(a), (record / "x.npz").rename(b)
    fails(record, draws, "FAIL origin 8")


def test_a_fault_in_the_last_type_only_fails(tmp_path):
    record, draws = make_run(tmp_path, "nb", None)

    def wrong(s):
        out = {n: a.copy() for n, a in s.items()}
        for a in out.values():
            a[:, 2] = np.roll(a[:, 2], 1, axis=1)
        return out

    change(record, wrong)
    fails(record, draws, "FAIL origin 7 lr_os_best")


def test_a_record_with_fewer_origins_fails(tmp_path):
    record, draws = make_run(tmp_path, "nb", None)
    for f in record.glob("origin8_t*.npz"):
        f.unlink()
    fails(record, draws, "recorded origins")


def test_a_record_with_fewer_trajectories_fails(tmp_path):
    record, draws = make_run(tmp_path, "nb", None)
    (record / "origin8_t3.npz").unlink()
    fails(record, draws, "number of draws")


def test_a_forecast_cell_that_is_not_in_the_record_fails(tmp_path):
    record, draws = make_run(tmp_path, "nb", None)
    ids = np.arange(CELLS) + 1000
    ids[4] = 999_999
    np.savez(record / "cells.npz", priogrid_id=np.sort(ids), h=HH, w=WW)
    fails(record, draws, "missing from the record")


def test_the_rule_is_read_from_the_record_and_not_typed(tmp_path):
    record, draws = make_run(tmp_path, "nb", 0.2)
    with pytest.raises(SystemExit, match="names its own rule"):
        new.check(record, draws, "threshold_gate:0.15")
    saved = json.loads((record / "model.json").read_text())
    (record / "model.json").write_text(json.dumps(saved | {"gate_threshold": 0.1}))
    fails(record, draws, "FAIL")


# ---------------------------------------------------------------- the recorder


def test_nb_record_equals_the_recorder_already_checked_on_a_pod(tmp_path):
    rng = np.random.default_rng(3)
    recs = [
        old.Recorder(tmp_path / "old", HH, WW, MONTHS, PER_PASS),
        new.Recorder(tmp_path / "new", HH, WW, MONTHS, PER_PASS, model()),
    ]
    for month in range(1, MONTHS + 1):
        reg, gate = network(rng, "nb")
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
    rec = new.Recorder(tmp_path / "r", HH, WW, 1, 1, model("mixture_nb"))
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
    assert json.loads((tmp_path / "r/model.json").read_text())["body"] == "mixture_nb"


def test_the_first_gate_channels_are_the_ones_recorded(tmp_path):
    rec = new.Recorder(tmp_path / "r", HH, WW, 1, 1, model())
    gate = np.stack([np.full((H, W), p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])[None]
    rec.add("forecast, origin 1, pass 0, trajectory 0, month 1", np.ones((1, 6, H, W)), gate)
    with np.load(tmp_path / "r/origin1_t0.npz") as f:
        got = 1 / (1 + np.exp(-f["logit_gate"][0, :, 0].astype(float)))
    assert got == pytest.approx([0.1, 0.2, 0.3], rel=2e-3)


def one(rec, traj, month, reg=None):
    reg = np.ones((1, 6, H, W)) if reg is None else reg
    rec.add(
        f"forecast, origin 1, pass 0, trajectory {traj}, month {month}",
        reg,
        np.full((1, 3, H, W), 0.5),
    )


def test_the_recorder_refuses_what_it_cannot_record(tmp_path):
    with pytest.raises(RuntimeError, match="only"):
        new.Recorder(tmp_path / "a", HH, WW, 1, 1, model("truncated_nb"))
    with pytest.raises(RuntimeError, match="only"):
        new.Recorder(
            tmp_path / "b",
            HH,
            WW,
            1,
            1,
            {"body": "nb", "composition": "self_zeroed", "gate_threshold": None},
        )
    with pytest.raises(RuntimeError, match="threshold"):
        new.Recorder(
            tmp_path / "c",
            HH,
            WW,
            1,
            1,
            {"body": "nb", "composition": "soft_gate", "gate_threshold": 0.2},
        )
    with pytest.raises(RuntimeError, match="threshold"):
        new.Recorder(
            tmp_path / "d",
            HH,
            WW,
            1,
            1,
            {"body": "nb", "composition": "threshold_gate", "gate_threshold": None},
        )


@pytest.mark.parametrize("channels", [7, 9, 15])
def test_the_wrong_number_of_body_channels_is_refused(tmp_path, channels):
    rec = new.Recorder(tmp_path / "r", HH, WW, 1, 1, model())
    with pytest.raises(RuntimeError, match="body channels"):
        one(rec, 0, 1, np.ones((1, channels, H, W)))


def test_a_trajectory_must_end_before_the_next_starts(tmp_path):
    rec = new.Recorder(tmp_path / "r", HH, WW, 3, 2, model())
    one(rec, 0, 1), one(rec, 0, 2)
    with pytest.raises(RuntimeError, match="ended before"):
        one(rec, 1, 1)


def test_a_month_of_another_trajectory_is_refused(tmp_path):
    rec = new.Recorder(tmp_path / "r", HH, WW, 3, 2, model())
    one(rec, 0, 1)
    with pytest.raises(RuntimeError, match="arrived inside"):
        one(rec, 1, 2)


def test_a_missing_value_from_the_network_is_refused(tmp_path):
    rec = new.Recorder(tmp_path / "r", HH, WW, 1, 1, model())
    reg = np.ones((1, 6, H, W))
    reg[0, 3, 4, 5] = np.nan
    with pytest.raises(RuntimeError, match="incomplete"):
        one(rec, 0, 1, reg)


def test_land_cells_gives_the_grid_place_of_every_cell(tmp_path):
    import pandas as pd

    index = pd.MultiIndex.from_tuples(
        [(1, 30), (1, 10), (1, 20), (2, 10)], names=["month_id", "priogrid_id"]
    )
    pd.DataFrame({"row": [100, 360, 1, 360], "col": [300, 1, 720, 1]}, index=index).to_parquet(
        tmp_path / "d.parquet"
    )
    ids, h, w = new.land_cells(tmp_path / "d.parquet")
    assert list(ids) == [10, 20, 30] and list(h) == [0, 359, 260] and list(w) == [0, 719, 299]


@pytest.mark.parametrize("body", ["nb", "mixture_nb"])
def test_the_chance_of_a_draw_above_zero_is_one_minus_the_chance_of_zero(body):
    rng = np.random.default_rng(4)
    shape = (2, 3, 5)
    saved = {n: rng.normal(-1, 2, shape).astype(np.float16) for n, _ in new.BODIES[body]}

    def zero(mu, theta):
        mu, theta = np.exp(mu.astype(float)), np.exp(theta.astype(float))
        return nbinom.pmf(0, theta, theta / (theta + mu))

    for v in range(3):
        got = new.chance_of_a_draw_above_zero(saved, body, v)
        if body == "nb":
            want = 1 - zero(saved["log_mu"][:, v], saved["log_theta"][:, v])
        else:
            w = 1 / (1 + np.exp(-saved["logit_w"][:, v].astype(float)))
            want = w * (1 - zero(saved["log_mu1"][:, v], saved["log_theta1"][:, v])) + (1 - w) * (
                1 - zero(saved["log_mu2"][:, v], saved["log_theta2"][:, v])
            )
        assert got == pytest.approx(want, rel=1e-9)


def test_the_chance_of_a_draw_above_zero_uses_the_packages_floor():
    saved = {
        "log_mu": np.full((1, 3, 1), np.log(10), np.float32),
        "log_theta": np.full((1, 3, 1), np.log(1e-8), np.float32),
    }
    assert new.chance_of_a_draw_above_zero(saved, "nb", 0)[0, 0] == pytest.approx(
        1 - (1e-6 / (1e-6 + 10)) ** 1e-6, rel=1e-4
    )


def test_install_hands_row_and_column_to_the_recorder_in_that_order(tmp_path, monkeypatch):
    """A stand-in for the package's class: one call must land in the cell it was made for."""
    import types

    import pandas as pd

    class Stub:
        config = {
            "time_steps": 1,
            "gate_threshold": None,
            "loss_class_pos_weight": 2.0,
            "name": "stub",
        }
        _emit_distribution, output_distribution, _composition, _trajectories_per_pass = (
            "nb",
            "nb",
            "soft_gate",
            1,
        )

        def _draw_month(self, reg, prob, generator, *, context):
            return "drawn"

    module = types.ModuleType("views_hydranet.utils.hydranet_inference")
    module.HydraNetInference = Stub
    for name in ("views_hydranet", "views_hydranet.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "views_hydranet.utils.hydranet_inference", module)
    index = pd.MultiIndex.from_tuples([(1, 10), (1, 20)], names=["month_id", "priogrid_id"])
    pd.DataFrame({"row": [360, 358], "col": [1, 4]}, index=index).to_parquet(
        tmp_path / "d.parquet"
    )
    new.install(tmp_path / "rec", tmp_path / "d.parquet")

    class Tensor:
        def __init__(self, a):
            self.a = a

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    reg, gate = np.ones((1, 6, 360, 720)), np.full((1, 3, 360, 720), 0.5)
    reg[0, 0, 2, 3] = (
        7.0  # mu of the first type, grid row 2 (third from the north), column 3: the cell (358, 4)
    )
    assert (
        Stub()._draw_month(
            Tensor(reg),
            Tensor(gate),
            None,
            context="forecast, origin 1, pass 0, trajectory 0, month 1",
        )
        == "drawn"
    )
    with np.load(tmp_path / "rec/origin1_t0.npz") as f:
        assert np.exp(f["log_mu"][0, 0].astype(float)) == pytest.approx([1.0, 7.0], rel=2e-3)
    assert json.loads((tmp_path / "rec/model.json").read_text())["composition"] == "soft_gate"


def test_the_log_link_negative_binomial_is_recorded_as_a_negative_binomial_and_keeps_its_name():
    """Its activated parameters are a mean and a shape, as the negative binomial's (#860)."""

    class Running:
        _emit_distribution = "exp_nb"
        output_distribution = "exp_nb"
        _composition = "threshold_gate"
        _trajectories_per_pass = 4
        config = {"gate_threshold": 0.2, "loss_class_pos_weight": 2.0, "time_steps": 36}

    model = new.model_of(Running())
    assert (model["body"], model["family"], model["trained_body"]) == ("nb", "exp_nb", "exp_nb")
    assert model["body"] in new.BODIES

    Running._emit_distribution = "mixture_nb"
    assert new.model_of(Running())["body"] == "mixture_nb"
    Running._emit_distribution = "lognormal"
    assert new.model_of(Running())["body"] == "lognormal"  # still refused by Recorder
