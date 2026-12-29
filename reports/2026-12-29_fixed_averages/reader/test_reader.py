"""The month-1 reader and its comparison with a record, on tiny models with a known answer.

Everything here is on the CPU, with the package's real network (8 hidden channels, a grid of
8 x 12), its real forecast object and its real data volume. The known answer is month 1 of a full
four-month forecast of the same model.

    cd <this folder> && PYTHONPATH=<views-hydranet worktree> python -m pytest test_reader.py -q
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from views_hydranet.architectures.fixed_norm import FixedNorm2d
from views_hydranet.utils.hydranet_inference import HydraNetInference
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator
from views_hydranet.utils.utils import choose_model
from views_hydranet.utils.volume_handler import VolumeHandler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "2026-12-25_fao_too_low"))
import check_reader  # noqa: E402
import read_month1 as reader  # noqa: E402
import record_forecast2 as recorder  # noqa: E402

H, W, FIRST, MONTHS = 8, 12, 121, 30
TYPES = ["lr_sb_best", "lr_ns_best", "lr_os_best"]
LARGEST = {name: 1e9 for name in TYPES}
LAND = [(r, c) for r in range(1, H + 1) for c in range(1, W + 1) if not (r <= 2 and c <= 3)]
CELL_IDS = np.array([(r - 1) * W + c for r, c in LAND])
# where the package puts a cell: north up, row and column counted from 1 (the recorder's rule)
CELL_H, CELL_W = np.array([H - r for r, _ in LAND]), np.array([c - 1 for _, c in LAND])
NB, POINT = ("nll_softplus_nb", "nll_exp_nb"), ("mse_identity_point", "mse_softplus_point")
PASSES, PER_PASS, FULL = 3, 2, 4


def config(body, normalisation="batch"):
    made = {
        "name": "tiny",
        "run_type": "validation",
        "model": "HydraBNUNet06_LSTM4",
        "input_channels": 3,
        "total_hidden_channels": 8,
        "output_channels": 1,
        "dropout_rate": 0.3,
        "body": body,
        "normalisation": normalisation,
        "static_channels": [],
        "features": TYPES,
        "regression_targets": TYPES,
        "classification_targets": ["by_" + name[3:] for name in TYPES],
        "steps": list(range(1, FULL + 1)),
        "time_steps": FULL,
        "n_posterior_samples": PASSES,
        "torch_seed": 7,
        "np_seed": 7,
        "max_forecast_to_training_ratio": 1000.0,
        "height": H,
        "width": W,
        "time_col": "month_id",
        "id_col": "priogrid_id",
        "spatial_cols": ["row", "col"],
        "identity_cols": ["month_id", "priogrid_id", "row", "col"],
        "row_offset": 1,
        "col_offset": 1,
    }
    if body in NB:
        made |= {
            "n_head_samples": PER_PASS,
            "forecast_composition": "threshold_gate",
            "gate_threshold": 0.2,
        }
    return made


def deaths(seed=0):
    """Counts per month, cell and type. A cell keeps its size class: none, 2-6, 20-60, 200-600
    or 2000-6000 deaths, so every class of `check_reader` holds cells in every month."""
    rng, rows = np.random.default_rng(seed), []
    level = np.array([0, 0, 0, 0, 4, 40, 400, 4000])
    for month in range(FIRST, FIRST + MONTHS):
        for i, (r, c) in enumerate(LAND):
            counts = np.floor(level[(i + np.arange(3)) % 8] * rng.uniform(0.5, 1.5, 3))
            row = {"month_id": month, "priogrid_id": (r - 1) * W + c, "row": r, "col": c}
            rows.append(row | dict(zip(TYPES, counts)))
    return pd.DataFrame(rows)


def volume(counts, cfg):
    """The data as the model reads it: log(1 + deaths)."""
    df = counts.copy()
    df[TYPES] = np.log1p(df[TYPES])
    return VolumeHandler.from_df(df, cfg)


def network(cfg, seed=1):
    """An untrained network of the package, with saved averages that are not 0 and 1."""
    torch.manual_seed(seed)
    model = choose_model(cfg, torch.device("cpu"))
    g = torch.Generator().manual_seed(seed)
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.running_mean.copy_(0.3 * torch.randn(layer.num_features, generator=g))
            layer.running_var.copy_(0.5 + torch.rand(layer.num_features, generator=g))
        if isinstance(layer, FixedNorm2d):
            layer.mean.copy_(0.3 * torch.randn(layer.num_features, generator=g))
            layer.spread.copy_(0.5 + torch.rand(layer.num_features, generator=g))
    return model


def forecaster(model, cfg):
    return HydraNetInference(model, cfg, device="cpu", largest_training_values=LARGEST)


def month1_of_a_full_forecast(model, cfg, handler, origin):
    """Month 1 of the full forecast from `origin`, [pass, type, cell] per array, taken from what
    the forecast handed to its draw and from what it returned. Nothing of the reader is used."""
    inference, heard, own = forecaster(model, cfg), {}, HydraNetInference._draw_month

    def listen(self, reg, prob, generator, *, context):
        at, pass_, k, month = map(int, recorder.WHERE.match(context).groups())
        if month == 1:
            heard[pass_, k] = reg.detach().numpy().astype(np.float64)[0][:, CELL_H, CELL_W]
        return own(self, reg, prob, generator, context=context)

    HydraNetInference._draw_month = listen
    try:
        values, gate = inference.generate_posterior_samples(handler, origin=origin)
    finally:
        HydraNetInference._draw_month = own
    assert values.shape == (FULL, H, W, 3, gate.shape[-1])
    per_pass = gate.shape[-1] // PASSES
    p = gate[0][CELL_H, CELL_W].astype(np.float64)  # [cell, type, trajectory]
    out = {"logit_gate": []}
    for d in range(PASSES):
        for k in range(1, per_pass):  # month 1 is the pass's, whatever the trajectory
            assert np.array_equal(p[..., d * per_pass + k], p[..., d * per_pass])
        out["logit_gate"].append((np.log(p) - np.log1p(-p))[..., d * per_pass].T)
        if cfg["body"] in NB:
            out.setdefault("log_mu", []).append(np.log(heard[d, 0][0::2]))
            out.setdefault("log_theta", []).append(np.log(heard[d, 0][1::2]))
        else:
            out.setdefault("z", []).append(values[0][CELL_H, CELL_W][..., d].T)
    # the later months are other numbers, so month 1 is not matched by accident
    assert not np.array_equal(values[0], values[1]) and not np.array_equal(gate[0], gate[1])
    return {name: np.asarray(a, np.float32) for name, a in out.items()}


def files(out, origin):
    with np.load(Path(out) / f"month1_origin{origin}.npz") as f:
        return {name: f[name] for name in f.files}


CASES = [(body, "batch") for body in NB + POINT] + [
    ("nll_exp_nb", "fixed"),
    ("mse_identity_point", "fixed"),
    ("nll_softplus_nb", "none"),
]


# ------------------------------------------------- month 1 is the full forecast's month 1


@pytest.mark.parametrize("body,normalisation", CASES)
def test_month_1_equals_month_1_of_a_full_forecast_pass_by_pass(tmp_path, body, normalisation):
    cfg = config(body, normalisation)
    model, handler = network(cfg), volume(deaths(), cfg)
    fixed = [m for m in model.modules() if isinstance(m, FixedNorm2d)]
    batch = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert (len(fixed), len(batch)) == ((0, 15) if normalisation == "batch" else (15, 0))

    reader.read(forecaster(model, cfg), handler, [131, 140, 141], tmp_path / "out")

    with np.load(tmp_path / "out/cells.npz") as f:
        assert np.array_equal(f["priogrid_id"], np.sort(CELL_IDS))
        order = np.argsort(CELL_IDS)
        assert np.array_equal(f["h"], CELL_H[order]) and np.array_equal(f["w"], CELL_W[order])
    seen = []
    for month in (131, 140, 141):
        origin = month - FIRST
        want = month1_of_a_full_forecast(model, cfg, handler, origin)
        got = files(tmp_path / "out", origin)
        assert int(got.pop("origin")) == origin and int(got.pop("last_known_month")) == month
        assert (
            sorted(got) == sorted(want) == sorted(reader.ARRAYS["nb" if body in NB else "point"])
        )
        for name, a in got.items():
            assert a.dtype == np.float32 and a.shape == (PASSES, 3, len(LAND))
            assert np.array_equal(a, want[name][:, :, order]), name  # exactly, pass by pass
            assert np.isfinite(a).all()
            # the passes are different numbers (another dropout mask), and so are the types
            assert not np.array_equal(a[0], a[1]) and not np.array_equal(a[1], a[2])
            assert not np.array_equal(a[:, 0], a[:, 1])
        seen.append(got)
    assert not np.array_equal(seen[1]["logit_gate"], seen[2]["logit_gate"])

    model_json = json.loads((tmp_path / "out/model.json").read_text())
    assert model_json["body_setting"] == body and model_json["normalisation"] == normalisation
    assert model_json["body"] == ("nb" if body in NB else "point")
    assert (model_json["torch_seed"], model_json["np_seed"], model_json["passes"]) == (7, 7, 3)
    assert model_json["origins"] == [10, 19, 20]
    assert model_json["last_known_months"] == [131, 140, 141]
    assert model_json["trajectories_per_pass"] == (PER_PASS if body in NB else 1)
    assert model_json["months_of_a_full_forecast"] == FULL and model_json["first_month"] == FIRST


def test_fixed_averages_are_used_and_change_the_numbers(tmp_path):
    """`normalisation='fixed'` with saved averages gives other numbers than the same weights
    with averages 0 and spreads 1, so the reader's `fixed` test is not about a network that
    ignores them."""
    cfg = config("mse_identity_point", "fixed")
    model, handler = network(cfg), volume(deaths(), cfg)
    reader.read(forecaster(model, cfg), handler, [140], tmp_path / "a")
    for layer in model.modules():
        if isinstance(layer, FixedNorm2d):
            layer.mean.zero_(), layer.spread.fill_(1.0)
    reader.read(forecaster(model, cfg), handler, [140], tmp_path / "b")
    assert not np.array_equal(files(tmp_path / "a", 19)["z"], files(tmp_path / "b", 19)["z"])


def test_the_forecast_object_is_left_as_it_was(tmp_path):
    cfg = config("nll_softplus_nb")
    inference = forecaster(network(cfg), cfg)
    inference.body_mean_dump_dir = str(tmp_path / "dump")
    before = (inference.config, inference.viz, HydraNetInference._draw_month)
    reader.read(inference, volume(deaths(), cfg), [140], tmp_path / "out")
    assert inference.config is before[0] and inference.config["steps"] == [1, 2, 3, 4]
    assert inference.viz is before[1] and inference.body_mean_dump_dir == str(tmp_path / "dump")
    assert HydraNetInference._draw_month is before[2] and "_draw_month" not in vars(inference)
    assert not (tmp_path / "dump").exists()  # no one-month body-mean files


@pytest.mark.parametrize("body", ["nll_softplus_nb", "mse_identity_point"])
def test_the_history_goes_through_the_network_once(tmp_path, body, monkeypatch):
    cfg = config(body)
    model, handler = network(cfg), volume(deaths(), cfg)
    calls, own = [], type(model).forward
    monkeypatch.setattr(type(model), "forward", lambda *a: calls.append(1) or own(*a))
    reader.read(forecaster(model, cfg), handler, [131, 135, 146], tmp_path / "out")
    # the months before the last start month (121 to 145) once, then month 1: 3 months, 3 passes
    assert len(calls) == 25 + 3 * PASSES
    assert "forward" not in vars(model) and "init_hTtime" not in vars(model)


def test_the_model_is_given_back_when_the_reading_fails(tmp_path):
    cfg = config("mse_identity_point")
    model, handler = network(cfg), volume(deaths(), cfg)

    def failing(*args, **kwargs):
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError, match="stopped"):
        reader.read(forecaster(model, cfg), handler, [135], tmp_path / "out", forecast=failing)
    assert "forward" not in vars(model) and "init_hTtime" not in vars(model)


def test_another_history_than_the_one_read_is_refused(tmp_path):
    cfg = config("mse_identity_point")
    inference = forecaster(network(cfg), cfg)
    once = reader.HistoryOnce(inference, volume(deaths(), cfg), {5})
    once.origin = 5
    with pytest.raises(RuntimeError, match="not the input that was read"):
        inference.generate_posterior_samples(volume(deaths(seed=1), cfg), origin=5)
    once.undo()


class Pictures:
    """A picture-maker that is switched on, as on the pods. Any use of it is an error here."""

    active = True

    def __getattr__(self, name):
        raise AssertionError(f"the picture-maker was used: {name}")


@pytest.mark.parametrize("body", ["nll_softplus_nb", "mse_identity_point"])
def test_no_picture_is_made_while_reading(tmp_path, body):
    cfg = config(body)
    pictures = Pictures()
    inference = HydraNetInference(
        network(cfg), cfg, device="cpu", visualizer=pictures, largest_training_values=LARGEST
    )
    reader.read(inference, volume(deaths(), cfg), [140], tmp_path / "out")
    assert inference.viz is pictures


# ------------------------------------------------- a start month inside the training period


@pytest.mark.parametrize("body", ["nll_exp_nb", "mse_identity_point"])
def test_a_start_month_in_the_training_period_reads_only_its_history(tmp_path, body):
    cfg, counts, month = config(body), deaths(), 135
    model = network(cfg)
    model.train_months = (FIRST, 145)
    reader.read(forecaster(model, cfg), volume(counts, cfg), [month], tmp_path / "a")
    assert json.loads((tmp_path / "a/model.json").read_text())["trained_months"] == [FIRST, 145]

    def with_other_numbers_in(months, to):
        other = counts.copy()
        rows = other["month_id"].isin(months)
        other.loc[rows, TYPES] = other.loc[rows, TYPES].to_numpy()[::-1] + 3.0
        reader.read(forecaster(model, cfg), volume(other, cfg), [month], tmp_path / to)
        a, b = files(tmp_path / "a", month - FIRST), files(tmp_path / to, month - FIRST)
        return all(np.array_equal(a[name], b[name]) for name in a)

    assert with_other_numbers_in(range(month + 1, FIRST + MONTHS), "later")  # every later month
    assert not with_other_numbers_in([month], "last_known")  # the last known month is read
    assert not with_other_numbers_in([month - 1], "before")
    assert not with_other_numbers_in([FIRST], "first")  # and so is the first month of the data


# ------------------------------------------------- what the reader refuses


def test_months_are_parsed_and_must_be_in_the_data(tmp_path):
    assert reader.parse_months("partition, 504,432-434") == ["partition", 504, 432, 433, 434]
    for bad in ("434-432", "x", "43 2", ""):
        with pytest.raises(ValueError):
            reader.parse_months(bad)
    cfg = config("mse_identity_point")
    inference, handler = forecaster(network(cfg), cfg), volume(deaths(), cfg)
    for wanted in ([FIRST - 1], [FIRST + MONTHS], ["partition"], []):
        with pytest.raises(RuntimeError, match="not in the data|no start months"):
            reader.read(inference, handler, wanted, tmp_path / "out")
    reader.read(inference, handler, ["partition", 131, 131], tmp_path / "out", partition=[19, 20])
    assert json.loads((tmp_path / "out/model.json").read_text())["origins"] == [10, 19, 20]
    with pytest.raises(RuntimeError, match="not empty"):
        reader.read(inference, handler, [131], tmp_path / "out")


@pytest.mark.parametrize(
    "body,words",
    [("nll_softplus_mixture_nb", "only"), ("listwise_softplus_point", "only")],
)
def test_other_bodies_are_refused(tmp_path, body, words):
    cfg = config("nll_softplus_nb") | {"body": body}
    if body.startswith("listwise"):
        cfg |= {"n_head_samples": 1, "loss_reg_y_max": 100.0}
    inference = forecaster(network(cfg), cfg)
    with pytest.raises(RuntimeError, match=words):
        reader.read(inference, volume(deaths(), cfg), [131], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_gates_that_are_not_the_types_gates_are_refused(tmp_path):
    cfg = config("mse_identity_point")
    cfg["classification_targets"] = cfg["classification_targets"][::-1]
    with pytest.raises(RuntimeError, match="gates"):
        reader.read(forecaster(network(cfg), cfg), volume(deaths(), cfg), [131], tmp_path / "o")


def test_a_cell_missing_in_some_months_keeps_its_place():
    cfg, counts = config("mse_identity_point"), deaths()
    gone = (counts["priogrid_id"] == CELL_IDS[5]) & (counts["month_id"] < FIRST + 10)
    cells, h, w = reader.cells_of(volume(counts[~gone], cfg))
    order = np.argsort(CELL_IDS)
    assert np.array_equal(cells, CELL_IDS[order]) and np.array_equal(h, CELL_H[order])
    assert np.array_equal(w, CELL_W[order])


# ------------------------------------------------- --check


@pytest.fixture
def finished(tmp_path):
    cfg = config("nll_exp_nb")
    reader.read(forecaster(network(cfg), cfg), volume(deaths(), cfg), [131, 140], tmp_path / "o")
    return tmp_path / "o"


def rewrite(path, change):
    with np.load(path) as f:
        saved = {name: f[name] for name in f.files}
    np.savez_compressed(path, **change(saved))


def test_check_passes_on_a_finished_folder(finished, capsys):
    reader.main(["--check", str(finished)], {})
    assert "CHECK PASSED: nll_exp_nb, 2 start months" in capsys.readouterr().out


def test_check_fails_on_a_missing_start_month(finished):
    (finished / "month1_origin19.npz").unlink()
    with pytest.raises(SystemExit, match=r"start months missing: \[19\]"):
        reader.check(finished)


@pytest.mark.parametrize("name", ["logit_gate", "log_mu", "log_theta"])
def test_check_fails_on_one_missing_value(finished, name):
    def one_gone(saved):
        saved[name][2, 1, 40] = np.nan
        return saved

    rewrite(finished / "month1_origin10.npz", one_gone)
    with pytest.raises(SystemExit, match=f"origin 10: {name} has 1 missing values"):
        reader.check(finished)


@pytest.mark.parametrize(
    "change,words",
    [
        (lambda s: {n: a[:2] if a.ndim == 3 else a for n, a in s.items()}, "expected"),  # a pass
        (lambda s: {n: a for n, a in s.items() if n != "log_theta"}, "arrays"),
        (lambda s: s | {"logit_gate": s["logit_gate"].astype(np.float16)}, "float16"),
        (lambda s: s | {"origin": np.int64(11)}, "another start month"),
    ],
)
def test_check_fails_on_a_file_that_is_not_complete(finished, change, words):
    rewrite(finished / "month1_origin19.npz", change)
    with pytest.raises(SystemExit, match=words):
        reader.check(finished)


def test_check_fails_on_an_unfinished_file_and_on_one_not_asked_for(finished):
    (finished / "month1_origin19.npz").rename(finished / "month1_origin19.part.npz")
    with pytest.raises(SystemExit, match="unfinished"):
        reader.check(finished)
    (finished / "month1_origin19.part.npz").rename(finished / "month1_origin20.npz")
    with pytest.raises(SystemExit, match=r"missing: \[19\]; not asked for: \[20\]"):
        reader.check(finished)


def test_check_says_how_many_values_are_infinite(finished, capsys):
    def certain(saved):
        saved["logit_gate"][0, 0, :3] = np.inf
        return saved

    rewrite(finished / "month1_origin10.npz", certain)
    reader.check(finished)
    assert "note: 3 values are infinite" in capsys.readouterr().out


# ------------------------------------------------- inside a run: the takeover


class Pipeline:
    """What the pipeline does around a forecast, as far as the reader meets it: the package's
    own loop over the run's start months, inside a handler that turns every `Exception` into
    the pipeline's own "evaluation failed" (views-pipeline-core 3.7.0, managers/model/model.py,
    `_execute_model_evaluation`)."""

    def __init__(self, body, streaming=True):
        self.cfg = config(body)
        self.model, self.handler = network(self.cfg), volume(deaths(), self.cfg)
        self.streaming, self.delivered, self.failed = streaming, [], None
        self.orchestrator = InferenceOrchestrator(
            self.cfg, self.model, torch.device("cpu"), largest_training_values=LARGEST
        )

    def evaluate(self, origins=(24, 25, 26)):
        targets = TYPES + self.cfg["classification_targets"]
        try:
            if self.streaming:
                self.orchestrator.generate_prediction_frames_streaming(
                    self.handler,
                    None,
                    origins=list(origins),
                    all_targets=targets,
                    origin_sink=lambda i, frames: self.delivered.append(i),
                )
            else:
                self.delivered = self.orchestrator.generate_prediction_frames(
                    self.handler, None, list(origins), targets
                )
        except Exception as failure:  # as the pipeline: reported, and raised as its own error
            self.failed = failure
            raise RuntimeError("the pipeline reports a failed evaluation") from failure


@pytest.fixture
def taken_over(tmp_path):
    undo = reader.install(tmp_path / "out", reader.parse_months("partition,131-132"))
    yield tmp_path / "out", undo
    undo()


@pytest.mark.parametrize("body", ["nll_softplus_nb", "mse_softplus_point"])
@pytest.mark.parametrize("streaming", [True, False])
def test_the_first_forecast_of_a_run_is_replaced_by_the_reading(taken_over, body, streaming):
    out, undo = taken_over
    run = Pipeline(body, streaming)
    with pytest.raises(reader.ReadingDone):
        run.evaluate()
    undo()  # the full forecasts below are the package's own again
    assert run.failed is None and run.delivered == []  # no forecast reached the pipeline
    assert not issubclass(reader.ReadingDone, Exception)
    saved = json.loads((out / "model.json").read_text())
    assert saved["last_known_months"] == [131, 132, 145, 146, 147]  # asked for, and the run's own
    assert run.cfg["steps"] == [1, 2, 3, 4] and run.orchestrator.inference.config is run.cfg
    reader.check(out)
    for origin in (10, 24):
        want = month1_of_a_full_forecast(run.model, run.cfg, run.handler, origin)
        got = files(out, origin)
        order = np.argsort(CELL_IDS)
        for name in want:
            assert np.array_equal(got[name], want[name][:, :, order]), name


def test_undo_gives_the_package_its_own_functions_back(tmp_path):
    names = ("generate_prediction_frames", "generate_prediction_frames_streaming")
    before = [HydraNetInference.generate_posterior_samples]
    before += [getattr(InferenceOrchestrator, name) for name in names]
    undo = reader.install(tmp_path / "out", ["partition"])
    assert HydraNetInference.generate_posterior_samples is not before[0]
    undo()
    after = [HydraNetInference.generate_posterior_samples]
    after += [getattr(InferenceOrchestrator, name) for name in names]
    assert all(a is b for a, b in zip(before, after))


MAIN_PY = """
import sys
import test_reader
run = test_reader.Pipeline("nll_exp_nb")
if "--no-forecast" not in sys.argv:
    run.evaluate()
"""


@pytest.fixture
def model_folder(tmp_path, monkeypatch):
    (tmp_path / "main.py").write_text(MAIN_PY)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    own = [HydraNetInference.generate_posterior_samples]
    own += [InferenceOrchestrator.generate_prediction_frames]
    own += [InferenceOrchestrator.generate_prediction_frames_streaming]
    yield tmp_path
    HydraNetInference.generate_posterior_samples = own[0]
    InferenceOrchestrator.generate_prediction_frames = own[1]
    InferenceOrchestrator.generate_prediction_frames_streaming = own[2]


def test_the_script_runs_main_py_reads_and_checks(model_folder, capsys):
    """With a stand-in for the model's `main.py`. The real one, the pipeline and the manager
    around it are not run here."""
    environ = {"MONTH1_OUT": str(model_folder / "month1"), "MONTH1_MONTHS": "partition,131"}
    reader.main(["-r", "validation", "-e", "-sa"], environ)
    said = capsys.readouterr().out
    assert said.count("month 1 read") == 4 and said.count("CHECK PASSED") == 2
    assert sys.argv == ["main.py", "-r", "validation", "-e", "-sa"]
    saved = json.loads((model_folder / "month1/model.json").read_text())
    assert saved["last_known_months"] == [131, 145, 146, 147]


def test_the_script_fails_when_the_run_made_no_forecast(model_folder):
    environ = {"MONTH1_OUT": str(model_folder / "month1")}
    with pytest.raises(SystemExit, match="without a forecast"):
        reader.main(["-r", "validation", "-e", "--no-forecast"], environ)


@pytest.mark.parametrize(
    "argv,environ,words",
    [
        (["-r", "validation", "-e"], {}, "MONTH1_OUT"),
        (["-r", "validation", "-t", "-e"], {"MONTH1_OUT": "x"}, "no training"),
        (["-r", "validation", "-f"], {"MONTH1_OUT": "x"}, "evaluation"),
        (["--check"], {}, "usage"),
    ],
)
def test_the_script_refuses_other_arguments(model_folder, argv, environ, words):
    with pytest.raises(SystemExit, match=words):
        reader.main(argv, environ)
    assert not (model_folder / "x").exists()


# ------------------------------------------------- check_reader


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One tiny model: the reader's output, a record of its full forecast written by the
    December recorder itself, a record of the same forecast with the history one month late,
    and the data file with the recorded deaths."""
    top = tmp_path_factory.mktemp("run")
    cfg, counts = config("nll_exp_nb"), deaths()
    model = network(cfg)
    counts.set_index(["month_id", "priogrid_id"]).to_parquet(top / "deaths.parquet")
    reader.read(forecaster(model, cfg), volume(counts, cfg), [140, 141, 131], top / "reader")

    late = counts.copy()
    late["month_id"] += 1  # month m now holds what month m - 1 held
    late = pd.concat(
        [counts[counts["month_id"] == FIRST], late[late["month_id"] < FIRST + MONTHS]]
    )
    own, grid = HydraNetInference._draw_month, recorder.GRID_H
    recorder.GRID_H = H
    try:
        for name, data in (("record", counts), ("late", late)):
            recorder.install(top / name, top / "deaths.parquet")
            inference = forecaster(model, cfg)
            for origin in (19, 20, 22):
                inference.generate_posterior_samples(volume(data, cfg), origin=origin)
            HydraNetInference._draw_month = own
    finally:
        HydraNetInference._draw_month, recorder.GRID_H = own, grid
    assert len(list((top / "record").glob("origin*_t*.npz"))) == 3 * PASSES * PER_PASS
    return top


def copy_of(record, to):
    to.mkdir()
    for path in record.iterdir():
        (to / path.name).write_bytes(path.read_bytes())
    return to


def lines(capsys):
    said = capsys.readouterr().out.splitlines()
    return said, [line for line in said if line.endswith("FAIL")]


def test_a_record_of_the_same_model_agrees_with_the_reader(run, capsys):
    assert check_reader.main(run / "reader", run / "record", run / "deaths.parquet") == 0
    said, failed = lines(capsys)
    assert not failed
    assert "start months in both: [19, 20]; reader only: [10]; record only: [22]" in said
    # 2 start months x 3 passes x 3 types x 5 classes x 3 numbers, and no class without cells
    assert sum(line.endswith("PASS") and " cells, sum " in line for line in said) == 270
    assert not any("no cells" in line for line in said)
    assert said[-1] == "SUMMARY: 270 comparisons of cells, 0 lines failed"
    for label in check_reader.CLASSES:
        assert any(f"lr_os_best {label} shape:" in line for line in said)


def test_a_record_with_the_history_one_month_late_fails(run, capsys):
    assert check_reader.main(run / "reader", run / "late", run / "deaths.parquet") > 0
    said, failed = lines(capsys)
    for origin in (19, 20):
        for pass_ in range(PASSES):
            for number in ("mean", "shape", "gate"):
                assert any(
                    f"origin {origin} " in x and f"pass {pass_} " in x and f" {number}:" in x
                    for x in failed
                )
    assert said[0].endswith("PASS") and said[1].endswith("PASS") and said[2].endswith("PASS")


def test_a_record_with_two_passes_exchanged_fails_in_those_passes(run, tmp_path, capsys):
    record = copy_of(run / "record", tmp_path / "record")
    for k in range(PER_PASS):  # pass 0 <-> pass 2 of origin 20
        a, b = record / f"origin20_t{k}.npz", record / f"origin20_t{2 * PER_PASS + k}.npz"
        a.rename(record / "x.npz"), b.rename(a), (record / "x.npz").rename(b)
    assert check_reader.main(run / "reader", record, run / "deaths.parquet") > 0
    said, failed = lines(capsys)
    assert failed and all("origin 20 " in x and ("pass 0 " in x or "pass 2 " in x) for x in failed)
    for pass_ in (0, 2):
        for number in ("mean", "shape", "gate"):
            assert any(f"pass {pass_} " in x and f" {number}:" in x for x in failed)


def test_a_record_with_its_cells_in_another_order_fails(run, tmp_path, capsys):
    """The record is right in itself: its cells and its numbers are moved together."""
    record = copy_of(run / "record", tmp_path / "record")
    order = np.random.default_rng(0).permutation(len(LAND))
    rewrite(record / "cells.npz", lambda s: {n: a[order] for n, a in s.items()})
    for path in record.glob("origin*_t*.npz"):
        rewrite(path, lambda s: {n: a[:, :, order] for n, a in s.items()})
    assert check_reader.main(run / "reader", record, run / "deaths.parquet") > 0
    said, failed = lines(capsys)
    assert len(failed) == 1 and failed[0].startswith("cells: ") and "SUMMARY" in said[-1]
    assert "cannot be compared" in said[-1]


def test_cells_moved_without_their_numbers_fail_too(run, tmp_path, capsys):
    record = copy_of(run / "record", tmp_path / "record")
    for path in record.glob("origin*_t*.npz"):
        rewrite(path, lambda s: {n: np.roll(a, 1, axis=2) for n, a in s.items()})
    assert check_reader.main(run / "reader", record, run / "deaths.parquet") > 0
    assert len(lines(capsys)[1]) > 200


@pytest.mark.parametrize(
    "change,words",
    [
        (lambda m: m | {"trajectories_per_pass": 1}, "trajectories: "),
        (lambda m: m | {"family": "nb"}, "family: "),
    ],
)
def test_a_record_of_another_setup_fails(run, tmp_path, capsys, change, words):
    record = copy_of(run / "record", tmp_path / "record")
    saved = json.loads((record / "model.json").read_text())
    (record / "model.json").write_text(json.dumps(change(saved)))
    assert check_reader.main(run / "reader", record, run / "deaths.parquet") > 0
    assert any(line.startswith(words) for line in lines(capsys)[1])


def test_a_stopped_record_is_compared_in_the_passes_it_holds(run, tmp_path, capsys):
    record = copy_of(run / "record", tmp_path / "record")
    (record / f"origin20_t{2 * PER_PASS + 1}.npz").unlink()
    assert check_reader.main(run / "reader", record, run / "deaths.parquet") == 0
    said, _ = lines(capsys)
    assert any("pass 2: the record does not hold all its trajectories" in x for x in said)
    assert said[-1] == "SUMMARY: 225 comparisons of cells, 0 lines failed"


def test_no_start_month_in_both_fails(run, tmp_path, capsys):
    record = copy_of(run / "record", tmp_path / "record")
    for path in list(record.glob("origin19_t*.npz")) + list(record.glob("origin20_t*.npz")):
        path.unlink()
    assert check_reader.main(run / "reader", record, run / "deaths.parquet") > 0
    assert "nothing was compared" in lines(capsys)[0][-1]


def test_deaths_that_are_not_counts_or_not_there_are_refused(run, tmp_path):
    counts = pd.read_parquet(run / "deaths.parquet")
    np.log1p(counts).to_parquet(tmp_path / "log.parquet")
    with pytest.raises(SystemExit, match="does not hold counts"):
        check_reader.main(run / "reader", run / "record", tmp_path / "log.parquet")
    counts[counts.index.get_level_values("month_id") != 141].to_parquet(tmp_path / "short.parquet")
    with pytest.raises(SystemExit, match="lacks a recorded value"):
        check_reader.main(run / "reader", run / "record", tmp_path / "short.parquet")


def test_the_exit_status_says_whether_a_line_failed(run):
    command = [sys.executable, str(HERE / "check_reader.py"), str(run / "reader")]
    good = subprocess.run(
        [*command, str(run / "record"), str(run / "deaths.parquet")],
        capture_output=True,
        text=True,
    )
    bad = subprocess.run(
        [*command, str(run / "late"), str(run / "deaths.parquet")], capture_output=True, text=True
    )
    assert good.returncode == 0 and "0 lines failed" in good.stdout, good.stderr
    assert bad.returncode == 1 and "FAIL" in bad.stdout, bad.stderr


# ------------------------------------------------- check_reader: the numbers of one line


def exact(seed=0, n=400, low=-9.0, high=9.0):
    """Numbers as the network gives them, and what the reader and the record keep of them."""
    x = np.random.default_rng(seed).uniform(low, high, n)
    return x.astype(np.float32), x.astype(np.float16)


def test_float16_rounding_alone_never_exceeds_the_tolerance_and_comes_close_to_it():
    rng = np.random.default_rng(1)
    x = np.concatenate(
        [
            rng.uniform(-20, 20, 200_000),
            rng.normal(0, 1e-5, 20_000),  # around the smallest float16 steps
            2.0 ** rng.integers(-16, 5, 20_000)
            * (1 + rng.normal(0, 1e-4, 20_000)),  # powers of two
            [0.0],
        ]
    )
    a, b = x.astype(np.float32), x.astype(np.float16)
    share = np.abs(a.astype(float) - b.astype(float)) / check_reader.rounding(b, a)
    assert share.max() <= 1.0 and share.max() > 0.99
    assert check_reader.rounding(
        np.float16([5.0, 10.0]), np.float32([5.0, 10.0])
    ) == pytest.approx([2**-9, 2**-8], rel=1e-3)


def test_one_line_passes_on_rounding_alone_and_fails_on_one_cell_beyond_it():
    a, b = exact()
    said = check_reader.compare(a, b, np.exp, 0.0)
    assert said["ok"] and said["only_rounding"] and said["beyond"] == 0 and said["worst"] <= 1
    worst = np.argmax(np.abs(a))
    a[worst] += 3 * check_reader.rounding(b[worst : worst + 1], a[worst : worst + 1])[0]
    said = check_reader.compare(a, b, np.exp, 0.0)
    assert not said["ok"] and said["beyond"] == 1 and said["worst"] > 1
    # allowed for, it passes: the sum and the correlation are still within their limits
    assert check_reader.compare(a, b, np.exp, 0.05)["ok"]


def test_with_an_allowance_the_sum_and_the_correlation_decide():
    a, b = exact(low=0.0, high=3.0)
    shifted = (a.astype(np.float64) + 0.02).astype(np.float32)  # every mean 2% larger
    said = check_reader.compare(shifted, b, np.exp, 0.5)
    assert said["beyond"] == 0 and said["sum"] == pytest.approx(np.exp(0.02), rel=1e-3)
    assert said["correlation"] > 0.999 and not said["ok"]
    assert check_reader.compare((a.astype(np.float64) + 0.005).astype(np.float32), b, np.exp, 0.5)[
        "ok"
    ]
    noisy = (a + np.random.default_rng(2).normal(0, 0.1, len(a))).astype(np.float32)
    noisy -= np.float32(np.log(np.exp(noisy.astype(float)).sum() / np.exp(b.astype(float)).sum()))
    said = check_reader.compare(noisy, b, np.exp, 0.5)
    assert said["beyond"] == 0 and abs(said["sum"] - 1) < 0.01
    assert 0.9 < said["correlation"] < 0.999 and not said["ok"]


def test_an_infinity_must_be_on_both_sides():
    a, b = exact()
    a[:2], b[:2] = -np.inf, -np.inf  # a mean of exactly 0 in both
    said = check_reader.compare(a, b, np.exp, 0.0)
    assert said["ok"] and said["odd"] == 0
    a[0] = -20.0
    assert not check_reader.compare(a, b, np.exp, 0.0)["ok"]
    a[0], a[5] = -np.inf, np.nan
    said = check_reader.compare(a, b, np.exp, 0.0)
    assert not said["ok"] and said["odd"] == 1


def test_few_cells_or_no_spread_leave_the_correlation_out():
    a, b = exact(n=1)
    said = check_reader.compare(a, b, check_reader.chance, 0.0)
    assert said["correlation"] is None and said["ok"]
    same = np.full(5, 1.25, np.float32)
    assert check_reader.compare(same, same.astype(np.float16), np.exp, 0.0)["correlation"] is None
