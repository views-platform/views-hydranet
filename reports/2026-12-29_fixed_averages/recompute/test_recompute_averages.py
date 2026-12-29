"""Known answers for recompute_averages.py, on the reader's tiny models (CPU).

PYTHONPATH=<views-hydranet worktree> python -m pytest test_recompute_averages.py -q
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reader"))
import recompute_averages as again  # noqa: E402
import test_reader as tiny  # noqa: E402

from views_hydranet.train import training_engine as engine  # noqa: E402
from views_hydranet.utils.curriculum import CurriculumLearner  # noqa: E402
from views_hydranet.utils.volume_sampler import VolumeSampler  # noqa: E402

TRAIN_LAST = 144  # the data holds the months 121 to 150
WINDOWS = 6


def config(normalisation="batch"):
    return tiny.config("mse_identity_point", normalisation) | {
        "total_lessons": 10, "windows_per_lesson": 3, "bn_recal_windows": WINDOWS,
        "window_dim": 8, "min_events": 1, "max_events": 100, "sampling_strategy": "threshold",
        "slope_ratio": 0.75, "roof_ratio": 0.7, "min_ratio": 0.05, "max_ratio": 0.95,
        "weight_init": "xavier_norm", "learning_rate": 1e-3, "weight_decay": 0.1,
        "scheduler": "none", "clip_grad_norm": False,
        "loss_class": "weighted_bce", "loss_class_pos_weight": 2.0,
        "transformations": {"log1p": tiny.TYPES},
        "derivations": {"binary": [
            {"from": n, "to": "by_" + n[3:], "threshold": 0} for n in tiny.TYPES
        ]},
    }  # fmt: skip


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(again, "MAP_MONTHS", 5)

    def go(names, cfg=None, change=None, months=("145",)):
        cfg = cfg or config()
        model, counts = tiny.network(cfg), tiny.deaths()
        if change is not None:
            counts = change(counts)
        handler = tiny.volume(counts, cfg)
        inference = tiny.forecaster(model, cfg)
        weights = {n: t.clone() for n, t in model.state_dict().items()}
        out = tmp_path / f"out{len(list(tmp_path.iterdir()))}"
        again.variants(inference, handler, names, TRAIN_LAST, months, out, None, None)
        for n, t in model.state_dict().items():
            assert torch.equal(t, weights[n]), n  # the model is handed back as it was
        saved = {}
        for name in names:
            with np.load(out / name / "averages.npz") as f:
                saved[name] = {k: f[k] for k in f.files}
        return cfg, model, handler, out, saved

    return go


def the_packages_own(cfg, handler, planner_steps=None):
    """The package's routine itself, on a fresh copy of the same model."""
    model = tiny.network(cfg)
    training = handler.slice_time(0, TRAIN_LAST - tiny.FIRST + 1)
    _, criterion, optimizer, scheduler = engine.make(cfg, torch.device("cpu"))
    context = engine.TrainingContext(
        model, optimizer, scheduler, criterion[0], criterion[1], criterion[2], cfg,
        torch.device("cpu"),
    )  # fmt: skip
    planner = CurriculumLearner(cfg, training)
    asked = []
    if planner_steps is not None:
        own = planner.get_lesson
        planner.get_lesson = lambda w: asked.append(planner_steps[w]) or own(planner_steps[w])
    engine._recalibrate_bn(context, VolumeSampler(training, cfg), planner, cfg)
    return again.averages(model)


def same(saved, want):
    return all(np.array_equal(saved[f"new.{n}"], t.numpy()) for n, t in want.items())


def test_first_is_the_packages_own_routine_bit_for_bit(run):
    cfg, _, handler, out, saved = run(["first"])
    assert same(saved["first"], the_packages_own(cfg, handler))
    assert json.loads((out / "first/averages.json").read_text())["lesson_steps"] == [0, 5]


def quiet_in_the_east(counts):
    """Cells east of column 4 have deaths in every sixth month only, so the busy windows of the
    first lessons lie in the west and those of the last lessons anywhere."""
    counts.loc[(counts.col > 4) & (counts.month_id % 6 > 0), tiny.TYPES] = 0
    return counts


def test_late_is_the_same_routine_on_the_last_windows_of_the_training(run):
    cfg, _, handler, out, saved = run(["late"], change=quiet_in_the_east)
    last = list(range(30 - WINDOWS, 30))  # 10 lessons of 3 windows
    assert same(saved["late"], the_packages_own(cfg, handler, last))
    assert not same(saved["late"], the_packages_own(cfg, handler))
    said = json.loads((out / "late/averages.json").read_text())
    assert said["lesson_steps"] == [24, 29] and said["intensity_ratios"] == [0.05, 0.05]


def test_map_averages_every_month_of_the_whole_grid_with_equal_weight(run):
    cfg, model, handler, _, saved = run(["map"])
    x = handler.to_pytorch(torch.device("cpu"), include_identities=False)[:, :, :3]  # the types
    # the first layer's input is a convolution of the month itself; no memory, no dropout
    seen = []
    hook = model.bn_enc_conv0.register_forward_pre_hook(lambda m, i: seen.append(i[0]))
    state = model.init_hTtime(model.base, tiny.H, tiny.W)
    with torch.no_grad():
        for t in range(24):  # months 121 to 144
            state = model(x[:, t], state).h_next
    hook.remove()
    five = torch.cat(seen[-5:])
    mean = five.mean((2, 3)).mean(0)
    var = five.var((2, 3), unbiased=True).mean(0)
    assert np.allclose(saved["map"]["new.bn_enc_conv0.running_mean"], mean, atol=1e-5)
    assert np.allclose(saved["map"]["new.bn_enc_conv0.running_var"], var, rtol=1e-4)
    count = saved["map"]["new.bn_enc_conv0.num_batches_tracked"]
    assert count == 5 * cfg["n_posterior_samples"]


@pytest.mark.parametrize("name", again.VARIANTS)
def test_no_month_after_the_training_is_used(run, name):
    def later_months_changed(counts):
        counts.loc[counts.month_id > TRAIN_LAST, tiny.TYPES] *= 7
        return counts

    one, two = run([name])[4][name], run([name], change=later_months_changed)[4][name]
    assert all(np.array_equal(one[k], two[k]) for k in one)


def test_the_reader_reads_with_the_new_averages_and_all_variants_start_from_the_old(run):
    cfg, model, handler, out, saved = run(["map", "late"])
    alone = run(["late"])[4]["late"]
    assert all(np.array_equal(alone[k], saved["late"][k]) for k in alone)
    old = model.state_dict()
    for name in ("map", "late"):
        with torch.no_grad():
            model.load_state_dict(
                {n: torch.as_tensor(saved[name].get(f"new.{n}", t)) for n, t in old.items()}
            )
        want = tiny.month1_of_a_full_forecast(model, cfg, handler, 24)["z"]
        with np.load(out / name / "month1_origin24.npz") as f:
            assert np.array_equal(f["z"], want[:, :, np.argsort(tiny.CELL_IDS)])


def test_a_model_without_batch_normalisation_is_refused(run):
    with pytest.raises(SystemExit, match="only a batch-normalised model"):
        run(["late"], cfg=config("fixed"))


def test_a_changed_weight_stops_it(run, monkeypatch):
    own = again.on_map

    def leaky(inference, training):
        with torch.no_grad():
            next(inference.model.parameters()).add_(1e-3)
        return own(inference, training)

    monkeypatch.setattr(again, "on_map", leaky)
    with pytest.raises(RuntimeError, match="the weight .* changed"):
        run(["map"])


MAIN_PY = """
import test_reader, test_recompute_averages
test_reader.config = lambda body, own=test_reader.config: test_recompute_averages.config()
test_reader.Pipeline("mse_identity_point").evaluate()
"""


def test_the_script_takes_over_a_run_and_leaves_checked_folders(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(again, "MAP_MONTHS", 5)
    monkeypatch.setattr(tiny, "config", tiny.config)  # put back after main.py replaced it
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    (tmp_path / "main.py").write_text(MAIN_PY)
    monkeypatch.chdir(tmp_path)
    own_read = again.reader.read
    base = config()
    monkeypatch.setitem(globals(), "config", lambda *a: base)
    again.main(
        ["-r", "validation", "-e", "-sa"],
        {"AVERAGES": "late,map,first", "TRAIN_LAST": "144", "MONTH1_OUT": str(tmp_path / "o"),
         "MONTH1_MONTHS": "partition,131"},
    )  # fmt: skip
    assert again.reader.read is own_read
    said = capsys.readouterr().out
    assert said.count("CHECK PASSED") == 6  # by the reader, then from the files
    for name in again.VARIANTS:
        months = json.loads((tmp_path / "o" / name / "model.json").read_text())
        assert months["last_known_months"] == [131, 145, 146, 147]


@pytest.mark.parametrize(
    "change", [{"AVERAGES": "early"}, {"AVERAGES": ""}, {"TRAIN_LAST": ""}, {"MONTH1_OUT": ""}]
)
def test_wrong_settings_are_refused(tmp_path, change):
    good = {"AVERAGES": "late", "TRAIN_LAST": "144", "MONTH1_OUT": str(tmp_path / "o")}
    with pytest.raises(SystemExit):
        again.main(["-r", "validation", "-e"], good | change)
