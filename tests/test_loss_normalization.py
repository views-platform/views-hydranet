"""Loss normalisation from dry lessons, and the shared-trunk gradient probe (#729).

`loss_normalization='initial'` measures each task's mean per-step loss over
`loss_normalization_lessons` dry lessons, freezes the six numbers, and divides each task's loss by
its own number before the balancer combines them (RotoGrad, Javaloy & Valera, ICLR 2022, App.
C.1). `trajectory_shared_grad_probe` writes each task's gradient norm on the shared weights into
the trajectory CSV.

What these tests pin, each by running the real `training_loop` on a tiny synthetic world:
* off is unchanged: dividing by ones trains bit-identical weights to not dividing at all;
* the dry pass changes nothing it measures: weights, BatchNorm buffers and every RNG state are
  identical before and after it;
* the divisors are exactly the per-step losses training's own first lesson produces;
* each divisor lands on its own task: the probe's lesson-0 gradient norm for task i shrinks by
  exactly 1/divisor_i;
* the probe changes no weight;
* the config refuses the inert and impossible combinations.

The rig is a deliberate copy of `test_trajectory_log_end_to_end.py`'s, with three gate targets
added (the repo's WET-for-test-rigs precedent).
"""

from __future__ import annotations

import copy
import csv
import random

import numpy as np
import pytest
import torch

from views_hydranet.utils.volume_handler import VolumeHandler

# A grid twice the window size, so different seeds and different lessons draw DIFFERENT windows:
# with an 8x8 grid and an 8-cell window there is only one window, and no test could tell which
# sampler or lesson the dry pass used (independent guard audit, 2026-12-03).
T, H, W = 6, 16, 16
REG = ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"]
CLS = ["by_ged_sb", "by_ged_ns", "by_ged_os"]
FEATURES = REG + CLS
IDENTITY = ["month_id", "priogrid_gid"]
CHANNEL_MAP = IDENTITY + FEATURES
N_TASKS = len(REG) + len(CLS)

CONFIG = {
    "model": "HydraBNUNet06_LSTM4",
    "input_channels": len(FEATURES),
    "output_channels": 1,
    "regression_targets": REG,
    "classification_targets": CLS,
    "features": FEATURES,
    "steps": [1, 2],
    "total_lessons": 3,
    "windows_per_lesson": 2,
    "window_dim": 8,
    "np_seed": 42,
    "torch_seed": 42,
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "scheduler": "none",
    "body": "mse_softplus_point",
    "loss_class": "weighted_bce",
    "loss_class_pos_weight": 2.0,
    "clip_grad_norm": True,
    "random_flips": False,
    "diagnostic_visualizations": False,
    "total_hidden_channels": 8,
    # Dropout ON, so the RNG-restore property is exercised, not vacuous.
    "dropout_rate": 0.1,
    "weight_init": "xavier_uni",
    "min_events": 1,
    "sampling_strategy": "threshold",
    "min_ratio": 0.0,
    "max_ratio": 1.0,
    "slope_ratio": 0.5,
    "roof_ratio": 1.0,
    "identity_cols": IDENTITY,
    "spatial_cols": ["row", "col"],
    "time_col": "month_id",
    "id_col": "priogrid_gid",
    "transformations": {"identity": FEATURES},
    "derivations": {},
}


@pytest.fixture
def handler():
    rng = np.random.RandomState(42)
    data = rng.rand(T, H, W, len(CHANNEL_MAP)).astype(np.float32)
    for t in range(T):
        data[t, :, :, 0] = 500 + t
    for r in range(H):
        for c in range(W):
            data[:, r, c, 1] = 1 + r * W + c
    # Three very different target scales, as sb, ns and os are, so that one shared divisor could
    # not normalise all three and a swapped divisor shows.
    for k, scale in enumerate((1.0, 10.0, 100.0)):
        data[..., 2 + k] *= scale
        data[..., 5 + k] = (data[..., 2 + k] > 0.5 * scale).astype(np.float32)
    return VolumeHandler(
        data=data,
        axes=("T", "H", "W", "C"),
        channel_map=CHANNEL_MAP,
        time_col="month_id",
        id_col="priogrid_gid",
        spatial_cols=("row", "col"),
        identity_cols=tuple(IDENTITY),
        feature_cols=tuple(FEATURES),
    )


def _train(handler, tmp_path=None, **overrides):
    """Run the real `training_loop`; return (summary, trained model, CSV rows or None)."""
    from views_hydranet.train.training_engine import make, training_loop

    config = dict(CONFIG)
    config.update(overrides)
    if tmp_path is not None:
        config["trajectory_log_path"] = str(tmp_path / "trajectory.csv")
    device = torch.device("cpu")
    model, criterion, optimizer, scheduler = make(config, device)
    summary = training_loop(config, model, criterion, optimizer, scheduler, handler, device)
    rows = None
    if tmp_path is not None:
        with open(config["trajectory_log_path"], newline="") as fh:
            rows = list(csv.DictReader(fh))
    return summary, model, rows


def _same_state(a, b) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


# ── off is unchanged ─────────────────────────────────────────────────────────────────────────


def test_dividing_by_ones_trains_bit_identical_weights(handler, monkeypatch):
    """The division path, with every divisor 1.0, must not change a single weight.

    If anything besides the division differed between the two paths (an extra forward, a moved
    RNG, a reordered sum), the weights would differ here.
    """
    from views_hydranet.train import training_engine

    _, plain, _ = _train(handler)
    monkeypatch.setattr(
        training_engine, "_measure_loss_scale", lambda ctx, h, cfg: torch.ones(N_TASKS)
    )
    _, ones, _ = _train(handler, loss_normalization="initial", loss_normalization_lessons=1)
    assert _same_state(plain, ones)


def test_normalisation_changes_training(handler):
    """With real divisors the run must differ: an inert switch would look like a null result."""
    _, plain, _ = _train(handler)
    _, normed, _ = _train(handler, loss_normalization="initial", loss_normalization_lessons=1)
    assert not _same_state(plain, normed)


def test_the_summary_records_the_divisors_and_none_without(handler):
    off, _, _ = _train(handler)
    on, _, _ = _train(handler, loss_normalization="initial", loss_normalization_lessons=1)
    assert off["loss_scale"] is None
    assert len(on["loss_scale"]) == N_TASKS
    assert all(np.isfinite(on["loss_scale"])) and all(v > 0 for v in on["loss_scale"])


# ── the dry pass changes nothing ─────────────────────────────────────────────────────────────


def test_the_dry_pass_leaves_weights_buffers_and_every_rng_untouched(handler):
    from views_hydranet.train.training_engine import TrainingContext, _measure_loss_scale, make

    config = dict(CONFIG, loss_normalization="initial", loss_normalization_lessons=2)
    device = torch.device("cpu")
    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)
    model, (crit_reg, crit_cls, mtl), optimizer, scheduler = make(config, device)
    before = copy.deepcopy(model)
    rng_torch, rng_np, rng_py = torch.get_rng_state(), np.random.get_state(), random.getstate()
    ctx = TrainingContext(model, optimizer, scheduler, crit_reg, crit_cls, mtl, config, device)

    scale = _measure_loss_scale(ctx, handler, config)

    assert scale.shape == (N_TASKS,)
    assert _same_state(before, model), "the dry pass moved a weight or a BatchNorm buffer"
    assert torch.equal(torch.get_rng_state(), rng_torch)
    after_np = np.random.get_state()
    assert after_np[0] == rng_np[0] and np.array_equal(after_np[1], rng_np[1])
    assert after_np[2:] == rng_np[2:]
    assert random.getstate() == rng_py


def test_a_zero_dry_loss_is_refused(handler, monkeypatch):
    """A task whose dry loss is 0 cannot be normalised by it; dividing would produce inf."""
    from views_hydranet.train import training_engine

    real_train = training_engine.train

    def zero_one_task(*args, **kwargs):
        out = real_train(*args, **kwargs)
        out["per_task"] = out["per_task"].clone()
        out["per_task"][2] = 0.0
        return out

    monkeypatch.setattr(training_engine, "train", zero_one_task)
    with pytest.raises(RuntimeError, match="finite and positive"):
        _train(handler, loss_normalization="initial", loss_normalization_lessons=1)


# ── the divisors are what training's first lesson sees ───────────────────────────────────────


def test_each_divisor_is_lesson_zeros_own_per_step_loss(handler, tmp_path):
    """One dry lesson must measure exactly the windows, and dropout masks, lesson 0 trains on.

    Lesson 0's CSV value for a task is the mean over its windows of the window SUM over steps;
    the divisor is the mean PER STEP. With every window the same length, they differ by exactly
    that length, for all six tasks. A divisor from other windows, other dropout masks, another
    task, or a per-window rather than per-step mean breaks the equality.
    """
    summary, _, rows = _train(
        handler, tmp_path, loss_normalization="initial", loss_normalization_lessons=1
    )
    lesson0 = rows[0]
    cols = [f"loss/body/{n}" for n in REG] + [f"loss/gate/{n}" for n in CLS]
    measured = [float(lesson0[c]) for c in cols]
    ratios = [m / s for m, s in zip(measured, summary["loss_scale"])]
    assert ratios == pytest.approx([_steps_per_window(handler)] * N_TASKS, rel=1e-5)


def _steps_per_window(handler) -> int:
    """How many supervised steps one training window of this rig has: its months minus one.

    Counted from the sampled window's own time axis, not from the code under test.
    """
    from views_hydranet.utils.curriculum import CurriculumLearner
    from views_hydranet.utils.volume_sampler import VolumeSampler

    config = dict(CONFIG)
    target, threshold = CurriculumLearner(config, handler).get_lesson(0)
    batch, _ = VolumeSampler(handler, config).get_batch(target, threshold, batch_size=1)
    months = batch[0].to_pytorch(torch.device("cpu"), include_identities=False).shape[1]
    assert months > 2, "the rig's window is too short to tell a per-step from a per-window mean"
    return months - 1


# ── each divisor lands on its own task ───────────────────────────────────────────────────────


def test_the_probe_sees_each_task_shrink_by_exactly_its_own_divisor(handler, tmp_path):
    """At lesson 0 nothing has been updated, so the only change normalisation makes to task i's
    shared-trunk gradient is the factor 1/divisor_i. A divisor applied to the wrong task, or
    multiplied, or applied only to bodies, breaks this per task.
    """
    off_dir, on_dir = tmp_path / "off", tmp_path / "on"
    off_dir.mkdir()
    on_dir.mkdir()
    _, _, off = _train(handler, off_dir, trajectory_shared_grad_probe=True)
    summary, _, on = _train(
        handler,
        on_dir,
        trajectory_shared_grad_probe=True,
        loss_normalization="initial",
        loss_normalization_lessons=1,
    )
    cols = [f"shared_grad/body/{n}" for n in REG] + [f"shared_grad/gate/{n}" for n in CLS]
    for col, divisor in zip(cols, summary["loss_scale"]):
        assert float(on[0][col]) == pytest.approx(float(off[0][col]) / divisor, rel=1e-4), col


# ── the probe ────────────────────────────────────────────────────────────────────────────────


def test_the_probe_changes_no_weight(handler, tmp_path):
    _, without, _ = _train(handler, tmp_path)
    _, with_probe, _ = _train(handler, tmp_path, trajectory_shared_grad_probe=True)
    assert _same_state(without, with_probe)


def test_the_probe_writes_one_finite_positive_norm_per_task_per_lesson(handler, tmp_path):
    _, _, rows = _train(handler, tmp_path, trajectory_shared_grad_probe=True)
    cols = [f"shared_grad/body/{n}" for n in REG] + [f"shared_grad/gate/{n}" for n in CLS]
    assert len(rows) == CONFIG["total_lessons"]
    assert list(rows[0].keys())[-N_TASKS:] == cols
    for row in rows:
        values = [float(row[c]) for c in cols]
        assert all(np.isfinite(values)) and all(v > 0 for v in values)


def test_without_the_probe_there_are_no_probe_columns(handler, tmp_path):
    _, _, rows = _train(handler, tmp_path)
    assert not any(k.startswith("shared_grad/") for k in rows[0])


def test_the_shared_weights_exclude_every_private_decoder():
    from views_hydranet.train.training_engine import _shared_parameters, make

    model, _, _, _ = make(dict(CONFIG), torch.device("cpu"))
    shared = [n for n, _ in _shared_parameters(model)]
    assert shared, "the shared trunk must not be empty"
    assert not any("_reg" in n or "_class" in n for n in shared)
    assert any(n.startswith("enc_conv0") for n in shared)
    assert any(n.startswith("bottleneck_conv") for n in shared)
    private = [n for n, _ in model.named_parameters() if n not in shared]
    assert any("head1_reg" in n for n in private) and any("head3_class" in n for n in private)


# ── config ───────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def valid(valid_config_dict):
    return dict(valid_config_dict)


def test_initial_without_a_lesson_count_is_refused(valid):
    from pydantic import ValidationError

    from views_hydranet.utils.config_initializer import HydraNetConfig

    valid["loss_normalization"] = "initial"
    with pytest.raises(ValidationError, match="needs loss_normalization_lessons"):
        HydraNetConfig(**valid)


def test_a_lesson_count_without_initial_is_refused_as_inert(valid):
    from pydantic import ValidationError

    from views_hydranet.utils.config_initializer import HydraNetConfig

    valid["loss_normalization_lessons"] = 10
    with pytest.raises(ValidationError, match="does not read it"):
        HydraNetConfig(**valid)


def test_the_probe_without_a_trajectory_file_is_refused(valid):
    from pydantic import ValidationError

    from views_hydranet.utils.config_initializer import HydraNetConfig

    valid["trajectory_shared_grad_probe"] = True
    valid.pop("trajectory_log_path", None)
    with pytest.raises(ValidationError, match="trajectory_log_path is not set"):
        HydraNetConfig(**valid)


def test_an_unknown_normalisation_is_refused(valid):
    from pydantic import ValidationError

    from views_hydranet.utils.config_initializer import HydraNetConfig

    valid["loss_normalization"] = "moving_average"
    with pytest.raises(ValidationError):
        HydraNetConfig(**valid)


def test_initial_with_a_lesson_count_is_accepted_and_the_default_is_none(valid):
    from views_hydranet.utils.config_initializer import HydraNetConfig

    assert HydraNetConfig(**valid).loss_normalization == "none"
    valid["loss_normalization"] = "initial"
    valid["loss_normalization_lessons"] = 10
    cfg = HydraNetConfig(**valid)
    assert (cfg.loss_normalization, cfg.loss_normalization_lessons) == ("initial", 10)


# ── added after the independent guard audit (2026-12-03) ─────────────────────────────────────


def test_the_dry_pass_restores_the_global_rngs_even_when_it_draws_from_them(handler, monkeypatch):
    """Nothing in the dry pass draws from the global numpy or python generators today, so a test
    that only compares states before and after cannot fail. Force a draw inside the pass: the
    states must still come back unchanged."""
    from views_hydranet.train import training_engine
    from views_hydranet.train.training_engine import TrainingContext, _measure_loss_scale, make

    real_train = training_engine.train

    def drawing_train(*args, **kwargs):
        np.random.rand()
        random.random()
        torch.rand(1)
        return real_train(*args, **kwargs)

    config = dict(CONFIG, loss_normalization="initial", loss_normalization_lessons=1)
    device = torch.device("cpu")
    model, (crit_reg, crit_cls, mtl), optimizer, scheduler = make(config, device)
    ctx = TrainingContext(model, optimizer, scheduler, crit_reg, crit_cls, mtl, config, device)
    rng_torch, rng_np, rng_py = torch.get_rng_state(), np.random.get_state(), random.getstate()
    monkeypatch.setattr(training_engine, "train", drawing_train)

    _measure_loss_scale(ctx, handler, config)

    assert torch.equal(torch.get_rng_state(), rng_torch)
    after_np = np.random.get_state()
    assert after_np[0] == rng_np[0] and np.array_equal(after_np[1], rng_np[1])
    assert after_np[2:] == rng_np[2:]
    assert random.getstate() == rng_py


def test_the_dry_pass_runs_without_training_augmentation(handler, monkeypatch):
    from views_hydranet.train import training_engine

    real_train = training_engine.train
    seen = []

    def recording_train(*args, **kwargs):
        if args[2] is None:  # the dry pass passes no progress bar; training does
            seen.append(kwargs.get("training_augmentation", True))
        return real_train(*args, **kwargs)

    monkeypatch.setattr(training_engine, "train", recording_train)
    _train(handler, loss_normalization="initial", loss_normalization_lessons=1)
    assert seen and not any(seen)


def test_the_windows_differ_between_lessons_in_this_rig(handler):
    """The precondition that makes the divisor test able to tell lessons and samplers apart."""
    from views_hydranet.utils.curriculum import CurriculumLearner
    from views_hydranet.utils.volume_sampler import VolumeSampler

    config = dict(CONFIG)
    planner, sampler = CurriculumLearner(config, handler), VolumeSampler(handler, config)
    windows = []
    for w in range(4):
        target, threshold = planner.get_lesson(w)
        batch, _ = sampler.get_batch(target, threshold, batch_size=1)
        windows.append(batch[0].to_pytorch(torch.device("cpu"), include_identities=False))
    assert any(not torch.equal(windows[0], x) for x in windows[1:])


def test_an_infinite_dry_loss_is_refused(handler, monkeypatch):
    from views_hydranet.train import training_engine

    real_train = training_engine.train

    def inf_one_task(*args, **kwargs):
        out = real_train(*args, **kwargs)
        out["per_task"] = out["per_task"].clone()
        out["per_task"][4] = float("inf")
        return out

    monkeypatch.setattr(training_engine, "train", inf_one_task)
    with pytest.raises(RuntimeError, match="finite and positive"):
        _train(handler, loss_normalization="initial", loss_normalization_lessons=1)


def test_a_dry_pass_with_no_steps_is_refused(handler, monkeypatch):
    from views_hydranet.train import training_engine

    real_train = training_engine.train

    def no_steps(*args, **kwargs):
        out = real_train(*args, **kwargs)
        out["n_steps"] = 0
        return out

    monkeypatch.setattr(training_engine, "train", no_steps)
    with pytest.raises(RuntimeError, match="measured nothing"):
        _train(handler, loss_normalization="initial", loss_normalization_lessons=1)


def test_the_probe_measures_on_the_shared_weights(handler, tmp_path, monkeypatch):
    """The probe must take its parameter set from `_shared_parameters`: replacing that set with
    only the encoder's first layer must change every probe value."""
    from views_hydranet.train import training_engine

    _, _, full = _train(handler, tmp_path, trajectory_shared_grad_probe=True)
    real = training_engine._shared_parameters
    monkeypatch.setattr(
        training_engine,
        "_shared_parameters",
        lambda model: [(n, p) for n, p in real(model) if n.startswith("enc_conv0")],
    )
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    _, _, sub = _train(handler, sub_dir, trajectory_shared_grad_probe=True)
    cols = [f"shared_grad/body/{n}" for n in REG] + [f"shared_grad/gate/{n}" for n in CLS]
    for col in cols:
        assert float(sub[0][col]) < float(full[0][col]), col


def test_a_bn_recalibration_pass_does_not_measure_divisors(handler, tmp_path, monkeypatch):
    """A `bn_recal_from` pass trains nothing, so it must not run the dry pass."""
    from views_hydranet.train import training_engine
    from views_hydranet.train.training_engine import make

    config = dict(CONFIG)
    model, _, _, _ = make(config, torch.device("cpu"))
    artifact = tmp_path / "m.pt"
    torch.save(model.state_dict(), artifact)

    def must_not_run(*args, **kwargs):
        raise AssertionError("the dry pass ran on a BN-recalibration pass")

    monkeypatch.setattr(training_engine, "_measure_loss_scale", must_not_run)
    summary, _, _ = _train(
        handler,
        bn_recal_from=str(artifact),
        loss_normalization="initial",
        loss_normalization_lessons=1,
    )
    assert summary["loss_scale"] is None


def test_zero_dry_lessons_is_refused(valid):
    from pydantic import ValidationError

    from views_hydranet.utils.config_initializer import HydraNetConfig

    valid["loss_normalization"] = "initial"
    valid["loss_normalization_lessons"] = 0
    with pytest.raises(ValidationError):
        HydraNetConfig(**valid)


# ── the fixed-window check (#729, 2026-12-03) ────────────────────────────────────────────────

FIXED_COLS = [f"fixed/body/{n}" for n in REG] + [f"fixed/gate/{n}" for n in CLS]


def test_fixed_window_losses_do_not_move_when_nothing_learns(handler, tmp_path):
    """With a learning rate of 0 the weights never change, so the same windows with the same
    seeded dropout must give exactly the same losses every lesson. Windows redrawn per lesson, or
    dropout drawn from training's RNG, would make them differ."""
    _, _, rows = _train(handler, tmp_path, learning_rate=0.0, trajectory_fixed_windows=3)
    first = [float(rows[0][c]) for c in FIXED_COLS]
    for row in rows[1:]:
        assert [float(row[c]) for c in FIXED_COLS] == first


def test_fixed_window_losses_move_when_the_model_learns(handler, tmp_path):
    _, _, rows = _train(handler, tmp_path, learning_rate=1e-2, trajectory_fixed_windows=3)
    first = [float(rows[0][c]) for c in FIXED_COLS]
    last = [float(rows[-1][c]) for c in FIXED_COLS]
    assert first != last


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        # Flips draw from the global numpy generator, and switching the post-training BN
        # recalibration off keeps any BatchNorm move visible: without these two, a check that
        # failed to restore numpy, or ran on the real model, left the weights equal anyway
        # (independent guard audit, 2026-12-03).
        {"random_flips": True, "bn_recalibrate": False},
    ],
)
def test_the_fixed_window_check_changes_no_weight(handler, tmp_path, overrides):
    _, without, _ = _train(handler, tmp_path, **overrides)
    _, with_check, _ = _train(handler, tmp_path, trajectory_fixed_windows=3, **overrides)
    assert _same_state(without, with_check)


def test_lesson_zeros_fixed_values_are_each_tasks_per_step_loss_on_those_windows(
    handler, tmp_path
):
    """Pinned to an independent measurement: the untrained model, the same windows, the same
    seeded dropout, each task's loss summed over the windows and divided by their total steps.
    Values in the wrong column, totals, or per-window means break the equality."""
    from views_hydranet.infrastructure.reproducibility_gate import ReproducibilityGate
    from views_hydranet.train.training_engine import (
        TrainingContext,
        _fixed_windows,
        make,
        train,
        training_loop,
    )

    config = dict(CONFIG, trajectory_fixed_windows=3)
    config["trajectory_log_path"] = str(tmp_path / "trajectory.csv")
    device = torch.device("cpu")
    model, criterion, optimizer, scheduler = make(config, device)
    untrained = copy.deepcopy(model)

    windows = _fixed_windows(handler, config, 3)
    ctx = TrainingContext(untrained, optimizer, scheduler, *criterion, config, device)
    ReproducibilityGate.lock_entropy(np_seed=config["torch_seed"], torch_seed=config["torch_seed"])
    total, steps = None, 0
    with torch.no_grad():
        for window in windows:
            out = train(ctx, window, None, stage_label="", training_augmentation=False)
            total = out["per_task"].clone() if total is None else total + out["per_task"]
            steps += out["n_steps"]
    expected = (total / steps).tolist()

    training_loop(config, model, criterion, optimizer, scheduler, handler, device)
    with open(config["trajectory_log_path"], newline="") as fh:
        row0 = next(csv.DictReader(fh))
    assert [float(row0[c]) for c in FIXED_COLS] == pytest.approx(expected, rel=1e-5)


def test_fixed_window_columns_are_written_finite_and_positive(handler, tmp_path):
    _, _, rows = _train(handler, tmp_path, trajectory_fixed_windows=2)
    assert list(rows[0].keys())[-N_TASKS:] == FIXED_COLS
    for row in rows:
        values = [float(row[c]) for c in FIXED_COLS]
        assert all(np.isfinite(values)) and all(v > 0 for v in values)


def test_fixed_windows_are_k_windows_spread_from_the_first_step_to_the_last(handler, monkeypatch):
    from views_hydranet.train import training_engine

    steps_drawn = []
    real_get_lesson = training_engine.CurriculumLearner.get_lesson

    def recording(self, step):
        steps_drawn.append(step)
        return real_get_lesson(self, step)

    monkeypatch.setattr(training_engine.CurriculumLearner, "get_lesson", recording)
    windows = training_engine._fixed_windows(handler, dict(CONFIG), 3)
    total = CONFIG["total_lessons"] * CONFIG["windows_per_lesson"]
    assert len(windows) == 3
    assert steps_drawn[0] == 0 and steps_drawn[-1] == total - 1
    gaps = np.diff(steps_drawn)
    assert gaps.max() - gaps.min() <= 1, f"not evenly spread: {steps_drawn}"


def test_passes_that_measure_without_training_log_nothing_to_wandb(handler, tmp_path, monkeypatch):
    """Only real training windows may reach W&B: the dry lessons and the fixed-window check
    must not log their windows as training steps."""
    from views_hydranet.train import training_engine

    calls = []
    monkeypatch.setattr(training_engine, "train_log", lambda *a, **k: calls.append(1))
    _train(
        handler,
        tmp_path,
        loss_normalization="initial",
        loss_normalization_lessons=2,
        trajectory_fixed_windows=3,
    )
    assert len(calls) == CONFIG["total_lessons"] * CONFIG["windows_per_lesson"]


def test_fixed_windows_without_a_trajectory_file_are_refused(valid):
    from pydantic import ValidationError

    from views_hydranet.utils.config_initializer import HydraNetConfig

    valid["trajectory_fixed_windows"] = 3
    valid.pop("trajectory_log_path", None)
    with pytest.raises(ValidationError, match="trajectory_log_path is not set"):
        HydraNetConfig(**valid)


def test_zero_fixed_windows_are_refused(valid):
    from pydantic import ValidationError

    from views_hydranet.utils.config_initializer import HydraNetConfig

    valid["trajectory_fixed_windows"] = 0
    valid["trajectory_log_path"] = "/tmp/x.csv"
    with pytest.raises(ValidationError):
        HydraNetConfig(**valid)
