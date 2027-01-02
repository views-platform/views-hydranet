"""The averages and spreads of the normalisation layers are measured once, before the first
lesson, and never move again (ADR-084, #865).

What a layer is measured on must be what it receives when training starts, on clean windows, with
dropout on as in forecasting (ADR-057), and measuring must not change what training draws.
"""

from __future__ import annotations

import hashlib
import json
import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.conftest import config_3target  # noqa: E402
from views_hydranet.architectures.fixed_norm import NORMALISATION_EPS, FixedNorm2d  # noqa: E402
from views_hydranet.architectures.locked_dropout import LockedDropout  # noqa: E402
from views_hydranet.train import training_engine as te  # noqa: E402
from views_hydranet.train.fixed_normalisation import measure_normalisation  # noqa: E402
from views_hydranet.train.train_model import train_model_artifact  # noqa: E402
from views_hydranet.utils.curriculum import CurriculumLearner  # noqa: E402
from views_hydranet.utils.model_artifact_fetcher import ModelArtifactFetcher  # noqa: E402
from views_hydranet.utils.volume_handler import VolumeHandler  # noqa: E402
from views_hydranet.utils.volume_sampler import VolumeSampler  # noqa: E402

from .conftest import loop_config, loop_handler  # noqa: E402

CPU = torch.device("cpu")


def _wide_handler(cfg):
    """A grid wider than the window, about half of its cell-months empty and the rest all
    different, so that two windows, or a window and its mirror image, are not the same numbers."""
    rng = np.random.default_rng(1)
    data = rng.random((5, 12, 12, 4)) * (rng.random((5, 12, 12, 4)) < 0.5)
    data[..., 0] = np.arange(101, 106).reshape(-1, 1, 1)
    return VolumeHandler(
        data=data,
        axes=("T", "H", "W", "C"),
        channel_map=["t", "lr_f1", "lr_f2", "lr_f3"],
        time_col="t",
        id_col="i",
        spatial_cols=["y", "x"],
        identity_cols=["t", "i"],
        feature_cols=["lr_f1", "lr_f2", "lr_f3"],
        config=cfg,
    )


def _rig(**overrides):
    """(config, model, training context, data) just before the first lesson."""
    cfg = loop_config(**overrides)
    model, criterion, optimizer, scheduler = te.make(cfg, CPU)
    ctx = te.TrainingContext(model, optimizer, scheduler, *criterion, cfg, CPU)
    return cfg, model, ctx, _wide_handler(cfg)


def _layers(model) -> dict[str, FixedNorm2d]:
    return {n: m for n, m in model.named_modules() if isinstance(m, FixedNorm2d)}


def _numbers(model) -> dict[str, torch.Tensor]:
    return {
        f"{name}.{buffer}": getattr(layer, buffer).clone()
        for name, layer in _layers(model).items()
        for buffer in ("mean", "spread")
    }


def _windows_by_hand(cfg, handler):
    """30 windows at lessons spread evenly from the first to the last, from a sampler and a
    planner of their own. Fewer when the training is shorter than 30 windows."""
    total = cfg["total_lessons"] * cfg["windows_per_lesson"]
    steps = sorted({int(round(step)) for step in np.linspace(0, total - 1, 30)})
    sampler, planner = VolumeSampler(handler, cfg), CurriculumLearner(cfg, handler)
    return [sampler.get_batch(*planner.get_lesson(step), batch_size=1)[0][0] for step in steps]


def _run_through(ctx, windows):
    with torch.no_grad():
        for window in windows:
            te.train(
                ctx, window, None, stage_label="", training_augmentation=False, log_steps=False
            )


def _train(cfg, handler=None, monkeypatch=None, at_first_lesson=None):
    """A complete short run of the real loop. ``at_first_lesson(model)`` is called when the first
    training window starts (gradients on; the measuring runs without)."""
    made = te.make(cfg, CPU)
    if at_first_lesson is not None:
        real, called = te.train, []

        def train(ctx, *args, **kwargs):
            if torch.is_grad_enabled() and not called:
                called.append(1)
                at_first_lesson(ctx.model)
            return real(ctx, *args, **kwargs)

        monkeypatch.setattr(te, "train", train)
    summary = te.training_loop(cfg, *made, handler or loop_handler(cfg), CPU)
    return made[0], summary


# ── 🟩 what is measured ─────────────────────────────────────────────────────────────────────


def test_the_first_layers_numbers_are_the_average_and_spread_of_its_inputs():
    """By hand from what the first convolution gives, month by month, over the measuring windows.
    40 lessons, so the 30 windows are 30 different ones."""
    cfg, model, ctx, handler = _rig(total_lessons=40)
    record = te._measure_normalisation(ctx, handler, cfg)

    windows = _windows_by_hand(cfg, handler)
    assert record["windows"] == len(windows) == 30
    seen = []
    hook = model.enc_conv0.register_forward_hook(lambda _m, _i, out: seen.append(out.double()))
    _run_through(ctx, windows)
    hook.remove()
    assert len(seen) == 30 * (handler.shape[0] - 1)
    inputs = torch.cat(seen)
    mean = inputs.mean(dim=(0, 2, 3))
    variance = ((inputs - mean[None, :, None, None]) ** 2).mean(dim=(0, 2, 3))

    layer = model.bn_enc_conv0
    assert torch.allclose(layer.mean.double(), mean, rtol=1e-5, atol=1e-7)
    assert torch.allclose(layer.spread.double(), torch.sqrt(variance + 1e-5), rtol=1e-5, atol=1e-7)
    assert not torch.allclose(layer.spread, torch.ones_like(layer.spread), atol=1e-2)


@pytest.mark.parametrize("name", ["HydraBNUNet06_LSTM4", "DualStream"])
def test_after_measuring_every_layer_gives_average_zero_and_the_expected_variance(name):
    """Each layer is measured with the layers before it already fixed. So when the same windows
    go through the finished network (dropout off), every layer gives, per channel over all cells,
    months and windows, average 0 and variance v / (v + eps), v being the variance it measured.
    Numbers written into the layers only after all passes would be right for the first layer and
    wrong for every layer that reads another one."""
    cfg, model, ctx, handler = _rig(model=name, dropout_rate=0.0, total_lessons=6)
    te._measure_normalisation(ctx, handler, cfg)

    outputs = {n: [] for n in _layers(model)}
    hooks = [
        layer.register_forward_hook(lambda _m, _i, out, n=n: outputs[n].append(out.double()))
        for n, layer in _layers(model).items()
    ]
    _run_through(ctx, _windows_by_hand(cfg, handler))
    for hook in hooks:
        hook.remove()

    assert len(outputs) == (18 if name == "DualStream" else 15)
    for layer_name, layer in _layers(model).items():
        out = torch.cat(outputs[layer_name])
        average = out.mean(dim=(0, 2, 3))
        variance = out.var(dim=(0, 2, 3), unbiased=False)
        measured = layer.spread.double() ** 2 - NORMALISATION_EPS
        assert torch.allclose(average, torch.zeros_like(average), atol=1e-4), layer_name
        assert torch.allclose(
            variance, measured / (measured + NORMALISATION_EPS), rtol=1e-3, atol=1e-5
        ), layer_name


def test_measuring_runs_clean_windows_with_dropout_on(monkeypatch):
    """No flips, no input noise; dropout as in forecasting (ADR-057)."""
    flips, dropout, noise = [], set(), []
    real_flip, real_sequence = VolumeHandler.flip, te._process_sequence

    def measuring() -> bool:
        return not torch.is_grad_enabled()

    def flip(self, axis):
        flips.append(measuring())
        return real_flip(self, axis)

    def sequence(*args, **kwargs):
        noise.append((measuring(), kwargs["input_noise_dropout"]))
        return real_sequence(*args, **kwargs)

    monkeypatch.setattr(VolumeHandler, "flip", flip)
    monkeypatch.setattr(te, "_process_sequence", sequence)
    cfg = loop_config(
        random_flips=True, input_noise_dropout=0.5, total_lessons=8, windows_per_lesson=2
    )
    made = te.make(cfg, CPU)
    for module in made[0].modules():
        if isinstance(module, LockedDropout):
            module.register_forward_pre_hook(
                lambda m, _x: dropout.add(m.training) if measuring() else None
            )
    te.training_loop(cfg, *made, _wide_handler(cfg), CPU)
    assert set(noise) == {(True, None), (False, 0.5)}
    assert flips and not any(flips), "training flipped its windows and measuring did not"
    assert dropout == {True}


def _measure_one(x: torch.Tensor):
    net = torch.nn.Sequential(FixedNorm2d(x.shape[1]))
    return net[0], measure_normalisation(net, (("0",),), lambda: net(x))["layers"]["0"]


def test_a_small_spread_on_a_large_average_is_measured():
    """In float32 the sums would lose it."""
    x = 1000 + 0.1 * torch.randn(1, 1, 64, 64, generator=torch.Generator().manual_seed(1))
    layer, _ = _measure_one(x)
    assert float(layer.spread[0]) == pytest.approx(float(x.double().std()), rel=2e-3)


def test_the_extra_step_of_the_pushforward_is_not_measured():
    """It feeds the network its own output, which is not what the first lesson starts on."""
    counts = {
        "body": "nll_softplus_nb",
        "features": ["lr_f1", "lr_f2", "lr_f3"],
        "input_channels": 3,
        "ss_feedback": "mean",
        "forecast_composition": "soft_gate",
    }
    numbers = []
    for weight in (0.0, 1.0):
        cfg, model, ctx, handler = _rig(pushforward_weight=weight, **counts)
        torch.manual_seed(5)
        te._measure_normalisation(ctx, handler, cfg)
        numbers.append(_numbers(model))
    for key, value in numbers[0].items():
        assert torch.equal(numbers[1][key], value), key


# ── 🟩 measuring does not disturb training ──────────────────────────────────────────────────


def _numpy_state() -> tuple:
    name, key, position, has_gauss, cached = np.random.get_state()
    return name, key.tobytes(), position, has_gauss, cached


def test_measuring_leaves_the_random_generators_where_they_were(monkeypatch):
    """All three: torch's (dropout draws from it), numpy's and Python's. Nothing in today's pass
    draws from the last two, so the pass is made to: a restore left out would never show."""
    real, drawn = te.train, []

    def train(*args, **kwargs):
        drawn.append((np.random.rand(), random.random()))
        return real(*args, **kwargs)

    monkeypatch.setattr(te, "train", train)
    cfg, _, ctx, handler = _rig()
    torch.manual_seed(5)
    np.random.seed(5)
    random.seed(5)
    before = torch.get_rng_state(), _numpy_state(), random.getstate()
    te._measure_normalisation(ctx, handler, cfg)
    assert drawn
    assert torch.equal(torch.get_rng_state(), before[0])
    assert (_numpy_state(), random.getstate()) == before[1:]


def test_the_generators_of_the_gpu_are_put_back_too(monkeypatch):
    back = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: ["as it was"])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", back.append)
    with te._random_states_kept():
        pass
    assert back == [["as it was"]]


def test_a_measuring_pass_draws_no_picture_and_records_nothing():
    cfg, model, ctx, _ = _rig()
    ctx.viz, ctx.forensics, ctx.loss_scale = object(), object(), torch.ones(6)
    quiet = te._silent_context(ctx, model, cfg)
    assert (quiet.viz, quiet.forensics, quiet.loss_scale) == (None, None, None)


def test_measuring_moves_no_weight_and_leaves_no_gradient():
    cfg, model, ctx, handler = _rig()
    before = {k: v.clone() for k, v in model.named_parameters()}
    te._measure_normalisation(ctx, handler, cfg)
    for name, value in model.named_parameters():
        assert torch.equal(value, before[name]) and value.grad is None, name
    assert not any(layer._forward_pre_hooks for layer in _layers(model).values())


def test_the_numbers_are_the_same_bit_for_bit_before_and_after_a_whole_run(monkeypatch):
    """Through every `model.train()` of the loop and through its end."""
    before = {}
    model, _ = _train(
        loop_config(),
        monkeypatch=monkeypatch,
        at_first_lesson=lambda m: before.update(_numbers(m)),
    )
    after = _numbers(model)
    assert len(before) == 30
    for key, value in before.items():
        assert torch.equal(after[key], value), key
    measured = [k for k, v in before.items() if k.endswith(".mean") and bool((v != 0).any())]
    assert len(measured) == 15, "the numbers were measured before the first lesson"


def test_the_loss_scale_is_measured_on_the_normalised_network(monkeypatch):
    """`loss_normalization='initial'` reads the untrained network's losses. They must be those of
    the network the first lesson trains, so the normalisation comes first."""
    seen, real = [], te._measure_loss_scale

    def measure(ctx, *args):
        seen.append(_numbers(ctx.model))
        return real(ctx, *args)

    monkeypatch.setattr(te, "_measure_loss_scale", measure)
    model, _ = _train(loop_config(loss_normalization="initial", loss_normalization_lessons=1))
    assert len(seen) == 1
    for key, value in _numbers(model).items():
        assert torch.equal(seen[0][key], value), key


# ── 🟫 the settings are gone ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "setting",
    [
        {"bn_recalibrate": True},
        {"bn_recalibrate": False},
        {"bn_recal_windows": 30},
        {"bn_recal_from": "a.pt"},
    ],
)
def test_a_setting_of_the_old_recalibration_is_refused_with_the_reason(setting):
    from views_hydranet.utils.config_initializer import HydraNetConfig

    HydraNetConfig(**config_3target())
    with pytest.raises(ValueError, match="ADR-084") as refused:
        HydraNetConfig(**config_3target(**setting))
    assert next(iter(setting)) in str(refused.value)
    assert "Remove it from the config" in str(refused.value)


def test_no_setting_chooses_the_normalisation():
    from views_hydranet.utils.config_initializer import HydraNetConfig

    chosen = [f for f in HydraNetConfig.model_fields if "norm" in f and f[:4] != "loss"]
    assert [f for f in chosen if f not in ("clip_grad_norm", "clip_grad_max_norm")] == []


# ── 🟥 a measurement that cannot be used stops the run ──────────────────────────────────────


def test_an_activation_that_is_not_finite_stops_the_run_before_the_first_lesson(tmp_path):
    cfg = loop_config(run_type="calibration")
    made, lessons = te.make, []

    def broken(*args):
        model, *rest = made(*args)
        with torch.no_grad():
            model.enc_conv1.weight[0, 0, 0, 0] = float("nan")
        model.register_forward_pre_hook(
            lambda _m, _x: lessons.append(1) if torch.is_grad_enabled() else None
        )
        return model, *rest

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr("views_hydranet.train.train_model.make", broken)
        with pytest.raises(RuntimeError, match="bn_enc_conv1.*not finite"):
            train_model_artifact(SimpleNamespace(artifacts=tmp_path), cfg, CPU, loop_handler(cfg))
    assert lessons == [] and not list(tmp_path.glob("*.pt"))


@pytest.mark.parametrize("change", ["left out", "unknown", "twice"])
def test_stages_that_are_not_the_models_layers_are_refused(change):
    cfg, model, ctx, handler = _rig()
    stages = [list(stage) for stage in model.NORMALISATION_STAGES]
    if change == "left out":
        stages[4].pop()
    else:
        stages[4].append("bn_new" if change == "unknown" else "bn_enc_conv0")
    model.NORMALISATION_STAGES = stages
    with pytest.raises(RuntimeError, match="not the model's normalisation layers"):
        te._measure_normalisation(ctx, handler, cfg)


def test_a_layer_that_no_window_reaches_is_refused():
    layer = torch.nn.Sequential(FixedNorm2d(2))
    with pytest.raises(RuntimeError, match="reached the normalisation layer 0"):
        measure_normalisation(layer, (("0",),), lambda: None)
    assert not layer[0]._forward_pre_hooks


# ── the saved model ─────────────────────────────────────────────────────────────────────────


def _save(tmp_path, cfg):
    model, _ = train_model_artifact(
        SimpleNamespace(artifacts=tmp_path), cfg, CPU, loop_handler(cfg)
    )
    (saved,) = tmp_path.glob("*.pt")
    return model, saved, json.loads(saved.with_suffix(".pt.config.json").read_text())


def _load(tmp_path, cfg, saved):
    return ModelArtifactFetcher(
        path_model_artifacts=tmp_path,
        path_latest_model_artifacts=MagicMock(),
        config=cfg,
        add_config_function=lambda _: None,
        device=CPU,
    ).fetch_model_artifact(model_artifact_name=saved.stem)[0]


def test_a_saved_model_comes_back_with_its_numbers_and_says_what_they_were_measured_on(tmp_path):
    cfg = loop_config(run_type="calibration")
    model, saved, record = _save(tmp_path, cfg)
    for key, value in _numbers(_load(tmp_path, cfg, saved)).items():
        assert torch.equal(value, _numbers(model)[key]), key

    measured = record["normalisation_measurement"]
    assert measured["windows"] == 2  # two lessons of one window: fewer than 30, so all
    assert measured["passes"] == 5
    assert set(measured["layers"]) == set(_layers(model))
    for name, layer in _layers(model).items():
        assert measured["layers"][name] == {
            "smallest_spread": pytest.approx(float(layer.spread.min())),
            "largest_spread": pytest.approx(float(layer.spread.max())),
            "channels_at_floor": 0,
        }


def test_a_saved_model_with_a_number_missing_is_refused_by_the_loader(tmp_path):
    cfg = loop_config(run_type="calibration")
    _, saved, _ = _save(tmp_path, cfg)
    weights = torch.load(saved, weights_only=True)
    del weights["bn_enc_conv1.spread"]
    torch.save(weights, saved)
    saved.with_suffix(".pt.sha256").write_text(hashlib.sha256(saved.read_bytes()).hexdigest())
    with pytest.raises(RuntimeError, match="bn_enc_conv1.spread"):
        _load(tmp_path, cfg, saved)


def test_a_channel_counts_as_constant_when_the_added_constant_is_the_larger_part():
    noise = torch.randn(1, 2, 64, 64, generator=torch.Generator().manual_seed(1))
    _, record = _measure_one(noise * torch.tensor([5e-6, 5e-5]).sqrt().view(1, 2, 1, 1))
    assert record["channels_at_floor"] == 1


def test_a_channel_that_is_constant_on_the_measuring_windows_is_counted():
    cfg, model, ctx, handler = _rig(dropout_rate=0.0, total_lessons=6)
    with torch.no_grad():
        model.enc_conv0.weight[3].zero_()
    record = te._measure_normalisation(ctx, handler, cfg)
    counted = {n: layer["channels_at_floor"] for n, layer in record["layers"].items()}
    assert counted == {n: int(n == "bn_enc_conv0") for n in _layers(model)}
    assert float(model.bn_enc_conv0.spread[3]) == pytest.approx(NORMALISATION_EPS**0.5)


@pytest.mark.parametrize(
    ("old_record", "loads"),
    [
        ({"status": "failed", "error": "planted failure"}, False),
        ({"status": "done", "windows": 30}, True),
        ({"status": "off"}, True),
        (None, True),
    ],
)
def test_a_model_from_before_whose_recalibration_failed_is_still_refused(
    tmp_path, old_record, loads
):
    """#817 (C-378): its statistics were never made right, and loading does not make them so."""
    cfg = loop_config(run_type="calibration")
    _, saved, record = _save(tmp_path, cfg)
    del record["normalisation_measurement"]
    if old_record is not None:
        record["bn_recalibration"] = old_record
    saved.with_suffix(".pt.config.json").write_text(json.dumps(record))
    if loads:
        assert _load(tmp_path, cfg, saved) is not None
    else:
        with pytest.raises(ValueError, match="recalibration.*planted failure"):
            _load(tmp_path, cfg, saved)
