"""The setting `normalisation` (#863): 'batch' (default, as before), 'fixed' and 'none'.

An experiment asks whether batch normalisation keeps the body from the size of the largest cells.
Training feeds one window and one month per call, so each batch normalisation layer normalises
with the average and spread of that one window-month. With 'fixed' and 'none' the 15 layers are
`FixedNorm2d`: `(x - mean) / spread * weight + bias` per channel, the same in training mode and in
eval mode. 'none' keeps mean 0 and spread 1. 'fixed' measures them once, before the first lesson,
with the untrained network.

The training code calls `model.train()` on every window, and the end of training recomputes the
statistics of every batch normalisation layer. A 'fixed' made by switching the mode of the old
layers would be undone by both without a word. These tests fail if either can happen.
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
import torch.nn as nn  # noqa: E402

from tests.conftest import config_3target  # noqa: E402
from views_hydranet.architectures.fixed_norm import FixedNorm2d  # noqa: E402
from views_hydranet.train import training_engine  # noqa: E402
from views_hydranet.train.train_model import train_model_artifact  # noqa: E402
from views_hydranet.utils.curriculum import CurriculumLearner  # noqa: E402
from views_hydranet.utils.model_artifact_fetcher import ModelArtifactFetcher  # noqa: E402
from views_hydranet.utils.utils import choose_model  # noqa: E402
from views_hydranet.utils.volume_handler import VolumeHandler  # noqa: E402
from views_hydranet.utils.volume_sampler import VolumeSampler  # noqa: E402

from .conftest import loop_config, loop_handler  # noqa: E402

CPU = torch.device("cpu")

#: The 15 normalisation layers, in the order a forward pass reaches them. Spelled out: the rest
#: of the package finds these layers by these names.
LAYERS = [
    "bn_enc_conv0",
    "bn_enc_conv1",
    "bn_bottleneck_conv",
    "bn_dec_conv0_head1_reg",
    "bn_dec_conv1_head1_reg",
    "bn_dec_conv0_head1_class",
    "bn_dec_conv1_head1_class",
    "bn_dec_conv0_head2_reg",
    "bn_dec_conv1_head2_reg",
    "bn_dec_conv0_head2_class",
    "bn_dec_conv1_head2_class",
    "bn_dec_conv0_head3_reg",
    "bn_dec_conv1_head3_reg",
    "bn_dec_conv0_head3_class",
    "bn_dec_conv1_head3_class",
]

#: sha256 of the module list and the state_dict keys and shapes of the model that
#: `loop_config()` builds, computed on the commit before this setting existed (783feaa).
MODULES_AND_KEYS_BEFORE = "4590f083d2e43c9ac45037a4a5ed89c4567b8eba9ef34c598db2937311bb8c5e"


#: sha256 over the names and the VALUES of every tensor of the model `make(loop_config())`
#: builds, so the starting weights. Computed on commit 783feaa, from `git archive 783feaa`
#: unpacked outside this checkout and run with `PYTHONPATH=.`:
#:     model, *_ = training_engine.make(loop_config(), torch.device("cpu"))
#:     digest = hashlib.sha256()
#:     for key, value in model.state_dict().items():
#:         digest.update(key.encode()); digest.update(value.numpy().tobytes())
#: It holds for torch 2.6 on CPU: another torch may draw other starting weights from the same
#: seed, so on another major.minor version the test skips and says so.
STARTING_WEIGHTS_BEFORE = "e9f89272244c26342acb77d65a2def85d49f9cde4f79914a935d07ee2f132dfd"
STARTING_WEIGHTS_TORCH = "2.6"


def _values_digest(model) -> str:
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _numpy_state() -> tuple:
    """The whole state of numpy's global generator, the position in its key included: one draw
    moves the position and leaves the key as it is."""
    name, key, position, has_gauss, cached = np.random.get_state()
    return name, key.tobytes(), position, has_gauss, cached


def _layout_digest(model) -> str:
    lines = [f"{name}:{type(module).__name__}" for name, module in model.named_modules()]
    lines += [f"{key}:{tuple(value.shape)}" for key, value in model.state_dict().items()]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _made(normalisation, **overrides):
    cfg = loop_config(normalisation=normalisation, **overrides)
    return cfg, training_engine.make(cfg, CPU)


def _model(normalisation, **overrides):
    """A freshly built model without dropout, its normalisation numbers moved off 0 and 1 so that
    the untouched start (which leaves the input as it is) cannot hide a difference."""
    _, (model, *_) = _made(normalisation, dropout_rate=0.0, **overrides)
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name in LAYERS:
            layer = getattr(model, name)
            layer.weight.copy_(0.5 + torch.rand(layer.weight.shape, generator=generator))
            layer.bias.copy_(torch.rand(layer.bias.shape, generator=generator) - 0.5)
            if normalisation == "fixed":
                layer.mean.copy_(torch.rand(layer.mean.shape, generator=generator) - 0.5)
                layer.spread.copy_(0.5 + torch.rand(layer.spread.shape, generator=generator))
    return model


def _history(months: int = 4, seed: int = 3) -> torch.Tensor:
    """One window's history, ``[months, 1, 6, 8, 8]``, sparse like the real grid."""
    generator = torch.Generator().manual_seed(seed)
    active = (torch.rand(months, 1, 6, 8, 8, generator=generator) < 0.2).float()
    return active * torch.rand(months, 1, 6, 8, 8, generator=generator) * 4


def _body_output(model, history: torch.Tensor) -> torch.Tensor:
    """The body's output after the last month of ``history``, the memory carried through."""
    h = model.init_hTtime(model.base, 8, 8)
    with torch.no_grad():
        for x in history:
            out = model(x, h)
            h = out.h_next
    return out.reg


def _context(cfg, made):
    model, criterion, optimizer, scheduler = made
    return training_engine.TrainingContext(
        model, optimizer, scheduler, criterion[0], criterion[1], criterion[2], cfg, CPU
    )


def _wide_handler(cfg):
    """A grid wider than the window, about half of its cell-months empty and the rest all
    different. Two windows, or a window and its mirror image, are then not the same numbers, and
    the cells that count as busy change over the training, as on the real grid."""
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


def _numbers(model) -> dict:
    return {
        f"{name}.{buffer}": getattr(getattr(model, name), buffer).clone()
        for name in LAYERS
        for buffer in ("mean", "spread")
    }


# ── the setting ─────────────────────────────────────────────────────────────────────────────


def test_the_setting_is_batch_unless_stated_and_an_unknown_value_is_refused():
    from views_hydranet.utils.config_initializer import HydraNetConfig

    assert HydraNetConfig(**config_3target()).normalisation == "batch"
    for value in ("fixed", "none"):
        assert HydraNetConfig(**config_3target(normalisation=value)).normalisation == value
    with pytest.raises(ValueError, match="normalisation"):
        HydraNetConfig(**config_3target(normalisation="layer"))
    with pytest.raises(ValueError, match="normalisation"):
        choose_model(loop_config(normalisation="layer"), CPU)


def test_with_batch_the_network_is_built_exactly_as_before():
    """Test 4: all 15 layers are `nn.BatchNorm2d`, and the modules and the state_dict keys are
    those of the commit before the setting existed, with the setting stated and without it."""
    for cfg in (loop_config(), loop_config(normalisation="batch")):
        model = choose_model(cfg, CPU)
        for name in LAYERS:
            assert type(getattr(model, name)) is nn.BatchNorm2d, name
        batch_norms = [
            m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
        ]
        assert len(batch_norms) == 15
        assert _layout_digest(model) == MODULES_AND_KEYS_BEFORE


def test_with_batch_the_starting_weights_are_those_of_the_commit_before():
    """Not only the same names and shapes: the same numbers. One more random draw while the
    model is built would move every weight drawn after it, in every arm alike, so comparing
    the arms with each other cannot see it."""
    version = ".".join(torch.__version__.split(".")[:2])
    if version != STARTING_WEIGHTS_TORCH:
        pytest.skip(
            f"the expected hash was computed with torch {STARTING_WEIGHTS_TORCH}; this is torch "
            f"{version}, which may draw other starting weights from the same seed. Compute it "
            "again on commit 783feaa with this torch (see STARTING_WEIGHTS_BEFORE)."
        )
    for cfg in (loop_config(), loop_config(normalisation="batch")):
        model, *_ = training_engine.make(cfg, CPU)
        assert _values_digest(model) == STARTING_WEIGHTS_BEFORE


@pytest.mark.parametrize("normalisation", ["fixed", "none"])
def test_the_replacement_is_not_a_batch_normalisation_and_keeps_the_layer_names(normalisation):
    """The recalibration after training resets every `_BatchNorm`; the replacement must not be
    one. Its averages and spreads are saved with the model and are not trained."""
    model = choose_model(loop_config(normalisation=normalisation), CPU)
    assert not [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    trained = dict(model.named_parameters())
    saved = model.state_dict()
    for name in LAYERS:
        layer = getattr(model, name)
        assert type(layer).__name__ == "FixedNorm2d", name
        for buffer in ("mean", "spread"):
            assert f"{name}.{buffer}" in saved and f"{name}.{buffer}" not in trained
        assert torch.equal(layer.mean, torch.zeros_like(layer.mean))
        assert torch.equal(layer.spread, torch.ones_like(layer.spread))
        assert torch.equal(trained[f"{name}.weight"], torch.ones_like(layer.weight))
        assert torch.equal(trained[f"{name}.bias"], torch.zeros_like(layer.bias))


@pytest.mark.parametrize("normalisation", ["fixed", "none"])
def test_an_architecture_that_keeps_a_batch_normalisation_of_its_own_is_refused(normalisation):
    """`DualStream` adds three batch normalisation layers of its own. Under 'fixed' or 'none'
    they would still normalise with the window's own statistics, so the build is refused."""
    with pytest.raises(ValueError, match="batch normalisation"):
        choose_model(loop_config(model="DualStream", normalisation=normalisation), CPU)
    assert choose_model(loop_config(model="DualStream"), CPU) is not None


# ── what the layer computes ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("training", [True, False])
def test_the_layer_computes_x_minus_mean_over_spread_times_weight_plus_bias(training):
    """By hand, with four known vectors that all differ, so that a number left out, or two
    numbers in each other's place, gives another result."""
    layer = FixedNorm2d(3)
    mean = torch.tensor([0.5, -1.0, 2.0])
    spread = torch.tensor([2.0, 0.25, 4.0])
    weight = torch.tensor([3.0, -0.5, 1.5])
    bias = torch.tensor([-2.0, 0.75, 10.0])
    with torch.no_grad():
        layer.mean.copy_(mean)
        layer.spread.copy_(spread)
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
    layer.train(training)
    x = torch.randn(2, 3, 5, 4, generator=torch.Generator().manual_seed(9))
    expected = torch.empty_like(x)
    for channel in range(3):
        expected[:, channel] = (x[:, channel] - mean[channel]) / spread[channel] * weight[
            channel
        ] + bias[channel]
    assert torch.allclose(layer(x), expected, rtol=1e-6, atol=1e-6)
    assert not torch.allclose(layer(x), x, atol=1e-1), "the four numbers do something"


# ── the layer does not depend on the mode ───────────────────────────────────────────────────


@pytest.mark.parametrize("normalisation", ["fixed", "none"])
def test_training_mode_and_eval_mode_give_the_same_body_output(normalisation):
    """Test 1 (dropout off)."""
    model = _model(normalisation)
    history = _history()
    model.train()
    in_training = _body_output(model, history)
    model.eval()
    in_eval = _body_output(model, history)
    assert torch.equal(in_training, in_eval)


def test_with_batch_the_two_modes_do_not_give_the_same_output():
    """The contrast that shows the test above can fail: with batch normalisation, training mode
    uses the window's own statistics and eval mode the saved ones."""
    model = _model("batch")
    history = _history()
    model.train()
    in_training = _body_output(model, history)
    model.eval()
    in_eval = _body_output(model, history)
    assert not torch.allclose(in_training, in_eval, atol=1e-3)


@pytest.mark.parametrize("normalisation", ["fixed", "none"])
def test_a_history_ten_times_larger_changes_the_body_output_in_training_mode(normalisation):
    """Test 5."""
    model = _model(normalisation)
    model.train()
    history = _history()
    as_it_is = _body_output(model, history)
    ten_times = _body_output(model, history * 10)
    assert (ten_times - as_it_is).abs().max() > 1e-2


@pytest.mark.parametrize("normalisation", ["fixed", "none"])
def test_a_forward_pass_changes_no_saved_number(normalisation):
    model = _model(normalisation)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for mode in (model.train, model.eval):
        mode()
        _body_output(model, _history())
    after = model.state_dict()
    for key, value in before.items():
        assert torch.equal(after[key], value), key


# ── the fixed numbers ───────────────────────────────────────────────────────────────────────


def _measuring_windows_by_hand(cfg, handler):
    """30 windows at lessons spread evenly from the first to the last, from a sampler and a
    planner of their own. Fewer when the training is shorter than 30 windows."""
    total = cfg["total_lessons"] * cfg["windows_per_lesson"]
    steps = sorted({int(round(step)) for step in np.linspace(0, total - 1, 30)})
    sampler, planner = VolumeSampler(handler, cfg), CurriculumLearner(cfg, handler)
    return [sampler.get_batch(*planner.get_lesson(step), batch_size=1)[0][0] for step in steps]


def test_the_first_layers_numbers_are_the_average_and_spread_of_its_inputs():
    """Test 6: computed by hand from what the first convolution gives, month by month, over the
    measuring windows. 40 lessons, so the 30 windows are 30 different lessons."""
    cfg, made = _made("fixed", total_lessons=40)
    model = made[0]
    handler = _wide_handler(cfg)
    ctx = _context(cfg, made)

    training_engine._measure_fixed_normalisation(ctx, handler, cfg)

    windows = _measuring_windows_by_hand(cfg, handler)
    assert len(windows) == 30
    seen = []
    hook = model.enc_conv0.register_forward_hook(lambda _m, _i, out: seen.append(out.double()))
    with torch.no_grad():
        for window in windows:
            training_engine.train(
                ctx, window, None, stage_label="", training_augmentation=False, log_steps=False
            )
    hook.remove()
    assert len(seen) == 30 * (handler.shape[0] - 1), "one input per window and month"
    inputs = torch.cat(seen)  # [windows * months, channels, 8, 8]
    mean = inputs.mean(dim=(0, 2, 3))
    variance = ((inputs - mean[None, :, None, None]) ** 2).mean(dim=(0, 2, 3))
    spread = torch.sqrt(variance + 1e-5)

    layer = model.bn_enc_conv0
    assert torch.allclose(layer.mean.double(), mean, rtol=1e-5, atol=1e-7)
    assert torch.allclose(layer.spread.double(), spread, rtol=1e-5, atol=1e-7)
    assert not torch.allclose(layer.spread, torch.ones_like(layer.spread), atol=1e-2)


def test_every_layer_is_measured_and_sees_the_layers_before_it_already_fixed():
    """Measured in five passes, the layers that do not feed each other together. That must give,
    bit for bit, what fifteen passes give, one layer at a time in forward order (dropout off, so
    that two passes over the same windows see the same numbers)."""
    numbers = []
    for stages in (None, [(name,) for name in LAYERS]):
        cfg, made = _made("fixed", dropout_rate=0.0, total_lessons=6)
        kwargs = {} if stages is None else {"stages": stages}
        record = training_engine._measure_fixed_normalisation(
            _context(cfg, made), _wide_handler(cfg), cfg, **kwargs
        )
        assert record["passes"] == (5 if stages is None else 15)
        numbers.append(_numbers(made[0]))
    together, one_by_one = numbers
    for key, value in one_by_one.items():
        assert torch.equal(together[key], value), key
        assert bool(torch.isfinite(value).all())
    for name in LAYERS:
        assert not torch.equal(together[f"{name}.mean"], torch.zeros_like(value)), name


def test_after_measuring_every_layer_gives_average_zero_and_the_expected_variance():
    """Each layer was measured with the layers before it already fixed, so when the measuring
    windows go through the finished network again (dropout off), what every one of the 15
    layers gives has, per channel over all cells, months and windows, average 0 and variance
    var / (var + eps), var being the variance the layer measured. Weight and bias are still 1
    and 0, so what the layer gives is the normalised value.

    Numbers written into the layers only after all passes would be those of the network with
    nothing fixed: right for the first layer, wrong for every layer that reads another one."""
    cfg, made = _made("fixed", dropout_rate=0.0, total_lessons=6)
    model, handler, ctx = made[0], _wide_handler(cfg), _context(cfg, made)
    training_engine._measure_fixed_normalisation(ctx, handler, cfg)

    sums = {name: [0, 0.0, 0.0] for name in LAYERS}

    def read(name):
        def hook(_module, _inputs, out):
            out = out.double()
            sums[name][0] += out.numel() // out.shape[1]
            sums[name][1] = sums[name][1] + out.sum(dim=(0, 2, 3))
            sums[name][2] = sums[name][2] + (out * out).sum(dim=(0, 2, 3))

        return hook

    hooks = [getattr(model, name).register_forward_hook(read(name)) for name in LAYERS]
    with torch.no_grad():
        for window in _measuring_windows_by_hand(cfg, handler):
            training_engine.train(
                ctx, window, None, stage_label="", training_augmentation=False, log_steps=False
            )
    for hook in hooks:
        hook.remove()

    eps = training_engine.FIXED_NORMALISATION_EPS
    for name in LAYERS:
        count, total, total_sq = sums[name]
        assert count > 0, name
        average = total / count
        variance = total_sq / count - average**2
        measured = getattr(model, name).spread.double() ** 2 - eps  # the variance it measured
        assert torch.allclose(average, torch.zeros_like(average), atol=1e-4), name
        assert torch.allclose(variance, measured / (measured + eps), rtol=1e-3, atol=1e-5), name
        assert bool((variance > 0.5).all()), f"{name}: no channel is constant in this rig"


def test_measuring_the_fixed_numbers_leaves_the_random_generators_where_they_were(monkeypatch):
    """All three global generators: torch's (dropout draws from it while measuring), numpy's
    and Python's. Nothing in today's measuring pass draws from the last two, so the pass is made
    to: a restore that was left out would otherwise never show."""
    real_train = training_engine.train
    drawn = []

    def train_that_also_draws(*args, **kwargs):
        drawn.append((np.random.rand(), random.random()))
        return real_train(*args, **kwargs)

    monkeypatch.setattr(training_engine, "train", train_that_also_draws)
    cfg, made = _made("fixed")
    torch.manual_seed(5)
    np.random.seed(5)
    random.seed(5)
    torch_before, numpy_before, python_before = (
        torch.get_rng_state(),
        _numpy_state(),
        random.getstate(),
    )
    training_engine._measure_fixed_normalisation(_context(cfg, made), loop_handler(cfg), cfg)
    assert len(drawn) > 0, "the measuring pass drew from numpy and from Python's random"
    assert torch.equal(torch.get_rng_state(), torch_before)
    assert _numpy_state() == numpy_before
    assert random.getstate() == python_before


# ── a whole training run ────────────────────────────────────────────────────────────────────


def _loop(cfg, monkeypatch=None, at_first_lesson=None):
    """A complete short run of the real `training_loop`. ``at_first_lesson(model)`` is called
    when the first training window starts (gradients on; the measuring passes run without)."""
    made = training_engine.make(cfg, CPU)
    if at_first_lesson is not None:
        real_train, called = training_engine.train, []

        def train(ctx, *args, **kwargs):
            if torch.is_grad_enabled() and not called:
                called.append(1)
                at_first_lesson(ctx.model)
            return real_train(ctx, *args, **kwargs)

        monkeypatch.setattr(training_engine, "train", train)
    summary = training_engine.training_loop(cfg, *made, loop_handler(cfg), CPU)
    return made[0], summary


def test_the_fixed_numbers_are_the_same_bit_for_bit_before_and_after_a_whole_run(monkeypatch):
    """Test 2: through every `model.train()` of the loop and through its end, where the
    recalibration of batch normalisation would run (it is on by default)."""
    before = {}
    model, summary = _loop(
        loop_config(normalisation="fixed"),
        monkeypatch,
        at_first_lesson=lambda m: before.update(_numbers(m)),
    )
    assert len(before) == 30
    after = _numbers(model)
    for key, value in before.items():
        assert torch.equal(after[key], value), key
    measured = [k for k, v in before.items() if k.endswith(".mean") and bool((v != 0).any())]
    assert len(measured) == 15, "the numbers were measured before the first lesson"


@pytest.mark.parametrize("normalisation", ["fixed", "none"])
def test_the_recalibration_does_not_run_and_the_record_says_so_in_words(
    normalisation, monkeypatch
):
    def must_not_run(*args, **kwargs):
        raise AssertionError("the recalibration ran")

    monkeypatch.setattr(training_engine, "_recalibrate_bn", must_not_run)
    _, summary = _loop(loop_config(normalisation=normalisation))
    record = summary["bn_recalibration"]
    assert record["status"] == "not applicable"
    assert f"normalisation={normalisation!r}" in record["reason"]
    assert "no batch normalisation" in record["reason"]
    assert (
        "all 15 layers are bit for bit what they were before the first lesson"
        in (record["reason"])
    )


@pytest.mark.parametrize("normalisation", ["fixed", "none"])
def test_a_run_whose_saved_numbers_changed_stops_at_its_end(normalisation, monkeypatch):
    """The record says the numbers stayed as they were, so every run checks it. Here one number
    is moved while the first lesson trains."""

    def move_one(model):
        with torch.no_grad():
            model.bn_dec_conv1_head1_reg.spread[0] += 0.5

    with pytest.raises(RuntimeError, match="changed during training.*bn_dec_conv1_head1_reg"):
        _loop(loop_config(normalisation=normalisation), monkeypatch, at_first_lesson=move_one)


def test_none_keeps_average_zero_and_spread_one_through_a_whole_run():
    model, _ = _loop(loop_config(normalisation="none"))
    for key, value in _numbers(model).items():
        expected = torch.zeros_like(value) if key.endswith(".mean") else torch.ones_like(value)
        assert torch.equal(value, expected), key


def test_a_recalibration_from_a_saved_model_is_refused_without_batch_normalisation():
    """`bn_recal_from` exists to recompute batch normalisation statistics; here there are none."""
    cfg = loop_config(normalisation="none", bn_recal_from="unused.pt")
    with pytest.raises(ValueError, match="bn_recal_from"):
        training_engine.training_loop(cfg, *training_engine.make(cfg, CPU), loop_handler(cfg), CPU)


# ── the saved model ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("normalisation", ["batch", "fixed", "none"])
def test_the_sidecar_names_the_value_and_a_reloaded_model_gives_the_same_output(
    normalisation, tmp_path
):
    """Test 3."""
    cfg = loop_config(normalisation=normalisation, run_type="calibration")
    model, _ = train_model_artifact(
        SimpleNamespace(artifacts=tmp_path), cfg, CPU, loop_handler(cfg)
    )
    (saved,) = sorted(tmp_path.glob("*.pt"))
    record = json.loads(saved.with_suffix(".pt.config.json").read_text())
    assert record["normalisation"] == normalisation

    reloaded, _ = ModelArtifactFetcher(
        path_model_artifacts=tmp_path,
        path_latest_model_artifacts=MagicMock(),
        config=cfg,
        add_config_function=lambda _: None,
        device=CPU,
    ).fetch_model_artifact(model_artifact_name=saved.stem)
    assert [type(m) for m in reloaded.modules()] == [type(m) for m in model.modules()]
    history = _history()
    for both in (model, reloaded):
        both.eval()
    assert torch.equal(_body_output(reloaded, history), _body_output(model, history))


def test_a_fixed_run_keeps_the_summary_of_its_measurement_with_the_model(tmp_path):
    """What the fixed numbers were measured on, and how small and large they came out, is in the
    record beside the weights, not only in a log that stays on the machine that trained."""
    cfg = loop_config(normalisation="fixed", run_type="calibration")
    handler = loop_handler(cfg)
    train_model_artifact(SimpleNamespace(artifacts=tmp_path), cfg, CPU, handler)
    (saved,) = sorted(tmp_path.glob("*.pt"))
    record = json.loads(saved.with_suffix(".pt.config.json").read_text())
    measured = record["normalisation_measurement"]

    windows = cfg["total_lessons"] * cfg["windows_per_lesson"]  # 2: fewer than 30, so all
    assert measured["windows"] == windows
    assert measured["window_months"] == windows * (handler.shape[0] - 1)
    assert measured["passes"] == 5
    assert measured["floor"] == pytest.approx(1e-5**0.5)
    assert sorted(measured["layers"]) == sorted(LAYERS)
    weights = torch.load(saved, map_location="cpu", weights_only=True)
    for name in LAYERS:
        layer = measured["layers"][name]
        assert set(layer) == {"smallest_spread", "largest_spread", "channels_at_floor"}
        spread = weights[f"{name}.spread"]
        assert layer["smallest_spread"] == pytest.approx(float(spread.min()), rel=1e-6)
        assert layer["largest_spread"] == pytest.approx(float(spread.max()), rel=1e-6)
        assert measured["floor"] < layer["smallest_spread"] < layer["largest_spread"]
        assert layer["channels_at_floor"] == 0


@pytest.mark.parametrize("normalisation", ["batch", "none"])
def test_a_run_that_measures_nothing_writes_no_measurement(normalisation, tmp_path):
    cfg = loop_config(normalisation=normalisation, run_type="calibration")
    train_model_artifact(SimpleNamespace(artifacts=tmp_path), cfg, CPU, loop_handler(cfg))
    (saved,) = sorted(tmp_path.glob("*.pt"))
    assert "normalisation_measurement" not in json.loads(
        saved.with_suffix(".pt.config.json").read_text()
    )


def test_a_channel_that_is_constant_on_the_measuring_windows_is_counted_at_the_floor():
    """One output channel of the first convolution is made to give 0 everywhere. Its variance is
    0, so its spread is the floor, sqrt(eps), and the record counts it: 1 channel, in the first
    layer, and none anywhere else."""
    cfg, made = _made("fixed", dropout_rate=0.0, total_lessons=6)
    model = made[0]
    with torch.no_grad():
        model.enc_conv0.weight[3].zero_()
    record = training_engine._measure_fixed_normalisation(
        _context(cfg, made), _wide_handler(cfg), cfg
    )
    floor = training_engine.FIXED_NORMALISATION_EPS**0.5
    at_floor = {name: layer["channels_at_floor"] for name, layer in record["layers"].items()}
    assert at_floor == {name: (1 if name == "bn_enc_conv0" else 0) for name in LAYERS}
    assert record["layers"]["bn_enc_conv0"]["smallest_spread"] == pytest.approx(floor, rel=1e-6)
    assert float(model.bn_enc_conv0.spread[3]) == pytest.approx(floor, rel=1e-6)
    assert record["layers"]["bn_enc_conv1"]["smallest_spread"] > 10 * floor


def test_a_sidecar_from_before_the_setting_is_rebuilt_with_batch_normalisation():
    record = {k: v for k, v in loop_config().items() if k != "normalisation"}
    assert type(choose_model(record, CPU).bn_enc_conv0) is nn.BatchNorm2d


# ── the arms of one seed ────────────────────────────────────────────────────────────────────


def test_runs_that_differ_only_in_normalisation_start_and_train_on_the_same_windows(monkeypatch):
    """Same seeds, another `normalisation`: the same starting weights, the same windows in the
    same order with the same flips, and the same state of both random generators at the start of
    every training window (so the same dropout masks)."""
    real = training_engine._process_sequence
    seen: dict[str, list] = {}

    def spy(train_tensor, *args, **kwargs):
        if torch.is_grad_enabled():  # training windows only; measuring passes run without
            seen[arm].append(
                (
                    hashlib.sha256(train_tensor.numpy().tobytes()).hexdigest(),
                    hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                    _numpy_state(),
                )
            )
        return real(train_tensor, *args, **kwargs)

    monkeypatch.setattr(training_engine, "_process_sequence", spy)
    start = {}
    for arm in ("batch", "fixed", "none"):
        seen[arm] = []
        cfg = loop_config(
            normalisation=arm, random_flips=True, total_lessons=3, windows_per_lesson=2
        )
        made = training_engine.make(cfg, CPU)
        start[arm] = {
            k: v.clone() for k, v in made[0].state_dict().items() if not k.startswith("bn_")
        }
        training_engine.training_loop(cfg, *made, _wide_handler(cfg), CPU)
    assert len(seen["batch"]) == 6
    assert len({window for window, _, _ in seen["batch"]}) >= 4, "the windows differ in the run"
    for arm in ("fixed", "none"):
        assert seen[arm] == seen["batch"], arm
        assert start[arm].keys() == start["batch"].keys()
        for key, value in start["batch"].items():
            assert torch.equal(start[arm][key], value), f"{arm}: {key}"
