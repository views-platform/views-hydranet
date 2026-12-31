"""The normalisation layer of every architecture (ADR-084, #865).

`nn.BatchNorm2d` in training mode normalises with the average and spread of the one window-month
it is given, so a size common to the window never reaches the body. `FixedNorm2d` computes with
saved numbers whatever the mode. These tests hold what it computes, that every architecture uses
it and nothing else, and that a model saved with batch normalisation forecasts as it did.
"""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from views_hydranet.architectures.fixed_norm import FixedNorm2d  # noqa: E402
from views_hydranet.architectures.registry import (  # noqa: E402
    architecture_names,
    get_architecture,
)

MEAN = torch.tensor([0.5, -1.0, 2.0])
VARIANCE = torch.tensor([4.0, 0.0625, 16.0])
WEIGHT = torch.tensor([3.0, -0.5, 1.5])
BIAS = torch.tensor([-2.0, 0.75, 10.0])


def _layer() -> FixedNorm2d:
    layer = FixedNorm2d(3)
    with torch.no_grad():
        layer.set_numbers(MEAN, VARIANCE)
        layer.weight.copy_(WEIGHT)
        layer.bias.copy_(BIAS)
    return layer


def _input(seed: int = 9) -> torch.Tensor:
    return torch.randn(2, 3, 5, 4, generator=torch.Generator().manual_seed(seed))


def _build(name: str):
    torch.manual_seed(0)
    return get_architecture(name)(3, 32, 1, 0.0, output_distribution="nb").float()


def _forward(model, scale: float = 1.0):
    x = scale * torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        return model(x, model.init_hTtime(model.base, 16, 16).float())


# ── 🟩 what the layer computes ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("training", [True, False])
def test_the_layer_computes_x_minus_mean_over_spread_times_weight_plus_bias(training):
    """By hand, with four vectors that all differ, so that a number left out, or two numbers in
    each other's place, gives another result. The same in training and in forecasting mode."""
    layer, x = _layer().train(training), _input()
    expected = torch.empty_like(x)
    for c in range(3):
        spread = (VARIANCE[c] + 1e-5) ** 0.5
        expected[:, c] = (x[:, c] - MEAN[c]) / spread * WEIGHT[c] + BIAS[c]
    assert torch.allclose(layer(x), expected, rtol=1e-6, atol=1e-6)


def test_a_new_layer_leaves_its_input_as_it_is_and_draws_nothing_at_random():
    torch.manual_seed(1)
    before = torch.get_rng_state()
    layer = FixedNorm2d(3)
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(layer(_input()), _input())


def test_the_average_and_spread_are_saved_and_not_trained():
    layer = FixedNorm2d(3)
    assert set(layer.state_dict()) == {"mean", "spread", "weight", "bias"}
    assert {name for name, _ in layer.named_parameters()} == {"weight", "bias"}


def test_a_forward_pass_changes_no_saved_number():
    layer = _layer()
    before = {k: v.clone() for k, v in layer.state_dict().items()}
    for training in (True, False):
        layer.train(training)(100 * _input())
    for key, value in before.items():
        assert torch.equal(layer.state_dict()[key], value), key


# ── 🟥 numbers that cannot be used ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("where", ["mean", "variance"])
def test_a_number_that_is_not_finite_is_refused_and_changes_nothing(where, bad):
    layer = _layer()
    before = {k: v.clone() for k, v in layer.state_dict().items()}
    numbers = {"mean": MEAN.clone(), "variance": VARIANCE.clone()}
    numbers[where][1] = bad
    with pytest.raises(ValueError, match="not finite"):
        layer.set_numbers(**numbers)
    for key, value in before.items():
        assert torch.equal(layer.state_dict()[key], value), key


def test_a_constant_channel_gives_a_finite_output():
    layer = FixedNorm2d(3)
    layer.set_numbers(MEAN, torch.zeros(3))
    assert bool((layer.spread > 0).all())
    assert bool(torch.isfinite(layer(_input())).all())


# ── every architecture ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", sorted(architecture_names()))
def test_no_architecture_has_a_layer_that_normalises_with_the_batch(name):
    """The property itself, for whatever is added later: a window ten times larger changes what
    the body gives, and training mode gives what forecasting mode gives (no dropout here)."""
    model = _build(name)
    batch = [
        n
        for n, m in model.named_modules()
        if isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.InstanceNorm2d, nn.GroupNorm))
    ]
    assert batch == []
    in_training = _forward(model.train()).reg
    assert torch.equal(in_training, _forward(model.eval()).reg)
    assert not torch.allclose(_forward(model.train(), scale=10).reg, in_training, atol=1e-2)


@pytest.mark.parametrize("name", sorted(architecture_names()))
def test_a_far_away_cell_does_not_change_what_the_body_gives_here(name):
    """However a normalisation by the window is written, as a layer or as a function call, it lets
    one cell reach every other one. Without it a cell reaches only its surroundings."""
    model = _build(name).eval()
    x = torch.rand(1, 3, 128, 128, generator=torch.Generator().manual_seed(4))
    moved = x.clone()
    moved[..., -1, -1] += 100.0
    h = model.init_hTtime(model.base, 128, 128).float()
    with torch.no_grad():
        was, now = model(x, h).reg, model(moved, h).reg
    assert not torch.equal(now[..., -8:, -8:], was[..., -8:, -8:])
    assert torch.allclose(now[..., :8, :8], was[..., :8, :8], rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", sorted(architecture_names()))
def test_the_stages_name_every_layer_once_in_the_order_a_forward_pass_reaches_them(name):
    """No layer may stand in an earlier stage than one that feeds it. Checked on the graph: a
    change of a layer's bias must not change the input of another layer of its stage or of an
    earlier one."""
    model = _build(name).eval()
    layers = {n: m for n, m in model.named_modules() if isinstance(m, FixedNorm2d)}
    stage_of = {n: i for i, stage in enumerate(model.NORMALISATION_STAGES) for n in stage}
    assert sorted(n for stage in model.NORMALISATION_STAGES for n in stage) == sorted(layers)

    def inputs():
        seen = {}
        hooks = [
            m.register_forward_pre_hook(lambda _m, x, n=n: seen.__setitem__(n, x[0].clone()))
            for n, m in layers.items()
        ]
        _forward(model)
        for hook in hooks:
            hook.remove()
        return seen

    before = inputs()
    for moved, layer in layers.items():
        with torch.no_grad():
            layer.bias.add_(1.0)
        after = inputs()
        with torch.no_grad():
            layer.bias.sub_(1.0)
        reached = [n for n in layers if not torch.equal(after[n], before[n])]
        wrong = [n for n in reached if stage_of[n] <= stage_of[moved]]
        assert wrong == [], f"{moved} feeds {wrong}, which its stages say are not after it"


# ── 🟫 a model saved with batch normalisation ───────────────────────────────────────────────


def _with_batch_normalisation(model):
    """The same network with `nn.BatchNorm2d` in every normalisation layer's place, as this
    package built it before ADR-084, its statistics moved off their start."""
    old = copy.deepcopy(model)
    generator = torch.Generator().manual_seed(7)
    for name, layer in list(old.named_modules()):
        if not isinstance(layer, FixedNorm2d):
            continue
        batch = nn.BatchNorm2d(layer.num_features)
        with torch.no_grad():
            batch.running_mean.copy_(torch.rand(layer.num_features, generator=generator) - 0.5)
            batch.running_var.copy_(torch.rand(layer.num_features, generator=generator) + 1e-3)
            batch.weight.copy_(torch.rand(layer.num_features, generator=generator) + 0.5)
            batch.bias.copy_(torch.rand(layer.num_features, generator=generator) - 0.5)
            batch.num_batches_tracked.fill_(12)
        parent, _, child = name.rpartition(".")
        setattr(old.get_submodule(parent), child, batch)
    return old


@pytest.mark.parametrize("name", sorted(architecture_names()))
def test_a_model_saved_with_batch_normalisation_loads_and_forecasts_as_it_did(name):
    old = _with_batch_normalisation(_build(name)).eval()
    saved = {k: v.clone() for k, v in old.state_dict().items()}
    assert any(k.endswith("running_var") for k in saved)
    new = _build(name).eval()
    new.load_state_dict(saved)  # strict: nothing missing, nothing left over
    was, now = _forward(old), _forward(new)
    for field in ("reg", "cls", "h_next"):
        assert torch.allclose(getattr(now, field), getattr(was, field), rtol=1e-4, atol=1e-5)
    assert "bn_enc_conv0.running_mean" in saved, "loading left the caller's weights alone"


@pytest.mark.parametrize("gone", ["running_mean", "running_var", "weight"])
def test_a_saved_model_with_a_number_missing_is_refused(gone):
    saved = _with_batch_normalisation(_build("HydraBNUNet06_LSTM4")).state_dict()
    del saved[f"bn_enc_conv1.{gone}"]
    with pytest.raises(RuntimeError, match="bn_enc_conv1"):
        _build("HydraBNUNet06_LSTM4").load_state_dict(saved)
