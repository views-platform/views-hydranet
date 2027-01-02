"""`weight_init` initialises every weight it names (story #816, #761).

Until 2026-12-21 `init_weights` touched only `nn.Conv2d` and `nn.Linear`. The twelve upsampling
layers (`nn.ConvTranspose2d` in the base architecture, an `nn.Conv2d` that `NearestConvUp` hid
from the pass in `UpsampleConv2`) kept torch's default: about 27% of the weights. Now every
convolution weight follows the named scheme. Biases are not touched (the forget-gate start of #774
is a bias), and the normalisation layers keep weight 1 and bias 0.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from views_hydranet.architectures.fixed_norm import FixedNorm2d  # noqa: E402
from views_hydranet.infrastructure.reproducibility_gate import ReproducibilityGate  # noqa: E402
from views_hydranet.train.training_engine import make  # noqa: E402

from .train.conftest import loop_config  # noqa: E402

_CONV = (nn.Conv2d, nn.ConvTranspose2d)


def _expected_std(weight: torch.Tensor, scheme: str) -> float:
    fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(weight)
    if scheme == "xavier_norm":
        return math.sqrt(2.0 / (fan_in + fan_out))
    if scheme == "xavier_uni":
        return math.sqrt(6.0 / (fan_in + fan_out)) / math.sqrt(3.0)
    if scheme == "kaiming_uni":  # leaky_relu with a = 0: gain sqrt(2), uniform on fan_in
        return math.sqrt(2.0) * math.sqrt(3.0 / fan_in) / math.sqrt(3.0)
    raise AssertionError(scheme)


def _model(architecture: str, scheme: str, base: int = 32):
    cfg = loop_config(
        model=architecture, weight_init=scheme, base=base, total_hidden_channels=base
    )
    ReproducibilityGate.lock_entropy(np_seed=42, torch_seed=42)
    model, _, _, _ = make(cfg, torch.device("cpu"))
    return model


@pytest.mark.parametrize("architecture", ["HydraBNUNet06_LSTM4", "UpsampleConv2"])
@pytest.mark.parametrize("scheme", ["xavier_norm", "xavier_uni", "kaiming_uni"])
def test_every_convolution_weight_has_the_spread_of_the_named_scheme(architecture, scheme):
    model = _model(architecture, scheme)
    checked, wrong = 0, []
    for name, m in model.named_modules():
        if not isinstance(m, _CONV) or m.weight.numel() < 500:
            continue  # below 500 numbers the sample spread is too noisy to judge
        n = m.weight.numel()
        ratio = float(m.weight.std()) / _expected_std(m.weight, scheme)
        # The sample std of n draws is within 5 standard errors of the truth (se ~ 1/sqrt(2n)).
        if abs(ratio - 1.0) > 5.0 / math.sqrt(2.0 * n) + 0.01:
            wrong.append((name, type(m).__name__, round(ratio, 3), n))
        checked += 1
    assert checked >= 20, checked
    assert not wrong, wrong


@pytest.mark.parametrize("architecture", ["HydraBNUNet06_LSTM4", "UpsampleConv2"])
def test_all_twelve_upsampling_layers_are_initialised(architecture):
    model = _model(architecture, "xavier_norm")
    ups = [
        (n, m)
        for n, m in model.named_modules()
        if n.split(".")[0].startswith("upsample") and isinstance(m, _CONV)
    ]
    assert len(ups) == 12, [n for n, _ in ups]
    for name, m in ups:
        ratio = float(m.weight.std()) / _expected_std(m.weight, "xavier_norm")
        assert abs(ratio - 1.0) < 0.15, (name, ratio)


def test_the_normalisation_layers_keep_weight_one_and_bias_zero():
    model = _model("UpsampleConv2", "xavier_norm")
    norms = [m for m in model.modules() if isinstance(m, FixedNorm2d)]
    assert norms
    for m in norms:
        assert torch.equal(m.weight, torch.ones_like(m.weight))
        assert torch.equal(m.bias, torch.zeros_like(m.bias))


def _uniform_bound(weight: torch.Tensor, scheme: str) -> float:
    return math.sqrt(3.0) * _expected_std(weight, scheme)


@pytest.mark.parametrize("scheme", ["xavier_uni", "kaiming_uni"])
def test_a_uniform_scheme_never_draws_beyond_its_bound(scheme):
    """Normal and uniform versions of a scheme have the same spread; only the uniform one has a
    hard bound, so this tells the two apart."""
    model = _model("UpsampleConv2", scheme)
    for name, m in model.named_modules():
        if isinstance(m, _CONV):
            bound = _uniform_bound(m.weight, scheme)
            assert float(m.weight.abs().max()) <= bound * (1 + 1e-6), name


def test_xavier_norm_draws_beyond_the_uniform_bound():
    model = _model("UpsampleConv2", "xavier_norm")
    for name, m in model.named_modules():
        if isinstance(m, _CONV) and m.weight.numel() >= 500:
            # P(|z| > sqrt(3)) = 0.083 per weight; none in 500 has chance below 1e-18.
            assert float(m.weight.abs().max()) > _uniform_bound(m.weight, "xavier_uni"), name


@pytest.mark.parametrize("scheme", ["xavier_norm", "xavier_uni", "kaiming_uni"])
def test_the_small_layers_together_have_the_spread_of_the_named_scheme(scheme):
    """The 32 gate convolutions of the memory units are below 500 weights each; pooled, they are
    judged together: sum of squares against what the scheme gives."""
    model = _model("UpsampleConv2", scheme)
    small = [m for m in model.modules() if isinstance(m, _CONV) and m.weight.numel() < 500]
    assert len(small) >= 32
    got = sum(float((m.weight**2).sum()) for m in small)
    want = sum(m.weight.numel() * _expected_std(m.weight, scheme) ** 2 for m in small)
    n = sum(m.weight.numel() for m in small)
    assert abs(math.sqrt(got / want) - 1.0) < 5.0 / math.sqrt(2.0 * n) + 0.01


@pytest.mark.parametrize("architecture", ["HydraBNUNet06_LSTM4", "UpsampleConv2"])
def test_the_initialisation_changes_weights_and_nothing_else(architecture):
    """Applied to a built network, the pass changes every convolution weight and no bias and no
    normalisation number."""
    from functools import partial

    from views_hydranet.utils.utils import choose_model, init_weights

    cfg = loop_config(model=architecture, weight_init="xavier_norm")
    ReproducibilityGate.lock_entropy(np_seed=42, torch_seed=42)
    model = choose_model(cfg, torch.device("cpu"))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model.apply(partial(init_weights, config=cfg))
    after = model.state_dict()
    conv_weights = {f"{n}.weight" for n, m in model.named_modules() if isinstance(m, _CONV)}
    for key, value in after.items():
        if key in conv_weights:
            assert not torch.equal(value, before[key]), f"{key} was not initialised"
        else:
            assert torch.equal(value, before[key]), f"{key} was changed by the initialisation"


def test_a_linear_layer_is_initialised_too():
    from views_hydranet.utils.utils import init_weights

    torch.manual_seed(0)
    layer = nn.Linear(256, 256)
    init_weights(layer, {"weight_init": "xavier_uni"})
    assert float(layer.weight.abs().max()) <= _uniform_bound(layer.weight, "xavier_uni") * 1.000001
    ratio = float(layer.weight.std()) / _expected_std(layer.weight, "xavier_uni")
    assert abs(ratio - 1.0) < 0.02


def test_an_unknown_scheme_is_refused():
    from views_hydranet.utils.utils import init_weights

    with pytest.raises(ValueError, match="Unknown weight_init"):
        init_weights(nn.Conv2d(1, 1, 3), {"weight_init": "norm"})
