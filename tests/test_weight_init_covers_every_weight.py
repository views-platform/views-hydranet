"""`weight_init` initialises every weight it names (story #816, #761).

Until 2026-12-21 `init_weights` touched only `nn.Conv2d` and `nn.Linear`. The twelve upsampling
layers (`nn.ConvTranspose2d` in the base architecture, an `nn.Conv2d` that `NearestConvUp` hid
from the pass in `UpsampleConv2`) kept torch's default: about 27% of the weights. Now every
convolution weight follows the named scheme. Biases are not touched (the forget-gate start of #774
is a bias), and BatchNorm keeps weight 1 and bias 0.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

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


def test_batchnorm_keeps_weight_one_and_bias_zero():
    model = _model("UpsampleConv2", "xavier_norm")
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert norms
    for m in norms:
        assert torch.equal(m.weight, torch.ones_like(m.weight))
        assert torch.equal(m.bias, torch.zeros_like(m.bias))
