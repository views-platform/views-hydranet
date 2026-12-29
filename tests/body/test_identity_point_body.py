"""The body `mse_identity_point` (#863): squared error on log1p of deaths, the head's raw output
used as it is.

`mse_softplus_point` puts a softplus on an output that estimates a logarithm. Far below zero a
softplus is flat: the output is 0, and so is the gradient, so a head that drifts there stops
learning. One experiment needs a squared-error body without that, so that a network that dies is
not read as the effect of what the experiment changes. The new body differs from
`mse_softplus_point` in the activation (none) and in the head's starting value, log(1.5), and in
nothing else.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from tests.conftest import config_3target  # noqa: E402
from tests.train.conftest import loop_config, loop_handler  # noqa: E402
from views_hydranet.body.bodies import MeanSquaredErrorBody, build_body  # noqa: E402
from views_hydranet.body.vocabulary import BODY_NAMES  # noqa: E402
from views_hydranet.train import training_engine  # noqa: E402
from views_hydranet.train.train_model import train_model_artifact  # noqa: E402
from views_hydranet.utils.hydranet_inference import HydraNetInference  # noqa: E402
from views_hydranet.utils.model_artifact_fetcher import ModelArtifactFetcher  # noqa: E402
from views_hydranet.utils.utils import choose_loss, choose_model  # noqa: E402

CPU = torch.device("cpu")
IDENTITY = "mse_identity_point"
SOFTPLUS = "mse_softplus_point"
HEADS = ("dec_conv4_head1_reg", "dec_conv4_head2_reg", "dec_conv4_head3_reg")


def _cfg(body, **overrides):
    return loop_config(body=body, output_channels=1, dropout_rate=0.0, **overrides)


def _body(body):
    cfg = _cfg(body)
    return build_body(cfg, choose_loss(cfg, CPU)[0])


def _forward(model, seed=0):
    torch.manual_seed(seed)
    x = torch.rand(1, 6, 8, 8)
    return model(x, model.init_hTtime(model.base, 8, 8))


# ── the vocabulary ──────────────────────────────────────────────────────────────────────────


def test_the_row_says_squared_error_no_activation_and_an_estimate_of_the_transformed_target():
    row = BODY_NAMES[IDENTITY]
    assert (row.distribution, row.loss_name, row.activation) == ("standard", "mse", "identity")
    assert row.has_distribution is False
    assert row.output_estimates_target is True
    assert row.forecast_in_target_units is False
    assert type(choose_loss(_cfg(IDENTITY), CPU)[0]) is nn.MSELoss


def test_a_record_in_the_old_spelling_still_means_the_softplus_body():
    """Two rows now have a `standard` head and squared error. A record from before `body`
    existed was trained with a softplus, whatever the order of the rows."""
    from views_hydranet.body.vocabulary import body_value_for_old_spelling

    assert body_value_for_old_spelling("mse", "standard") == SOFTPLUS
    assert body_value_for_old_spelling("mse", None) == SOFTPLUS


# ── the output is the raw output ────────────────────────────────────────────────────────────


def test_the_models_output_is_the_heads_raw_output_and_can_be_negative():
    model = choose_model(_cfg(IDENTITY), CPU)
    with torch.no_grad():
        for head in HEADS:
            getattr(model, head).bias.fill_(-3.0)
    model.train()
    out = _forward(model)
    assert torch.equal(out.reg, out.reg_latent)
    assert bool((out.reg < 0).any())
    model.eval()
    assert bool((_forward(model).reg < 0).any())


def test_the_softplus_body_is_built_as_before():
    model = choose_model(_cfg(SOFTPLUS), CPU)
    assert model._reg_activation is torch.nn.functional.softplus
    model.train()
    out = _forward(model)
    assert torch.equal(out.reg, torch.nn.functional.softplus(out.reg_latent))
    assert type(_body(SOFTPLUS)) is MeanSquaredErrorBody


def test_the_body_reads_the_raw_output_as_it_is():
    body = _body(IDENTITY)
    assert type(body).__name__ == "IdentityMeanSquaredErrorBody"
    assert (body.width, body.can_sample, body.requires_all_cells) == (1, False, False)
    assert body.converts_target_to_counts is False
    raw = torch.randn(2, 3, 8, 8) * 5
    target = torch.rand(2, 3, 8, 8)
    assert torch.equal(body.activate(raw), raw)
    for j in range(3):
        assert torch.equal(
            body.loss(raw, target[:, j], j), ((raw[:, j] - target[:, j]) ** 2).mean()
        )
    mask = target[:, 0] > 0.5
    assert torch.equal(
        body.loss(raw, target[:, 0], 0, mask=mask),
        ((raw[:, 0][mask] - target[:, 0][mask]) ** 2).mean(),
    )


# ── far below zero it still has a gradient ──────────────────────────────────────────────────


@pytest.mark.parametrize("depth", [-30.0, -200.0])
def test_far_below_zero_the_new_body_has_a_gradient_and_the_softplus_body_has_none(depth):
    """At -200 a float32 softplus has a gradient of exactly 0; at -30 it is 1e-13 of the new
    body's. The new body's gradient is that of a squared error: 2 * (output - target) / cells."""
    target = torch.full((1, 8, 8), 2.0)
    gradients = {}
    for name in (IDENTITY, SOFTPLUS):
        raw = torch.full((1, 3, 8, 8), depth, requires_grad=True)
        _body(name).loss(raw, target, 0).backward()
        gradients[name] = raw.grad[:, 0]
    expected = torch.full((1, 8, 8), 2 * (depth - 2.0) / 64)
    assert torch.allclose(gradients[IDENTITY], expected, rtol=1e-6)
    assert float(gradients[SOFTPLUS].abs().max()) <= 1e-12 * float(gradients[IDENTITY].abs().min())
    if depth == -200.0:
        assert float(gradients[SOFTPLUS].abs().max()) == 0.0


def test_a_head_far_below_zero_still_learns_in_the_real_network():
    """The same through the model: the gradient that reaches the head's own weights."""
    reached = {}
    for name in (IDENTITY, SOFTPLUS):
        cfg = _cfg(name)
        model = choose_model(cfg, CPU)
        with torch.no_grad():
            model.dec_conv4_head1_reg.bias.fill_(-200.0)
        model.train()
        out = _forward(model)
        body = build_body(cfg, choose_loss(cfg, CPU)[0])
        body.loss(out.reg_latent, torch.full((1, 8, 8), 2.0), 0).backward()
        reached[name] = float(model.dec_conv4_head1_reg.weight.grad.abs().sum())
    assert reached[IDENTITY] > 1.0
    assert reached[SOFTPLUS] == 0.0


# ── the starting value ──────────────────────────────────────────────────────────────────────


def test_the_bias_of_an_untrained_head_starts_at_log_one_and_a_half():
    """After `make()`, which also runs the weight initialisation: the BIAS of each of the three
    heads is log(1.5). The output is log(1.5) only where nothing comes from the layer below,
    which this test arranges by setting the head's weights to zero. With the head's own random
    starting weights the output's average is not log(1.5), and differs between arms."""
    model, *_ = training_engine.make(_cfg(IDENTITY), CPU)
    start = torch.tensor(math.log(1.5), dtype=torch.float32)
    for head in HEADS:
        bias = getattr(model, head).bias
        assert torch.equal(bias.detach(), start.expand_as(bias)), head
        with torch.no_grad():
            getattr(model, head).weight.zero_()
    model.eval()
    out = _forward(model).reg
    assert torch.equal(out, start.expand_as(out))


def test_the_softplus_bodys_head_keeps_its_own_start():
    """Unchanged: the bias torch draws, the same numbers as a model built without any body
    argument at the same seed."""
    from views_hydranet.architectures.registry import get_architecture

    torch.manual_seed(11)
    softplus = choose_model(_cfg(SOFTPLUS), CPU)
    torch.manual_seed(11)
    plain = get_architecture("HydraBNUNet06_LSTM4")(6, 16, 1, 0.0)
    for head in HEADS:
        assert torch.equal(getattr(softplus, head).bias, getattr(plain, head).bias)
        assert not torch.allclose(
            getattr(softplus, head).bias, torch.tensor(math.log(1.5)), atol=1e-3
        )


def test_the_start_draws_nothing_so_every_other_weight_starts_as_with_the_softplus_body():
    a, *_ = training_engine.make(_cfg(IDENTITY), CPU)
    b, *_ = training_engine.make(_cfg(SOFTPLUS), CPU)
    differing = [k for k, v in a.state_dict().items() if not torch.equal(v, b.state_dict()[k])]
    assert differing == [f"{head}.bias" for head in HEADS]


# ── training, saving, loading ───────────────────────────────────────────────────────────────


def test_a_body_on_a_model_built_for_the_other_activation_is_refused_at_the_first_step():
    for body, model_body in ((IDENTITY, SOFTPLUS), (SOFTPLUS, IDENTITY)):
        cfg = _cfg(body)
        _, criterion, optimizer, scheduler = training_engine.make(cfg, CPU)
        other, *_ = training_engine.make(_cfg(model_body), CPU)
        with pytest.raises(RuntimeError, match="was not built for this body"):
            training_engine.training_loop(
                cfg, other, criterion, optimizer, scheduler, loop_handler(cfg), CPU
            )


def test_a_short_run_trains_saves_and_reloads_to_the_same_output(tmp_path):
    cfg = _cfg(IDENTITY, run_type="calibration")
    model, _ = train_model_artifact(
        SimpleNamespace(artifacts=tmp_path), cfg, CPU, loop_handler(cfg)
    )
    assert model.body == IDENTITY
    (saved,) = sorted(tmp_path.glob("*.pt"))
    record = json.loads(saved.with_suffix(".pt.config.json").read_text())
    assert record["body"] == IDENTITY
    for old_setting in ("loss_reg", "output_distribution", "reg_activation", "n_head_samples"):
        assert old_setting not in record

    reloaded, _ = ModelArtifactFetcher(
        path_model_artifacts=tmp_path,
        path_latest_model_artifacts=MagicMock(),
        config=cfg,
        add_config_function=lambda _: None,
        device=CPU,
    ).fetch_model_artifact(model_artifact_name=saved.stem)
    assert reloaded.body == IDENTITY
    for both in (model, reloaded):
        with torch.no_grad():
            both.dec_conv4_head1_reg.bias.fill_(-3.0)
        both.eval()
    out = _forward(reloaded).reg
    assert bool((out < 0).any()), "a softplus on the reloaded head would hide every negative value"
    assert torch.equal(out, _forward(model).reg)


def test_the_forecast_hands_on_the_output_as_it_is_negative_values_included():
    """`_emit_magnitude` of a body without a distribution: nothing is applied, nothing bounded."""
    model = choose_model(_cfg(IDENTITY), CPU)
    inference = HydraNetInference(
        model, {"regression_targets": ["lr_f1"], "torch_seed": 0}, device="cpu"
    )
    reg = torch.tensor([[[[-2.5, 0.0, 3.0]]]])
    assert torch.equal(inference._emit_magnitude(reg, torch.full_like(reg, 0.5)), reg)


# ── the config ──────────────────────────────────────────────────────────────────────────────


def test_the_config_accepts_the_body_and_refuses_what_a_body_without_a_distribution_cannot_do():
    """The two refusals are older than this body and are left as they are: such a body cannot
    draw, so it gives one trajectory per pass and feeds back its output."""
    from views_hydranet.utils.config_initializer import HydraNetConfig

    config = HydraNetConfig(**config_3target(body=IDENTITY))
    assert (config.body_distribution, config.body_loss) == ("standard", "mse")
    assert config.n_head_samples == 1
    with pytest.raises(ValueError, match="n_head_samples"):
        HydraNetConfig(**config_3target(body=IDENTITY, n_head_samples=4))
    with pytest.raises(ValueError, match="rollout_feedback"):
        HydraNetConfig(**config_3target(body=IDENTITY, rollout_feedback="sample"))
    assert HydraNetConfig(**config_3target(body=IDENTITY, body_supervision="active")) is not None
