"""The squared-error body uses the head's raw output as it is (ADR-085, #865).

It estimates log1p of deaths. A softplus on that estimate is flat far below zero: the output is 0
and so is the gradient, so a head that gets there stops learning. Batch normalisation hid that.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

from tests.conftest import config_3target  # noqa: E402
from tests.train.conftest import loop_config, loop_handler  # noqa: E402
from views_hydranet.body.bodies import build_body  # noqa: E402
from views_hydranet.body.vocabulary import BODY_NAMES, body_name  # noqa: E402
from views_hydranet.train import training_engine  # noqa: E402
from views_hydranet.train.train_model import train_model_artifact  # noqa: E402
from views_hydranet.utils.hydranet_inference import HydraNetInference  # noqa: E402
from views_hydranet.utils.model_artifact_fetcher import (  # noqa: E402
    ModelArtifactFetcher,
    body_record_from_old_sidecar,
)
from views_hydranet.utils.utils import choose_loss, choose_model  # noqa: E402

CPU = torch.device("cpu")
BODY, REMOVED = "mse_identity_point", "mse_softplus_point"
HEADS = ("dec_conv4_head1_reg", "dec_conv4_head2_reg", "dec_conv4_head3_reg")


def _cfg(**overrides):
    return loop_config(body=BODY, output_channels=1, dropout_rate=0.0, **overrides)


def _forward(model):
    torch.manual_seed(0)
    x = torch.rand(1, 6, 8, 8)
    return model(x, model.init_hTtime(model.base, 8, 8))


# ── 🟩 the output is the raw output ─────────────────────────────────────────────────────────


def test_the_models_output_is_the_heads_raw_output_and_can_be_negative():
    model = choose_model(_cfg(), CPU).train()
    with torch.no_grad():
        for head in HEADS:
            getattr(model, head).bias.fill_(-3.0)
    out = _forward(model)
    assert torch.equal(out.reg, out.reg_latent)
    assert bool((out.reg < 0).any())
    assert bool((_forward(model.eval()).reg < 0).any())


def test_the_bias_of_an_untrained_head_starts_at_log_one_and_a_half():
    """After `make()`, which also runs the weight initialisation."""
    model, *_ = training_engine.make(_cfg(), CPU)
    for head in HEADS:
        bias = getattr(model, head).bias.detach()
        assert torch.allclose(bias, torch.full_like(bias, math.log(1.5))), head


def test_a_head_far_below_zero_still_learns():
    """Through the real network: the gradient that reaches the head's own weights. With a softplus
    it is exactly 0 here."""
    model = choose_model(_cfg(), CPU).train()
    with torch.no_grad():
        model.dec_conv4_head1_reg.bias.fill_(-200.0)
    body = build_body(_cfg(), choose_loss(_cfg(), CPU)[0])
    body.loss(_forward(model).reg_latent, torch.full((1, 8, 8), 2.0), 0).backward()
    assert float(model.dec_conv4_head1_reg.weight.grad.abs().sum()) > 1.0


def test_a_saved_model_comes_back_without_an_activation(tmp_path):
    cfg = _cfg(run_type="calibration")
    model, _ = train_model_artifact(
        SimpleNamespace(artifacts=tmp_path), cfg, CPU, loop_handler(cfg)
    )
    (saved,) = tmp_path.glob("*.pt")
    assert json.loads(saved.with_suffix(".pt.config.json").read_text())["body"] == BODY
    reloaded, _ = ModelArtifactFetcher(
        path_model_artifacts=tmp_path,
        path_latest_model_artifacts=MagicMock(),
        config=cfg,
        add_config_function=lambda _: None,
        device=CPU,
    ).fetch_model_artifact(model_artifact_name=saved.stem)
    for both in (model, reloaded):
        with torch.no_grad():
            both.dec_conv4_head1_reg.bias.fill_(-3.0)
        both.eval()
    out = _forward(reloaded).reg
    assert bool((out < 0).any()), "an activation on the reloaded head would hide these"
    assert torch.equal(out, _forward(model).reg)


def test_the_forecast_hands_on_the_output_as_it_is_negative_values_included():
    """Nothing is bounded: an estimate below zero is delivered as less than no deaths (ADR-085)."""
    inference = HydraNetInference(
        choose_model(_cfg(), CPU),
        {"regression_targets": ["lr_f1"], "torch_seed": 0},
        device="cpu",
    )
    reg = torch.tensor([[[[-2.5, 0.0, 3.0]]]])
    assert torch.equal(inference._emit_magnitude(reg, torch.full_like(reg, 0.5)), reg)


# ── 🟫 the removed body ─────────────────────────────────────────────────────────────────────


def _config_class(config):
    from views_hydranet.utils.config_initializer import HydraNetConfig

    return HydraNetConfig(**config_3target(**config))


@pytest.mark.parametrize("read", [body_name, _config_class], ids=["raw config", "config class"])
def test_the_body_with_the_softplus_is_refused_and_the_message_says_what_to_do(read):
    assert REMOVED not in BODY_NAMES
    with pytest.raises(ValueError) as refused:
        read({"body": REMOVED})
    for said in ("was removed", "ADR-085", BODY, "0.3.1"):
        assert said in str(refused.value)


def test_a_config_in_the_old_spelling_of_that_body_is_told_so_and_not_given_the_new_one():
    with pytest.raises(ValueError) as refused:
        body_name({"loss_reg": "mse", "output_distribution": "standard"})
    assert f"trained body={REMOVED!r}" in str(refused.value)
    assert "write that" not in str(refused.value)


@pytest.mark.parametrize(
    "record",
    [
        {"body": REMOVED},
        {"output_distribution": "standard", "reg_activation": "softplus", "loss_reg": "mse"},
        {"output_distribution": "standard", "reg_activation": "softplus"},
    ],
    ids=["body", "old spelling", "old spelling, no loss"],
)
def test_a_saved_model_with_a_softplus_is_not_rebuilt_without_one(record):
    """The weights would load without an error and forecast other numbers."""
    record = {**{k: v for k, v in _cfg().items() if k != "body"}, **record}
    with pytest.raises(ValueError, match="0.3.1"):
        choose_model(body_record_from_old_sidecar(record, "old.pt"), CPU)
