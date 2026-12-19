"""Behavioral RED tests for the inference-time non-finite HALT (ADR-003: Fail Loud).

A forecast never returns a value that is not finite. For a distribution body the draw itself
refuses numbers it cannot draw from (``nb_core``, views-hydranet#751), before anything is
delivered or fed back. For a point body ``HydraNetInference._run_pass`` checks each month's value
before it is fed back. The gate's probability is checked for every body.

These tests assert the BEHAVIOR — that a NaN emitted by the model actually HALTS inference —
rather than grepping the source for a ``raise`` statement (the tautological check they replace).
We corrupt the model two ways: (1) wrap ``forward`` so ``output.reg`` carries a NaN, and
(2) set a real weight to NaN via ``torch.no_grad()``. Both must trip the same fail-loud guard.

Setup mirrors tests/distributions/test_rollout_feedback.py (`_make_inf` + `_mock_handler`).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from views_hydranet.architectures.HydraBNrecurrentUnet_06_LSTM4 import (  # noqa: E402
    HydraBNUNet06_LSTM4,
)
from views_hydranet.utils.hydranet_inference import HydraNetInference  # noqa: E402

_FEATURES = ["lr_sb", "lr_ns", "lr_os", "by_sb", "by_ns", "by_os"]


def _make_inf(output_distribution, *, rollout_feedback=None, time_steps=3):
    torch.manual_seed(0)
    model = HydraBNUNet06_LSTM4(3, 16, 1, 0.0, output_distribution=output_distribution).float()
    config = {
        "steps": list(range(1, time_steps + 1)),
        "time_steps": time_steps,
        "regression_targets": ["lr_sb", "lr_ns", "lr_os"],
        "classification_targets": ["by_sb", "by_ns", "by_os"],
        "features": ["lr_sb", "lr_ns", "lr_os"],
        "static_channels": [],
        "n_posterior_samples": 2,
        "n_head_samples": 1,
        "forecast_composition": "self_zeroed",
        "max_forecast_to_training_ratio": 1000.0,
        "np_seed": 42,
        "torch_seed": 1234,
    }
    if rollout_feedback is not None:
        config["rollout_feedback"] = rollout_feedback
    return HydraNetInference(
        model,
        config,
        device="cpu",
        largest_training_values={"lr_sb": 1e9, "lr_ns": 1e9, "lr_os": 1e9},
    )


def _mock_handler(seq_len=6, h=8, w=8):
    tensor = torch.rand(1, seq_len, len(_FEATURES), h, w).abs()

    def to_pytorch(device, include_identities=False):
        return tensor.to(device)

    return SimpleNamespace(
        to_pytorch=to_pytorch,
        channel_map=list(_FEATURES),
        feature_cols=list(_FEATURES),
        time_col="month_id",
        data=None,
    )


# ── the guard actually HALTS on a non-finite emission ─────────────────────


def _poison_one_cell(model):
    orig_forward = model.forward

    def nan_forward(*args, **kwargs):
        out = orig_forward(*args, **kwargs)
        reg = out.reg.clone()
        reg[..., 0, 0] = float("nan")  # poison one cell of the emitted params
        return out._replace(reg=reg)

    model.forward = nan_forward


def test_nonfinite_reg_head_halts_inference():
    """Model emits a NaN in ``output.reg`` -> ``generate_posterior_samples`` raises RuntimeError.

    We wrap ``forward`` (architecture-agnostic) so every call injects a NaN into the activated
    regression params. The draw refuses them; no NaN-poisoned cube is returned."""
    inf = _make_inf("nb")
    _poison_one_cell(inf.model)
    with pytest.raises(RuntimeError, match="count draw is broken"):
        inf.generate_posterior_samples(_mock_handler(), origin=1)


def test_the_log_says_where_in_the_forecast_the_draw_broke(caplog):
    inf = _make_inf("nb")
    _poison_one_cell(inf.model)
    with pytest.raises(RuntimeError):
        inf.generate_posterior_samples(_mock_handler(), origin=1)
    assert "origin 1, pass 0, trajectory 0, month 1" in caplog.text


def test_nonfinite_weight_halts_inference():
    """A NaN WEIGHT (corrupted via ``torch.no_grad()``) propagates to a non-finite emission and the
    forecast HALTS — the honest behavioral analogue of a real numerical explosion, not a source
    grep.

    We NaN the entire final regression-head conv weight so the corruption is guaranteed to reach
    ``output.reg`` regardless of the input, then assert inference fails loud."""
    inf = _make_inf("nb")
    model = inf.model

    # Corrupt the last Conv2d weight in the module tree (the regression emission head sits at the
    # very end of the U-Net), guaranteeing a non-finite reg output.
    last_conv = None
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            last_conv = module
    assert last_conv is not None, "expected at least one Conv2d in the model"
    with torch.no_grad():
        last_conv.weight.fill_(float("nan"))

    # Whichever head the corrupted layer feeds, the first check that meets the NaN stops the run:
    # the gate's probability is looked at before the draw.
    with pytest.raises(RuntimeError, match="gate's probability|count draw is broken"):
        inf.generate_posterior_samples(_mock_handler(), origin=1)


def test_nonfinite_output_of_a_point_body_halts():
    """A point body has no draw to check, so the finiteness check on each month's value is the
    one that fires: a NaN in the network's output must not be fed back or returned."""
    inf = _make_inf("standard")
    _poison_one_cell(inf.model)

    t = _mock_handler().to_pytorch("cpu")
    with pytest.raises(RuntimeError, match="non-finite"):
        inf.predict(t, origin=1, sample_idx=0, feature_names=_FEATURES)
    with pytest.raises(RuntimeError, match="non-finite"):
        inf.generate_posterior_samples(_mock_handler(), origin=1)
