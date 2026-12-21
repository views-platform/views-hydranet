"""Training feeds back a draw for a distribution body, never the mean (story #815, #762).

Two changes:
- ``ss_feedback`` follows the body when it is not set (a draw for a distribution body, the
  prediction itself for a point body), and ``'mean'`` is refused for a distribution body. Until
  2026-12-21 the default was ``'mean'``, which scheduled sampling and the pushforward loss would
  have fed back (ADR-070: a distribution body feeds back a draw).
- With scheduled sampling on, a draw is made only when the next step uses it. Until then one was
  made at every step, also at the last step, whose draw is never used.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from tests._body_for import family_loss_and_body  # noqa: E402
from views_hydranet.train import training_engine  # noqa: E402
from views_hydranet.utils.config_initializer import HydraNetConfig  # noqa: E402

from .conftest import make_sequence  # noqa: E402


class _MTL(nn.Module):
    def forward(self, losses):  # noqa: D102
        return losses.sum()


def _config(**overrides):
    from tests.test_scheduled_sampling import TestGreenConfigAcceptance

    base = TestGreenConfigAcceptance()._base_config(
        ss_schedule="linear", ss_warmup_lessons=5, ss_epsilon_max=0.0
    )
    base.update(overrides)
    return HydraNetConfig(**base)


def test_unset_ss_feedback_is_a_draw_for_a_distribution_body():
    cfg = _config(body="nll_softplus_nb", forecast_composition="soft_gate", n_head_samples=1)
    assert cfg.ss_feedback == "sample"


def test_unset_ss_feedback_is_the_prediction_for_a_point_body():
    assert _config(body="mse_softplus_point").ss_feedback == "mean"


@pytest.mark.parametrize("epsilon", [0.0, 0.5])
def test_mean_feedback_is_refused_for_a_distribution_body(epsilon):
    with pytest.raises(ValueError, match="ADR-070"):
        _config(
            body="nll_softplus_nb",
            forecast_composition="soft_gate",
            n_head_samples=1,
            ss_feedback="mean",
            ss_epsilon_max=epsilon,
        )


def _draws_made(monkeypatch, epsilon, *, T=6, seed=0):
    calls = []
    original = training_engine._family_feedback_log1p
    monkeypatch.setattr(
        training_engine,
        "_family_feedback_log1p",
        lambda *a, **k: (calls.append(1), original(*a, **k))[1],
    )
    x, model, h, idx, fam = make_sequence(seed=seed, T=T)
    torch.manual_seed(seed)
    training_engine._process_sequence(
        x,
        model,
        h,
        **family_loss_and_body("nb", fam),
        criterion_class=nn.BCEWithLogitsLoss(),
        multitaskloss_instance=_MTL(),
        idx=idx,
        device=torch.device("cpu"),
        family=fam,
        ss_feedback="sample",
        forecast_composition="soft_gate",
        ss_epsilon=epsilon,
    )
    return len(calls)


def test_every_step_that_feeds_back_gets_one_draw_and_no_other_step_does(monkeypatch):
    # T months give T - 1 steps; steps 2 .. T-1 can take the draw of the step before.
    assert _draws_made(monkeypatch, 1.0, T=6) == 4


def test_no_draw_is_made_when_no_step_uses_one(monkeypatch):
    assert _draws_made(monkeypatch, 1e-12, T=6) == 0


def test_the_sequence_function_feeds_back_a_draw_unless_told_otherwise():
    import inspect

    default = (
        inspect.signature(training_engine._process_sequence).parameters["ss_feedback"].default
    )
    assert default == "sample"


@pytest.mark.parametrize("stated", [None, "sample"])
def test_training_passes_on_a_draw_for_a_distribution_body(monkeypatch, stated):
    """`train()` passes what the config states, and a plain dict without the key follows the
    body, as HydraNetConfig does."""
    from views_hydranet.infrastructure.reproducibility_gate import ReproducibilityGate

    from .conftest import loop_config, loop_handler

    seen = []
    original = training_engine._process_sequence

    def spy(*a, **k):
        seen.append(k["ss_feedback"])
        return original(*a, **k)

    monkeypatch.setattr(training_engine, "_process_sequence", spy)
    cfg = loop_config(
        body="nll_softplus_nb",
        forecast_composition="soft_gate",
        rollout_feedback="sample",
        transformations={"log1p": ["lr_f1", "lr_f2", "lr_f3"]},
        features=["lr_f1", "lr_f2", "lr_f3"],
        input_channels=3,
        bn_recalibrate=False,
    )
    if stated is not None:
        cfg["ss_feedback"] = stated
    ReproducibilityGate.lock_entropy(np_seed=42, torch_seed=42)
    device = torch.device("cpu")
    model, criterion, optimizer, scheduler = training_engine.make(cfg, device)
    training_engine.training_loop(
        cfg, model, criterion, optimizer, scheduler, loop_handler(cfg), device
    )
    assert seen and set(seen) == {"sample"}


def test_each_element_takes_the_draw_exactly_when_it_was_decided_to(monkeypatch):
    """Batch of four, epsilon 0.5. The per-element decisions come from a stand-in for
    ``torch.rand`` whose pattern changes on every call, so the test knows each decision and a
    second, independent decision would not line up with it. At every step, an element decided
    'yes' at the step before reads the draw, and an element decided 'no' reads the record."""
    B, T = 4, 6
    seqs = [make_sequence(seed=s, T=T) for s in range(B)]
    x = torch.cat([s[0] for s in seqs], dim=0)
    _, model, _, idx, fam = seqs[0]
    h = model.init_hTtime(model.base, x.shape[-2], x.shape[-1]).float().expand(B, -1, -1, -1)
    h = h.contiguous()

    decisions, draws, inputs = [], [], []
    real_rand = torch.rand

    def rand(*shape, **kw):
        if tuple(shape) == (B, 1, 1, 1):
            k = len(decisions)
            pattern = torch.tensor([0.1 if (b + k) % 3 else 0.9 for b in range(B)])
            decisions.append(pattern.view(B, 1, 1, 1) < 0.5)
            return pattern.view(B, 1, 1, 1)
        return real_rand(*shape, **kw)

    monkeypatch.setattr(training_engine.torch, "rand", rand)
    original = training_engine._family_feedback_log1p
    monkeypatch.setattr(
        training_engine,
        "_family_feedback_log1p",
        lambda *a, **k: (lambda out: (draws.append(out.detach().clone()), out)[1])(
            original(*a, **k)
        ),
    )
    forward = model.forward
    monkeypatch.setattr(
        model,
        "forward",
        lambda inp, hh: (inputs.append(inp.detach().clone()), forward(inp, hh))[1],
    )
    torch.manual_seed(0)
    training_engine._process_sequence(
        x,
        model,
        h,
        **family_loss_and_body("nb", fam),
        criterion_class=nn.BCEWithLogitsLoss(),
        multitaskloss_instance=_MTL(),
        idx=idx,
        device=torch.device("cpu"),
        family=fam,
        ss_feedback="sample",
        forecast_composition="soft_gate",
        ss_epsilon=0.5,
    )
    # One decision per step that has a next step; one draw per decision with any 'yes'.
    assert len(decisions) == T - 2
    assert len(draws) == sum(bool(d.any()) for d in decisions)
    fed = iter(draws)
    took_draw = took_record = 0
    for i, d in enumerate(decisions):
        draw = next(fed) if d.any() else None
        given = inputs[i + 1][:, : len(idx.feat)]
        record = x[:, i + 1, idx.feat]
        for b in range(B):
            if d[b]:
                assert torch.equal(given[b], draw[b]), f"step {i + 1}, element {b}: not the draw"
                took_draw += 1
            else:
                assert torch.equal(given[b], record[b]), (
                    f"step {i + 1}, element {b}: not the record"
                )
                took_record += 1
    assert took_draw and took_record
