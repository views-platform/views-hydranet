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
