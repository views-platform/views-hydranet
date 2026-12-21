"""Training that feeds back its own draw gives the same weights twice from the same seed (#814).

The training draw uses torch's global random stream, not a named one as the forecast does
(#762, item 1). That is not a reproducibility fault as long as the global stream is fixed by the
seed: ``ReproducibilityGate.lock_entropy`` sets it before ``make()``. This test runs scheduled
sampling with the draw at every step, twice, and compares every weight and buffer.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from views_hydranet.distributions import sampling  # noqa: E402
from views_hydranet.infrastructure.reproducibility_gate import ReproducibilityGate  # noqa: E402
from views_hydranet.train.training_engine import make, training_loop  # noqa: E402

from .conftest import loop_config, loop_handler  # noqa: E402


def _config():
    return loop_config(
        body="nll_softplus_nb",
        forecast_composition="soft_gate",
        rollout_feedback="sample",
        transformations={"log1p": ["lr_f1", "lr_f2", "lr_f3"]},
        ss_schedule="linear",
        ss_epsilon_max=1.0,
        ss_warmup_lessons=0,
        ss_feedback="sample",
        total_lessons=3,
        bn_recalibrate=False,
        # As in production: only the counts are input, so a fed-back draw replaces all of them.
        features=["lr_f1", "lr_f2", "lr_f3"],
        input_channels=3,
    )


def _train_once(cfg):
    ReproducibilityGate.lock_entropy(np_seed=cfg["np_seed"], torch_seed=cfg["torch_seed"])
    device = torch.device("cpu")
    model, criterion, optimizer, scheduler = make(cfg, device)
    training_loop(cfg, model, criterion, optimizer, scheduler, loop_handler(cfg), device)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_training_with_fed_back_draws_is_reproducible_from_the_seed(monkeypatch):
    cfg = _config()
    calls = []
    original = sampling.draw_per_target
    monkeypatch.setattr(
        sampling, "draw_per_target", lambda *a, **k: (calls.append(1), original(*a, **k))[1]
    )
    first = _train_once(cfg)
    assert calls, "the vehicle never fed back a draw, so it tests nothing"
    second = _train_once(cfg)
    assert first.keys() == second.keys()
    differ = [k for k in first if not torch.equal(first[k], second[k])]
    assert not differ, f"weights differ between two runs from the same seed: {differ[:5]}"


def test_the_training_draw_follows_the_global_stream_the_seed_sets():
    """Production passes no generator, so the draw must come from the global stream that
    ``lock_entropy`` seeds: same global seed, same draw; another seed, another draw. A generator
    fixed inside the code would pass the test above and ignore ``torch_seed``."""
    from tests.train.test_feedback_parity import _reg_and_gate
    from views_hydranet.distributions import resolve_family
    from views_hydranet.train.training_engine import _family_feedback_log1p

    fam = resolve_family("nb")
    reg, prob = _reg_and_gate(fam)

    def draw_after(seed):
        torch.manual_seed(seed)
        return _family_feedback_log1p(reg, fam, "sample", prob, "soft_gate", None, None)

    assert torch.equal(draw_after(1), draw_after(1))
    assert not torch.equal(draw_after(1), draw_after(2)), "the draw ignores the global seed"
