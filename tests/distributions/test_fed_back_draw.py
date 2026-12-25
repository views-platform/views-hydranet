"""One way to draw the fed-back value, for training and for the forecast (story #814, #762).

Until 2026-12-21 the draw and the gate were written out twice: in ``_family_feedback_log1p``
(training) and in ``HydraNetInference._draw_month`` (forecast). A parity test kept the two equal.
Now both call ``draw_per_target`` and ``apply_gate_to_draws``, so a new body is drawn the same way
in both places by construction.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from views_hydranet.distributions import resolve_family  # noqa: E402
from views_hydranet.distributions.sampling import (  # noqa: E402
    apply_gate_to_draws,
    draw_per_target,
)


def _params(fam, b=2, h=4, w=5, n_reg=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.cat(
        [
            fam.activate(torch.randn(b, h, w, fam.n_params, generator=g)).permute(0, 3, 1, 2)
            for _ in range(n_reg)
        ],
        dim=1,
    )


@pytest.mark.parametrize("fam_name", ["nb", "truncated_nb", "mixture_nb", "exp_nb"])
def test_draw_per_target_draws_each_target_from_its_own_numbers(fam_name):
    fam = resolve_family(fam_name)
    params = _params(fam)
    draws = draw_per_target(params, fam, torch.Generator().manual_seed(1))
    assert draws.shape == (2, 3, 4, 5)
    npar = fam.n_params
    # Each target drawn by hand from its own numbers, in target order on one stream.
    g = torch.Generator().manual_seed(1)
    for j in range(3):
        own = fam.sample(params[:, j * npar : (j + 1) * npar].permute(0, 2, 3, 1), 1, g)
        assert torch.equal(draws[:, j], own.squeeze(-1)), f"target {j}"


def test_self_zeroed_leaves_the_draws_unchanged():
    draws = torch.rand(2, 3, 4, 5) * 10
    gate = torch.rand(2, 3, 4, 5)
    out = apply_gate_to_draws(draws, gate, "self_zeroed", None, torch.Generator().manual_seed(0))
    assert torch.equal(out, draws)


def test_threshold_gate_keeps_exactly_the_cells_at_or_above_the_threshold():
    draws = torch.full((1, 3, 4, 5), 7.0)
    gate = torch.rand(1, 6, 4, 5, generator=torch.Generator().manual_seed(2))  # 6: gate has more
    gate[0, 0, 0, :] = 0.5  # exactly on the threshold: kept
    out = apply_gate_to_draws(draws, gate, "threshold_gate", 0.5, torch.Generator().manual_seed(0))
    keep = gate[:, :3] >= 0.5
    assert torch.equal(out, torch.where(keep, draws, torch.zeros_like(draws)))


def test_soft_gate_keeps_each_cell_with_the_chance_its_own_gate_gives():
    n = 20000
    draws = torch.full((1, 3, 1, n), 7.0)
    gate = torch.empty(1, 6, 1, n)
    gate[:, 0], gate[:, 1], gate[:, 2] = 0.0, 1.0, 0.2  # targets 0, 1, 2
    gate[:, 3:] = 0.9  # gates beyond the targets are not used
    out = apply_gate_to_draws(draws, gate, "soft_gate", None, torch.Generator().manual_seed(3))
    assert torch.equal(out[:, 0], torch.zeros_like(out[:, 0]))
    assert torch.equal(out[:, 1], draws[:, 1])
    assert set(out[:, 2].unique().tolist()) <= {0.0, 7.0}
    kept = float((out[:, 2] > 0).float().mean())
    assert abs(kept - 0.2) < 0.02, kept  # 0.2 +- 7 standard errors at n = 20000


class _Sentinels:
    """Stand-ins for the two shared functions: the draw is 7 everywhere, the gate makes it 3."""

    def __init__(self):
        self.calls = []

    def draw(self, params, family, generator):
        self.calls.append("draw")
        b, _, h, w = params.shape
        return torch.full((b, params.shape[1] // family.n_params, h, w), 7.0)

    def gate(self, draws, gate, composition, threshold, generator):
        self.calls.append("gate")
        return torch.full_like(draws, 3.0)


def test_the_forecast_delivers_and_feeds_back_what_the_shared_functions_return(monkeypatch):
    from tests.train.test_feedback_parity import _make_inference, _reg_and_gate
    from views_hydranet.utils import hydranet_inference

    stand_in = _Sentinels()
    monkeypatch.setattr(hydranet_inference, "draw_per_target", stand_in.draw)
    monkeypatch.setattr(hydranet_inference, "apply_gate_to_draws", stand_in.gate)
    fam = resolve_family("nb")
    reg, prob = _reg_and_gate(fam)
    delivered, fed = _make_inference("nb", "soft_gate")._draw_month(
        reg, prob, torch.Generator().manual_seed(0), context="test"
    )
    assert stand_in.calls == ["draw", "gate"]
    assert torch.equal(delivered, torch.full_like(delivered, 3.0))
    assert torch.equal(fed, torch.log1p(torch.full_like(fed, 3.0)))


def test_training_feeds_back_what_the_shared_functions_return(monkeypatch):
    from tests.train.test_feedback_parity import _reg_and_gate
    from views_hydranet.distributions import sampling
    from views_hydranet.train.training_engine import _family_feedback_log1p

    stand_in = _Sentinels()
    monkeypatch.setattr(sampling, "draw_per_target", stand_in.draw)
    monkeypatch.setattr(sampling, "apply_gate_to_draws", stand_in.gate)
    fam = resolve_family("nb")
    reg, prob = _reg_and_gate(fam)
    fed = _family_feedback_log1p(reg, fam, "sample", prob, "soft_gate", None, None)
    assert stand_in.calls == ["draw", "gate"]
    assert torch.equal(fed, torch.log1p(torch.full_like(fed, 3.0)))


def test_the_correlated_gate_of_the_fed_back_value_uses_gate_j_for_target_j():
    """Diagnostic path (`feedback_length_scale`): target j's fed-back value is masked by gate j.

    Gates 0-2 are 1 and gates 3-5 are 0, so the right gates keep every draw and any other slice
    keeps none."""
    from tests.train.test_feedback_parity import _make_inference, _reg_and_gate

    fam = resolve_family("nb")
    reg, _ = _reg_and_gate(fam)
    prob = torch.cat([torch.ones(2, 3, 6, 6), torch.zeros(2, 3, 6, 6)], dim=1)
    inf = _make_inference("nb", "soft_gate")
    inf._feedback_length_scale = 2.0
    inf._fb_correlated_gen = torch.Generator().manual_seed(4)
    delivered, fed = inf._draw_month(reg, prob, torch.Generator().manual_seed(0), context="t")
    assert (delivered > 0).any()
    assert torch.equal(fed, torch.log1p(delivered))
