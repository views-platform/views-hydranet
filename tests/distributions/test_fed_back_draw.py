"""One way to draw the fed-back value, for training and for the forecast (story #814, #762).

Until 2026-12-21 the draw and the gate were written out twice: in ``_family_feedback_log1p``
(training) and in ``HydraNetInference._draw_month`` (forecast). A parity test kept the two equal.
Now both call ``draw_per_target`` and ``apply_gate_to_draws``, so a new body is drawn the same way
in both places by construction.
"""

from __future__ import annotations

import ast
import inspect
import textwrap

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


@pytest.mark.parametrize("fam_name", ["nb", "truncated_nb", "mixture_nb"])
def test_draw_per_target_draws_each_target_from_its_own_numbers(fam_name):
    fam = resolve_family(fam_name)
    params = _params(fam)
    draws = draw_per_target(params, fam, torch.Generator().manual_seed(1))
    assert draws.shape == (2, 3, 4, 5)
    npar = fam.n_params
    # target 1 drawn alone with the same generator state after target 0 gives the same numbers
    g = torch.Generator().manual_seed(1)
    first = fam.sample(params[:, :npar].permute(0, 2, 3, 1), 1, g).squeeze(-1)
    second = fam.sample(params[:, npar : 2 * npar].permute(0, 2, 3, 1), 1, g).squeeze(-1)
    assert torch.equal(draws[:, 0], first)
    assert torch.equal(draws[:, 1], second)


def test_self_zeroed_leaves_the_draws_unchanged():
    draws = torch.rand(2, 3, 4, 5) * 10
    gate = torch.rand(2, 3, 4, 5)
    out = apply_gate_to_draws(draws, gate, "self_zeroed", None, torch.Generator().manual_seed(0))
    assert torch.equal(out, draws)


def test_threshold_gate_keeps_exactly_the_cells_at_or_above_the_threshold():
    draws = torch.full((1, 3, 4, 5), 7.0)
    gate = torch.rand(1, 6, 4, 5, generator=torch.Generator().manual_seed(2))  # 6: gate has more
    out = apply_gate_to_draws(draws, gate, "threshold_gate", 0.5, torch.Generator().manual_seed(0))
    keep = gate[:, :3] >= 0.5
    assert torch.equal(out, torch.where(keep, draws, torch.zeros_like(draws)))


def _calls_in(func) -> set[str]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    return {
        n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
    }


def test_training_and_forecast_draw_through_the_same_two_functions():
    from views_hydranet.train.training_engine import _family_feedback_log1p
    from views_hydranet.utils.hydranet_inference import HydraNetInference

    for func in (_family_feedback_log1p, HydraNetInference._draw_month):
        calls = _calls_in(func)
        assert {"draw_per_target", "apply_gate_to_draws"} <= calls, func.__qualname__
        assert "compose_samples" not in calls, f"{func.__qualname__} applies the gate itself"
        assert "sample" not in calls, f"{func.__qualname__} draws itself"
