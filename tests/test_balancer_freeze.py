"""Tests for the C-111 balancer-freeze flag (C-113 bisect).

Pre-analysis: reports/preanalysis_balancer_bisect.md

`freeze_multitask_balancer` (default False) gates the C-111 change in
training_engine.make(): when True, the MultiTaskLoss `log_vars` are NOT added to
the optimizer, so they stay at their zero init (equal weighting = the pre-C-111,
years-stable regime). It must:
  - default to the C-111 behavior (log_vars trainable) -> zero regression;
  - when True, exclude ONLY the balancer log_vars from the optimizer;
  - leave every other optimizer group in place (isolate C-111).
"""

import copy

import torch

from tests.conftest import config_3target
from tests.test_training_engine import TINY_CONFIG
from views_hydranet.train.training_engine import make


def _ids(params):
    return {id(p) for p in params}


def _optimizer_param_ids(optimizer):
    return {id(p) for g in optimizer.param_groups for p in g["params"]}


class TestGreenBalancerActiveByDefault:
    """C-111 behavior is the default (no regression)."""

    def test_log_vars_trainable_by_default(self):
        cfg = copy.deepcopy(TINY_CONFIG)
        cfg.pop("freeze_multitask_balancer", None)  # unset => default
        _, criterion, optimizer, _ = make(cfg, torch.device("cpu"))
        log_vars = _ids(criterion[2].parameters())
        assert log_vars, "MultiTaskLoss should expose log_var parameters"
        assert log_vars <= _optimizer_param_ids(optimizer), (
            "C-111: balancer log_vars must be in the optimizer by default"
        )

    def test_explicit_false_matches_default(self):
        cfg = copy.deepcopy(TINY_CONFIG)
        cfg["freeze_multitask_balancer"] = False
        _, criterion, optimizer, _ = make(cfg, torch.device("cpu"))
        log_vars = _ids(criterion[2].parameters())
        assert log_vars <= _optimizer_param_ids(optimizer)


class TestGreenBalancerFrozen:
    """freeze_multitask_balancer=True restores the pre-C-111 frozen balancer."""

    def test_log_vars_excluded_when_frozen(self):
        cfg = copy.deepcopy(TINY_CONFIG)
        cfg["freeze_multitask_balancer"] = True
        _, criterion, optimizer, _ = make(cfg, torch.device("cpu"))
        log_vars = _ids(criterion[2].parameters())
        assert log_vars, "MultiTaskLoss should still expose log_var parameters"
        assert log_vars.isdisjoint(_optimizer_param_ids(optimizer)), (
            "frozen balancer: log_vars must be EXCLUDED from the optimizer"
        )

    def test_freeze_removes_exactly_the_balancer_group(self):
        # Freezing must remove ONLY the balancer's param group — every other group
        # (the model weights) stays intact.
        cfg_active = config_3target()
        cfg_active["freeze_multitask_balancer"] = False
        cfg_frozen = config_3target()
        cfg_frozen["freeze_multitask_balancer"] = True
        _, _, opt_active, _ = make(cfg_active, torch.device("cpu"))
        _, _, opt_frozen, _ = make(cfg_frozen, torch.device("cpu"))
        assert len(opt_frozen.param_groups) == len(opt_active.param_groups) - 1, (
            "freezing the balancer must drop exactly one optimizer param group "
            "(the log_vars), leaving the model group untouched"
        )


class TestFrozenBalancerIsAPlainSum:
    """#752: frozen, the balancer is the joint NLL — the plain sum of the task losses.

    Frozen at ``log_vars = 0`` the old formula weighted each body loss 0.5 and each gate loss
    1.0 (the Gaussian 1/2 of Kendall et al. 2018), which no NB or zero-truncated likelihood has.
    """

    # One negative loss on purpose: a continuous NLL (the lognormal body) can be below zero.
    _LOSSES = torch.tensor([0.7, -1.3, 2.9, 0.11, 0.23, 0.37])

    def test_the_frozen_total_is_the_sum_of_the_losses(self):
        cfg = config_3target()
        cfg["freeze_multitask_balancer"] = True
        _, criterion, _, _ = make(cfg, torch.device("cpu"))
        balancer = criterion[2]
        assert torch.equal(balancer.terms(self._LOSSES), self._LOSSES)
        assert balancer(self._LOSSES).item() == self._LOSSES.sum().item()

    def test_every_task_loss_gets_gradient_one(self):
        # The total must stay in the graph: d(total)/d(loss_i) = 1 for every task.
        cfg = config_3target()
        cfg["freeze_multitask_balancer"] = True
        _, criterion, _, _ = make(cfg, torch.device("cpu"))
        losses = self._LOSSES.clone().requires_grad_(True)
        criterion[2](losses).backward()
        assert torch.equal(losses.grad, torch.ones_like(losses))

    def test_the_frozen_log_vars_take_no_gradient(self):
        cfg = config_3target()
        cfg["freeze_multitask_balancer"] = True
        _, criterion, _, _ = make(cfg, torch.device("cpu"))
        assert not any(p.requires_grad for p in criterion[2].parameters())

    def test_the_active_balancer_is_unchanged(self):
        # Pinned from the formula as it stood before #752: coeff = 1/((r+1)·exp(lv)) + log(std).
        cfg = config_3target()
        cfg["freeze_multitask_balancer"] = False
        _, criterion, _, _ = make(cfg, torch.device("cpu"))
        balancer = criterion[2]
        with torch.no_grad():
            balancer.log_vars.copy_(torch.tensor([0.1, -0.2, 0.3, 0.0, 0.5, -0.4]))
        # Stated, not read back from the balancer, so a wrong mask in choose_loss is caught.
        assert torch.equal(balancer.is_regression, torch.tensor([1.0, 1, 1, 0, 0, 0]))
        r = torch.tensor([1.0, 1, 1, 0, 0, 0])
        std = torch.exp(balancer.log_vars) ** 0.5
        expected = self._LOSSES / ((r + 1) * std**2 + 1e-8) + torch.log(std + 1e-8)
        torch.testing.assert_close(balancer.terms(self._LOSSES), expected)

    def test_the_frozen_balancer_still_refuses_a_wrong_task_count(self):
        # Frozen must not skip the task-count check: five losses for six tasks is a wiring fault.
        import pytest

        cfg = config_3target()
        cfg["freeze_multitask_balancer"] = True
        _, criterion, _, _ = make(cfg, torch.device("cpu"))
        with pytest.raises(ValueError, match="task count mismatch"):
            criterion[2](self._LOSSES[:5])
