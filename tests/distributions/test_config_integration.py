"""A-S5 (#172): config boundary for the distribution families (ADR-067).

Validates that HydraNetConfig accepts the family bodies (`body`, ADR-081 since #633), the new
`n_head_samples` (K) field + its cross-field rule, the C-197 family/legacy disjointness guard,
and that `config_initializer` stays torch-free (CRP).
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from pydantic import ValidationError

from views_hydranet.utils.config_initializer import (
    LEGACY_OUTPUT_DISTRIBUTIONS,
    HydraNetConfig,
)


def _cfg(valid_config_dict, **overrides):
    cfg = dict(valid_config_dict)
    cfg.update(overrides)
    return cfg


# ── output_distribution: families accepted, legacy preserved, unknown rejected ──


@pytest.mark.parametrize("fam", ["nb", "truncated_nb", "mixture_nb"])
def test_family_output_distributions_accepted(valid_config_dict, fam):
    # ADR-069/#183: every family must declare a gate composition (none is self-zeroed).
    comp = "soft_gate"
    cfg = _cfg(valid_config_dict, body=f"nll_softplus_{fam}", forecast_composition=comp)
    assert HydraNetConfig(**cfg).body_distribution == fam


def test_the_point_body_is_still_accepted(valid_config_dict):
    cfg = _cfg(valid_config_dict, body="mse_softplus_point")
    assert HydraNetConfig(**cfg).body_distribution == "standard"


def test_an_unknown_body_is_rejected_with_every_declared_value(valid_config_dict):
    cfg = _cfg(valid_config_dict, body="nll_softplus_not_a_family")
    with pytest.raises(ValidationError, match="is not a declared body") as excinfo:
        HydraNetConfig(**cfg)
    msg = str(excinfo.value)
    assert "'nll_softplus_nb'" in msg and "'nll_softplus_mixture_nb'" in msg


def test_legacy_config_constructs_unchanged_with_default_k(valid_config_dict):
    """AC #3 (byte-identical): a point-body config with no K validates unchanged; n_head_samples
    defaults to 1 without disturbing any existing field."""
    without = {k: v for k, v in valid_config_dict.items() if k != "n_head_samples"}
    cfg = HydraNetConfig(**without)
    assert cfg.body_distribution == "standard"
    assert cfg.n_head_samples == 1  # a point body has one trajectory per pass
    assert cfg.body == valid_config_dict["body"]  # unrelated fields untouched
    assert cfg.n_posterior_samples == valid_config_dict["n_posterior_samples"]


def test_default_legacy_head_with_k_gt_1_raises(valid_config_dict):
    """K>1 must raise on the fixture's point body."""
    cfg = _cfg(valid_config_dict, n_head_samples=3)  # the fixture's body is a point body
    with pytest.raises(ValidationError, match="n_head_samples"):
        HydraNetConfig(**cfg)


# ── n_head_samples (K) field + cross-field rule ──


def test_n_head_samples_defaults_to_one_for_a_point_body_only(valid_config_dict):
    without = {k: v for k, v in valid_config_dict.items() if k != "n_head_samples"}
    assert HydraNetConfig(**without).n_head_samples == 1


@pytest.mark.parametrize(
    "body", ["nll_softplus_nb", "nll_softplus_truncated_nb", "nll_softplus_mixture_nb"]
)
def test_a_distribution_body_must_state_n_head_samples(valid_config_dict, body):
    """Story #787: the number of trajectories of a forecast is n_posterior_samples x
    n_head_samples, and for a distribution body neither is assumed (views-hydranet#748)."""
    without = {k: v for k, v in valid_config_dict.items() if k != "n_head_samples"}
    family = dict(without, body=body, forecast_composition="soft_gate")
    with pytest.raises(ValidationError, match=r"must state\s+n_head_samples"):
        HydraNetConfig(**family)
    for k in (1, 4, 16):
        assert HydraNetConfig(**dict(family, n_head_samples=k)).n_head_samples == k


def test_a_torch_seed_that_cannot_name_a_stream_is_refused(valid_config_dict):
    """Every random stream of a forecast is named by the seed, a whole number from 0."""
    for unusable in (-1, 2**64):
        with pytest.raises(ValidationError, match="torch_seed"):
            HydraNetConfig(**dict(valid_config_dict, torch_seed=unusable))
    assert HydraNetConfig(**dict(valid_config_dict, torch_seed=2**64 - 1)).torch_seed == 2**64 - 1
    assert HydraNetConfig(**dict(valid_config_dict, torch_seed=0)).torch_seed == 0


@pytest.mark.parametrize("bad_k", [0, -1])
def test_n_head_samples_below_one_rejected(valid_config_dict, bad_k):
    cfg = _cfg(valid_config_dict, n_head_samples=bad_k)
    with pytest.raises(ValidationError):
        HydraNetConfig(**cfg)


def test_k_gt_1_on_a_point_body_raises(valid_config_dict):
    cfg = _cfg(valid_config_dict, body="mse_softplus_point", n_head_samples=3)
    with pytest.raises(ValidationError, match="n_head_samples"):
        HydraNetConfig(**cfg)


@pytest.mark.parametrize("fam", ["nb", "mixture_nb"])
def test_k_gt_1_on_family_accepted(valid_config_dict, fam):
    comp = "soft_gate"  # ADR-069/#183: a family must declare a gate
    cfg = _cfg(
        valid_config_dict, body=f"nll_softplus_{fam}", n_head_samples=3, forecast_composition=comp
    )
    assert HydraNetConfig(**cfg).n_head_samples == 3


def test_family_k1_is_unaffected_by_the_cross_field_rule(valid_config_dict):
    # K=1 on a family (or a legacy head) never trips the K>1 rule
    cfg = _cfg(
        valid_config_dict,
        body="nll_softplus_nb",
        n_head_samples=1,
        forecast_composition="soft_gate",
    )  # ADR-069/#183: nb must declare a gate
    assert HydraNetConfig(**cfg).n_head_samples == 1


# ── C-197: family names must be disjoint from legacy output_distribution values ──


def test_family_names_are_disjoint_from_legacy():
    from views_hydranet.distributions import family_names

    assert family_names().isdisjoint(LEGACY_OUTPUT_DISTRIBUTIONS)


def test_registry_name_colliding_with_legacy_fails_config_load(valid_config_dict, monkeypatch):
    """C-197: if a registered family name equals a legacy value, config load must fail loud."""
    from views_hydranet.distributions import registry

    monkeypatch.setitem(registry.DISTRIBUTION_REGISTRY, "standard", lambda: None)  # collision
    with pytest.raises(ValidationError, match="collides|disjoint|C-197"):
        HydraNetConfig(**valid_config_dict)


# ── CRP: config stays torch-free even though it now reads family_names() ──


def test_importing_config_initializer_does_not_import_torch():
    code = (
        "import sys; import views_hydranet.utils.config_initializer; "
        "assert 'torch' not in sys.modules, "
        "sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.'))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, (
        f"config_initializer import pulled torch:\n{result.stdout}\n{result.stderr}"
    )
