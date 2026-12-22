"""The zero-truncated NB body is the size half of a hurdle; its loss has the hurdle's denominator.

The joint hurdle likelihood (Mullahy 1986) is a sum of log Bernoulli terms over every cell plus a
sum of zero-truncated log-likelihood terms over the cells with deaths. Divided by the number of
cells N, the size term is ``sum over y>0 / N``: the zero cells add nothing to the numerator but
count in the denominator, exactly as they count in the gate's mean.

Until #755 the default divided by each window's own number of cells with deaths instead. That
count is random, often 0 or 1, so the gradient was biased and noisy, and it made the size term
35x the gate term (`reports/2026-10-15_loss_balance_prereg.md`). The setting that chose between
the two, `body_nll_denominator`, is removed; a config that still names it is refused.
"""

import pytest
import torch

from views_hydranet.distributions.truncated_negative_binomial import TruncatedNBFamily

# one positive cell, plus a growing pad of zero cells
_P = torch.tensor([[2.0, 1.5], [9.0, 9.0], [0.3, 4.0], [7.0, 1.0], [1.0, 1.0]])
_Y = torch.log1p(torch.tensor([5.0, 0.0, 0.0, 0.0, 0.0]))


def _per_cell_positive_nll():
    """The truncated NLL of the one positive cell, from the family's own unreduced loss."""
    return TruncatedNBFamily().nll(_P[:1], _Y[:1])


def test_the_loss_is_the_sum_over_positives_divided_by_all_cells():
    single = _per_cell_positive_nll()
    assert torch.allclose(TruncatedNBFamily().nll(_P, _Y), single / 5.0, atol=1e-6)


def test_zero_cells_dilute_the_loss():
    two = TruncatedNBFamily().nll(_P[:2], _Y[:2])
    five = TruncatedNBFamily().nll(_P, _Y)
    assert torch.allclose(five, two * (2.0 / 5.0), atol=1e-6)


def test_a_weight_defines_the_supervised_cells_of_the_denominator():
    # Supervise the positive cell and two zero cells: the denominator is 3, not 1 and not 5.
    w = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])
    single = _per_cell_positive_nll()
    assert torch.allclose(TruncatedNBFamily().nll(_P, _Y, weight=w), single / 3.0, atol=1e-6)


def test_no_positive_cells_is_zero_and_stays_graph_connected():
    params = torch.tensor([[2.0, 1.5], [9.0, 9.0]], requires_grad=True)
    loss = TruncatedNBFamily().nll(params, torch.log1p(torch.tensor([0.0, 0.0])))
    assert float(loss) == 0.0
    assert loss.requires_grad, "an all-zero window must stay in the graph (ADR-014)"


def test_the_family_takes_no_denominator_argument():
    with pytest.raises(TypeError):
        TruncatedNBFamily(body_nll_denominator="all_cells")


def _cfg(valid_config_dict, **over):
    from views_hydranet.utils.config_initializer import HydraNetConfig

    cfg = dict(valid_config_dict)
    cfg.update(over)
    return HydraNetConfig(**cfg)


@pytest.mark.parametrize("body", ["nll_softplus_truncated_nb", "nll_softplus_nb"])
@pytest.mark.parametrize("value", ["positives", "all_cells"])
def test_a_config_that_names_the_removed_setting_is_refused(valid_config_dict, value, body):
    # Whatever the body: with extra="allow" a key nothing reads would otherwise pass silently.
    with pytest.raises(ValueError, match="#755"):
        _cfg(
            valid_config_dict,
            body=body,
            forecast_composition="soft_gate",
            body_nll_denominator=value,
        )


def test_a_supervision_window_on_the_truncated_body_is_refused(valid_config_dict):
    # Under body_supervision='active' the weight would shrink the denominator back towards the
    # count of cells with deaths, which is the bias #755 removes.
    with pytest.raises(ValueError, match="body_supervision='active'"):
        _cfg(
            valid_config_dict,
            body="nll_softplus_truncated_nb",
            forecast_composition="soft_gate",
            body_supervision="active",
        )


def test_the_truncated_body_builds_with_all_cell_supervision(valid_config_dict):
    cfg = _cfg(
        valid_config_dict, body="nll_softplus_truncated_nb", forecast_composition="soft_gate"
    )
    assert cfg.body_supervision == "all"
