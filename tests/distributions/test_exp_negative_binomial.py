"""ExpNegativeBinomialFamily (#860): the negative binomial body with mean = exp(raw).

It differs from NegativeBinomialFamily in the activation of the mean and in the starting bias,
and in nothing else. Every expected value below is written out or computed without the family.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")


def _family():
    from views_hydranet.distributions.exp_negative_binomial import ExpNegativeBinomialFamily

    return ExpNegativeBinomialFamily()


def _nb():
    from views_hydranet.distributions.negative_binomial import NegativeBinomialFamily

    return NegativeBinomialFamily()


def test_registered_under_exp_nb_with_two_parameters():
    from views_hydranet.distributions import family_names, resolve_family
    from views_hydranet.distributions.exp_negative_binomial import ExpNegativeBinomialFamily
    from views_hydranet.distributions.registry import family_n_params

    assert "exp_nb" in family_names()
    assert isinstance(resolve_family("exp_nb"), ExpNegativeBinomialFamily)
    assert family_n_params("exp_nb") == 2 == _family().n_params


def test_the_mean_is_exp_of_the_raw_value_and_the_shape_is_softplus():
    raw = torch.tensor([[-3.0, 0.0], [0.0, -2.0], [2.0, 5.0], [math.log(2000.0), 1.0]])
    params = _family().activate(raw)
    assert params.shape == raw.shape
    expected_mean = torch.tensor([math.exp(-3.0), 1.0, math.exp(2.0), 2000.0])
    expected_shape = torch.tensor(
        [math.log(2.0), math.log1p(math.exp(-2.0)), math.log1p(math.exp(5.0)), math.log1p(math.e)]
    )
    assert torch.allclose(params[:, 0], expected_mean, rtol=1e-5)
    assert torch.allclose(params[:, 1], expected_shape, rtol=1e-5)


def test_a_raw_value_of_log_2000_gives_2000_where_softplus_gives_under_8():
    raw = torch.tensor([[math.log(2000.0), 0.0]])
    assert _family().activate(raw)[0, 0].item() == pytest.approx(2000.0, rel=1e-5)
    assert _nb().activate(raw)[0, 0].item() < 8.0


def test_activate_keeps_the_shape_and_refuses_a_wrong_channel_count():
    fam = _family()
    raw = torch.randn(2, 3, 4, 2)
    params = fam.activate(raw)
    assert params.shape == raw.shape and (params > 0).all()
    with pytest.raises(ValueError, match="channels in the last dim"):
        fam.activate(torch.randn(2, 3))


def test_the_starting_mean_is_a_half_and_the_starting_shape_is_one_as_for_the_softplus_body():
    fam = _family()
    start = fam.activate(fam.initial_raw_bias()[None, :])[0]
    assert start[0].item() == pytest.approx(0.5, rel=1e-6)
    assert start[1].item() == pytest.approx(1.0, rel=1e-6)
    nb_start = _nb().activate(_nb().initial_raw_bias()[None, :])[0]
    assert torch.allclose(start, nb_start, rtol=1e-6)


@pytest.mark.parametrize(
    "count,mean,shape",
    [(0.0, 0.3, 0.7), (5.0, 0.3, 0.7), (2000.0, 40.0, 0.05), (10.0, 900.0, 2.0)],
)
def test_the_derivative_of_the_loss_in_the_raw_mean_is_minus_theta_y_minus_mu_over_theta_plus_mu(
    count, mean, shape
):
    """LOG_LINK.md, Proposition 3: d(-loglik)/d(raw) = -theta (y - mu) / (theta + mu)."""
    fam = _family()
    raw_shape = math.log(math.expm1(shape))  # softplus(raw_shape) = shape
    raw = torch.tensor([[math.log(mean), raw_shape]], dtype=torch.float64, requires_grad=True)
    target = torch.log1p(torch.tensor([count], dtype=torch.float64))
    fam.nll(fam.activate(raw), target).backward()
    expected = -shape * (count - mean) / (shape + mean)
    assert raw.grad[0, 0].item() == pytest.approx(expected, rel=1e-6, abs=1e-9)


def test_loss_mean_and_chance_of_any_deaths_equal_the_negative_binomials_for_the_same_parameters():
    fam, nb = _family(), _nb()
    params = torch.tensor([[0.02, 0.3], [3.0, 0.8], [750.0, 0.1]], dtype=torch.float64)
    target = torch.log1p(torch.tensor([0.0, 4.0, 2000.0], dtype=torch.float64))
    assert fam.nll(params, target).item() == nb.nll(params, target).item()
    assert torch.equal(fam.mean(params), nb.mean(params))
    assert torch.equal(fam.prob_positive(params), nb.prob_positive(params))
    weight = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)
    assert (
        fam.nll(params, target, weight=weight).item()
        == nb.nll(params, target, weight=weight).item()
    )


def test_draws_equal_the_negative_binomials_for_the_same_parameters_and_generator():
    fam, nb = _family(), _nb()
    params = torch.tensor([[0.5, 1.0], [40.0, 0.3], [900.0, 2.0]])
    a = fam.sample(params, 64, torch.Generator().manual_seed(3))
    b = nb.sample(params, 64, torch.Generator().manual_seed(3))
    assert torch.equal(a, b)
    assert a[2].float().mean().item() > 100  # the large mean is drawn as large


def test_a_mean_that_is_not_finite_gives_a_loss_that_is_not_finite_and_stops_the_sampler():
    """No clamp: exp(100) is inf in float32. Training stops on a loss that is not finite, and the
    sampler refuses a rate that is not finite (ADR-082)."""
    fam = _family()
    params = fam.activate(torch.tensor([[100.0, 0.0]], dtype=torch.float32))
    assert torch.isinf(params[0, 0])
    loss = fam.nll(params, torch.log1p(torch.tensor([3.0])))
    assert not torch.isfinite(loss)
    with pytest.raises(RuntimeError, match="A count draw is broken"):
        fam.sample(params, 4, torch.Generator().manual_seed(0))


# ── added after the independent audit of 2026-12-25: each was a change to the code that no test saw ──


def test_a_very_small_raw_value_is_not_raised_to_a_lower_limit():
    raw = torch.tensor([[-30.0, 0.0]], dtype=torch.float64)
    assert _family().activate(raw)[0, 0].item() == pytest.approx(math.exp(-30.0), rel=1e-9)


def test_a_float64_raw_value_keeps_float64_precision():
    raw = torch.tensor([[1.2345678901234, 0.0]], dtype=torch.float64)
    params = _family().activate(raw)
    assert params.dtype == torch.float64
    assert params[0, 0].item() == pytest.approx(math.exp(1.2345678901234), rel=1e-12)


def test_the_derivative_in_the_raw_shape_equals_the_negative_binomials_and_is_not_zero():
    from views_hydranet.distributions.nb_core import inverse_softplus

    fam, nb = _family(), _nb()
    target = torch.log1p(torch.tensor([7.0], dtype=torch.float64))
    raw = torch.tensor([[math.log(3.0), 0.4]], dtype=torch.float64, requires_grad=True)
    fam.nll(fam.activate(raw), target).backward()
    ref = torch.tensor([[inverse_softplus(3.0), 0.4]], dtype=torch.float64, requires_grad=True)
    nb.nll(nb.activate(ref), target).backward()
    assert ref.grad[0, 1].item() != 0.0
    assert raw.grad[0, 1].item() == pytest.approx(ref.grad[0, 1].item(), rel=1e-9)


def test_too_few_channels_are_refused_with_the_same_error_and_the_refusal_is_logged(caplog):
    with caplog.at_level("ERROR"), pytest.raises(ValueError, match="channels in the last dim"):
        _family().activate(torch.randn(2, 1))
    assert "channels in the last dim" in caplog.text


def test_the_starting_shape_follows_the_prior_handed_in():
    fam = _family()
    start = fam.activate(fam.initial_raw_bias(priors={"theta": 0.25})[None, :])[0]
    assert start[0].item() == pytest.approx(0.5, rel=1e-6)
    assert start[1].item() == pytest.approx(0.25, rel=1e-5)


def test_the_vocabulary_row_states_both_flags():
    from views_hydranet.body.vocabulary import BODY_NAMES

    row = BODY_NAMES["nll_exp_nb"]
    assert row.output_estimates_target is True
    assert row.forecast_in_target_units is True


def test_a_raw_value_that_is_not_a_number_stays_not_a_number():
    assert torch.isnan(_family().activate(torch.tensor([[float("nan"), 0.0]]))[0, 0])
