"""Known answers for the identities of GATE_AS_P.md that the simulation rests on."""

import numpy as np
import pytest
import torch
from gate_shape_simulation import log_likelihood, softplus, x_of_gate, x_of_mean
from scipy import stats

T = lambda *a: torch.tensor(a, dtype=torch.float64)  # noqa: E731


def mean_of(z, r):
    return r * torch.expm1(x_of_gate(z, r))


@pytest.mark.parametrize(
    ("g", "r", "mean"), [(0.9, 0.5, 49.5), (0.99, 0.5, 4999.5), (0.5, 0.5, 1.5)]
)
def test_the_mean_for_a_chance_of_deaths_and_a_shape(g, r, mean):
    z = T(np.log(g / (1 - g)))
    assert float(mean_of(z, T(r))) == pytest.approx(mean, rel=1e-9)


def test_the_likelihood_is_the_negative_binomial_with_that_chance_of_none():
    z, r, y = T(-3.0, 0.5, 4.0), T(0.4, 2.0, 0.7), T(0.0, 3.0, 250.0)
    x = x_of_gate(z, r)
    want = stats.nbinom.logpmf(y.numpy(), r.numpy(), np.exp(-x.numpy()))
    assert log_likelihood(x, r, y).numpy() == pytest.approx(want, rel=1e-9)
    none = log_likelihood(x, r, torch.zeros(3, dtype=torch.float64))
    assert none.numpy() == pytest.approx(np.log(1 - torch.sigmoid(z).numpy()), rel=1e-9)


def test_the_mean_and_shape_form_gives_the_same_likelihood():
    mean, r, y = T(0.02, 7.0, 900.0), T(0.4, 2.0, 0.7), T(0.0, 3.0, 250.0)
    want = stats.nbinom.logpmf(y.numpy(), r.numpy(), (r / (r + mean)).numpy())
    assert log_likelihood(x_of_mean(mean, r), r, y).numpy() == pytest.approx(want, rel=1e-9)


def test_shape_one_is_the_exponential_mean_and_a_very_large_shape_is_today_s_softplus_mean():
    z = T(-4.0, 0.0, 3.0, 8.0)
    assert mean_of(z, T(1.0)).numpy() == pytest.approx(np.exp(z.numpy()), rel=1e-9)
    assert mean_of(z, T(1e9)).numpy() == pytest.approx(softplus(z).numpy(), rel=1e-6)


def test_the_gradient_in_the_gate_s_logit_is_g_times_the_relative_error():
    z = torch.tensor([-2.0, 1.0, 5.0], dtype=torch.float64, requires_grad=True)
    r, y = T(0.5, 2.0, 0.5), T(0.0, 7.0, 300.0)
    log_likelihood(x_of_gate(z, r), r, y).sum().backward()
    g, mean = torch.sigmoid(z.detach()), mean_of(z.detach(), r)
    assert z.grad.numpy() == pytest.approx((g * (y - mean) / mean).numpy(), rel=1e-9)
