"""Known-answer tests for the scaling."""

import numpy as np
import pytest
import scaling as sc
from scipy.stats import nbinom

ORIGINS = np.repeat(np.arange(13), 6000)


def _gate(a, b, seed=0, centre=-2.0):
    rng = np.random.default_rng(seed)
    z = rng.normal(-4, 1.8, len(ORIGINS))
    return z, rng.random(len(z)) < sc.scaled_gate(z, np.array([a, b]), centre)


def _body(coef, seed=0, centre=1.0, n=9000):
    rng = np.random.default_rng(seed)
    log_mu = rng.normal(1.0, 1.2, n) + rng.normal(0, 0.3, (16, n))
    log_theta = rng.normal(-2.0, 0.7, n) + rng.normal(0, 0.3, (16, n))
    k = rng.integers(16, size=n)
    mu, theta = sc.scaled_body(log_mu, log_theta, np.array(coef), centre)
    y = sc.sizes_at(rng.random(n), mu[k, np.arange(n)], theta[k, np.arange(n)])
    return y, log_mu, log_theta, np.arange(n) % 13


@pytest.mark.parametrize("true", [(0, 0), (-1.2, 0.4), (0.5, -0.3)])
def test_the_gate_fit_finds_a_known_shift_and_stretch(true):
    z, event = _gate(*true)
    coef, cov = sc.fit_gate(z, event, ORIGINS, -2.0)
    np.testing.assert_allclose(coef, true, atol=0.12)
    assert (np.abs(coef - true) < 4 * np.sqrt(np.diag(cov))).all()
    assert sc.scaled_gate(z, coef, -2.0).sum() == pytest.approx(event.sum(), rel=1e-6)


@pytest.mark.parametrize("true", [(0, 0, 0), (0.8, 0.3, 0.5), (-0.5, -0.4, 1.0)])
def test_the_body_fit_finds_a_known_shift_stretch_and_spread(true):
    coef, cov = sc.fit_body(*_body(true), 1.0)
    np.testing.assert_allclose(coef, true, atol=0.15)
    assert (np.abs(coef - true) < 4 * np.sqrt(np.diag(cov))).all()


def test_very_uneven_sizes_do_not_send_the_body_to_infinity():
    # logarithmic sizes: the limit of the family when mu and theta go to 0 together
    _, m, t, o = _body((0, 0, 0), n=1500)
    rng = np.random.default_rng(5)
    y = rng.logseries(0.97, 1500).astype(float)
    coef, _ = sc.fit_body(y, m, t, o, 1.0)
    assert np.abs(coef).max() < 5
    x = sc.sizes_at(rng.random(m.shape), *sc.scaled_body(m, t, coef, 1.0))
    for q in (1, 2, 5, 20):
        assert (x <= q).mean() == pytest.approx((y <= q).mean(), abs=0.04)


def test_no_change_is_no_change():
    z = np.linspace(-12, 5, 50)
    np.testing.assert_allclose(sc.scaled_gate(z, np.zeros(2), -2.0), 1 / (1 + np.exp(-z)))
    mu, theta = sc.scaled_body(z, z, np.zeros(3), 1.0)
    np.testing.assert_allclose(mu, np.exp(z)), np.testing.assert_allclose(theta, np.exp(z))


def test_a_scaling_keeps_the_order_of_cells():
    z = np.sort(np.random.default_rng(0).normal(-4, 2, 500))
    assert (np.diff(sc.scaled_gate(z, np.array([1.0, -0.6]), -2.0)) > 0).all()
    assert (np.diff(sc.scaled_body(z, z, np.array([1.0, -0.6, 0.4]), 1.0)[0]) > 0).all()


@pytest.mark.parametrize(("mu", "theta"), [(3.0, 0.15), (0.02, 0.001), (50.0, 5.0), (1e-3, 2.0)])
def test_sizes_follow_the_truncated_distribution(mu, theta):
    k = np.arange(1, 4000)
    p = np.exp(sc.log_size(k, mu, theta))
    exact = nbinom.pmf(k, theta, theta / (theta + mu)) / nbinom.sf(0, theta, theta / (theta + mu))
    np.testing.assert_allclose(p, exact, rtol=1e-6, atol=1e-12)
    x = sc.sizes_at(np.random.default_rng(1).random(200_000), mu, theta)
    assert x.min() == 1 and (x == np.round(x)).all()
    for q in (1, 2, 5, 20):
        assert (x <= q).mean() == pytest.approx(p[:q].sum(), abs=0.005)


def test_noise_counts_origins_and_not_cells():
    z, _ = _gate(0, 0)
    rng = np.random.default_rng(2)
    found, claimed = [], []
    for _ in range(60):
        shock = rng.normal(0, 0.4, 13)[ORIGINS]
        event = rng.random(len(z)) < 1 / (1 + np.exp(-(z + shock)))
        coef, cov = sc.fit_gate(z, event, ORIGINS, -2.0)
        found.append(coef[0]), claimed.append(np.sqrt(cov[0, 0]))
    assert np.mean(claimed) == pytest.approx(np.std(found), rel=0.35)


def test_too_little_data_gives_no_fit():
    z, event = _gate(0, 0)
    assert sc.fit_gate(z, event & (ORIGINS < 2), ORIGINS, -2.0) is None
    few = np.zeros(len(z), bool)
    few[np.flatnonzero(event)[:49]] = True
    assert sc.fit_gate(z, few, ORIGINS, -2.0) is None
    y, m, t, o = _body((0, 0, 0), n=49)
    assert sc.fit_body(y, m, t, o, 1.0) is None


def _fits(values, sd):
    return [(np.array([v]), np.array([[sd**2]])) for v in values]


def test_pooling_by_hand():
    # noise far above the spread between months: everyone gets the average
    out = sc.pool(_fits([0.9, 1.1, 1.0, 1.0], 0.5))
    np.testing.assert_allclose(out[:, 0], 1.0 * 16 / 17)  # precision 4 / 0.25 against prior 1
    # no noise: every month keeps its own
    np.testing.assert_allclose(sc.pool(_fits([0.0, 1.0, 5.0], 1e-6))[:, 0], [0, 1, 5], atol=1e-4)
    # a month without a fit takes the average, a part without any is not changed
    out = sc.pool([*_fits([2.0, 2.0], 0.1), None])
    assert out[2, 0] == out[0, 0] == pytest.approx(2 * 200 / 201)
    assert sc.pool([None, None]).shape == (2, 0)


def test_a_single_noisy_month_is_pulled_towards_no_change():
    assert sc.pool(_fits([3.0], 1.0))[0, 0] == pytest.approx(1.5)


def test_a_missing_body_value_is_refused_not_returned_as_no_change():
    # found by an independent review, 2026-12-26: with one NaN the fit returned (0, 0, 0)
    y, log_mu, log_theta, origin = _body((0.8, 0.3, 0.5), n=400)
    log_mu[3, 7] = np.nan
    with pytest.raises(ValueError, match="missing"):
        sc.fit_body(y, log_mu, log_theta, origin, 1.0)


def test_a_missing_gate_value_is_refused():
    z, event = _gate(0, 0)
    z[5] = np.nan
    with pytest.raises(ValueError, match="missing"):
        sc.fit_gate(z, event, ORIGINS, -2.0)
