"""Known answers for bodies.py: exact sums of the probability function, and simulation."""

import numpy as np
import pytest
from bodies import NB, Anchored, Mixture, anchor
from scipy.special import logit
from scipy.stats import nbinom

K = np.arange(0, 200_000)
CASES = [(0.03, 0.002), (2.5, 0.05), (14.88, 1.47e-3), (40.0, 3.0), (0.4, 50.0)]


def pmf(mu, theta):
    return nbinom.pmf(K, theta, theta / (theta + mu))


def make(mu, theta):
    return NB(np.log([mu]), np.log([theta]))


def mixture(w=0.9, a=(0.2, 0.01), b=(30.0, 0.4)):
    return Mixture(logit(np.array([w])), make(*a), make(*b)), w * pmf(*a) + (1 - w) * pmf(*b)


@pytest.mark.parametrize("mu,theta", CASES)
@pytest.mark.parametrize("level", [1, 2, 4, 19, 92])
def test_nb_reach_is_the_sum_of_the_probabilities_from_the_level(mu, theta, level):
    assert make(mu, theta).reach(level)[0] == pytest.approx(pmf(mu, theta)[level:].sum(), rel=1e-6)


@pytest.mark.parametrize("mu,theta", CASES)
def test_nb_mean_given_deaths(mu, theta):
    p = pmf(mu, theta)
    assert make(mu, theta).cond_mean()[0] == pytest.approx((K * p).sum() / p[1:].sum(), rel=1e-4)


def test_given_starts_at_one_and_is_a_share_of_the_cells_with_deaths():
    body, p = mixture()
    assert body.given(1)[0] == 1
    assert body.given(5)[0] == pytest.approx(p[5:].sum() / p[1:].sum(), rel=1e-6)
    assert body.mean()[0] == pytest.approx((K * p).sum(), rel=1e-4)
    assert body.cond_mean()[0] == pytest.approx((K * p).sum() / p[1:].sum(), rel=1e-4)


def test_a_mixture_with_all_weight_on_one_component_is_that_component():
    body, _ = mixture(w=1 - 1e-12)
    assert body.reach(3)[0] == pytest.approx(make(0.2, 0.01).reach(3)[0], rel=1e-6)


@pytest.mark.parametrize("wanted", [1.0001, 1.5, 7.0, 300.0])
def test_anchor_gives_the_wanted_mean_given_deaths(wanted):
    for body in (make(2.5, 0.05), make(0.03, 1e-6), mixture()[0]):
        c = anchor(body, np.array([wanted]))
        assert body.scaled(c).cond_mean()[0] == pytest.approx(wanted, rel=1e-8)


def test_the_mean_given_deaths_rises_with_the_scale():
    """anchor() searches by halving, which is only right if this holds."""
    rng = np.random.default_rng(0)
    n = 400
    bodies = [
        NB(rng.normal(0, 3, n), rng.normal(-3, 3, n)),
        Mixture(
            rng.normal(0, 3, n),
            NB(rng.normal(-1, 3, n), rng.normal(-3, 3, n)),
            NB(rng.normal(2, 3, n), rng.normal(-3, 3, n)),
        ),
    ]
    for body in bodies:
        means = np.stack([body.scaled(c).cond_mean() for c in np.linspace(-30, 12, 85)])
        assert (np.diff(means, axis=0) >= -1e-9 * means[:-1]).all()
        assert (means >= 1 - 1e-12).all()


def test_sizes_follow_the_distribution_given_deaths():
    rng = np.random.default_rng(1)
    n = 400_000
    for body, p in ((make(2.5, 0.05), pmf(2.5, 0.05)), mixture()):
        big = (
            type(body)(
                *(
                    np.repeat(v, n)
                    for v in ([body.log_mu, body.log_theta] if isinstance(body, NB) else [])
                )
            )
            if isinstance(body, NB)
            else Mixture(
                np.repeat(body.logit_w, n),
                NB(np.repeat(body.first.log_mu, n), np.repeat(body.first.log_theta, n)),
                NB(np.repeat(body.second.log_mu, n), np.repeat(body.second.log_theta, n)),
            )
        )
        x = big.sizes(rng.random(n), rng.random(n))
        assert x.min() >= 1
        for level in (2, 5, 20, 100):
            want = p[level:].sum() / p[1:].sum()
            assert (x >= level).mean() == pytest.approx(
                want, abs=4 * np.sqrt(want * (1 - want) / n) + 1e-9
            )


def test_anchored_keeps_the_law_of_total_expectation():
    """chance * mean size given deaths = the body's own mean, wherever that mean is at least the chance."""
    body, chance = make(0.8, 0.01), np.array([0.2])
    a = Anchored(body, body.mean() / chance)
    assert chance * a.cond_mean() == pytest.approx(0.8, rel=1e-8)
    assert a.given(1)[0] == 1 and 0 < a.given(10)[0] < 1


def test_anchored_is_size_one_where_the_body_expects_less_than_the_chance():
    body = make(0.05, 0.01)
    a = Anchored(body, body.mean() / np.array([0.2]))
    assert a.cond_mean()[0] == 1 and a.given(1)[0] == 1 and a.given(2)[0] == 0
    assert a.sizes(np.array([0.3]), np.array([0.3]))[0] == 1


def test_anchor_refuses_a_mean_size_of_one_or_less():
    with pytest.raises(ValueError):
        anchor(make(1.0, 1.0), np.array([1.0]))


def test_reach_takes_one_level_per_cell():
    body = NB(np.log([2.5, 2.5, 2.5]), np.log([0.05, 0.05, 0.05]))
    p = pmf(2.5, 0.05)
    assert body.reach(np.array([1, 4, 30])) == pytest.approx(
        [p[1:].sum(), p[4:].sum(), p[30:].sum()], rel=1e-6
    )
    assert body.given(np.array([1, 4, 30])) == pytest.approx(
        [1, p[4:].sum() / p[1:].sum(), p[30:].sum() / p[1:].sum()], rel=1e-6
    )


def test_slope_is_the_change_of_the_chance_of_deaths_with_the_scale():
    for body in (make(2.5, 0.05), make(0.03, 1e-6), make(40.0, 3.0), mixture()[0]):
        h = 1e-5
        want = (body.scaled(h).reach(1) - body.scaled(-h).reach(1)) / (2 * h)
        assert body.slope() == pytest.approx(want, rel=1e-5)


def test_anchor_holds_over_many_random_bodies():
    rng = np.random.default_rng(5)
    n = 3000
    for body in (
        NB(rng.normal(0, 3, n), rng.normal(-4, 4, n)),
        Mixture(
            rng.normal(0, 3, n),
            NB(rng.normal(-1, 3, n), rng.normal(-4, 4, n)),
            NB(rng.normal(2, 3, n), rng.normal(-4, 4, n)),
        ),
    ):
        wanted = 1 + np.exp(rng.normal(0, 3, n))
        got = body.scaled(anchor(body, wanted)).cond_mean()
        assert got == pytest.approx(wanted, rel=1e-6)


def test_as_drawn_floors_mean_and_shape_like_the_package():
    """views_hydranet draws mu = 10, theta = 1e-8 as theta = 1e-6: P(X > 0) is then 1.6e-5, not 2.1e-7."""
    body = NB.as_drawn(np.log([10.0, 1e-9]), np.log([1e-8, 0.5]))
    assert body.reach(1)[0] == pytest.approx(1 - (1e-6 / (1e-6 + 10)) ** 1e-6, rel=1e-9)
    assert body.mean()[1] == pytest.approx(1e-6)
    assert make(10.0, 1e-8).reach(1)[0] == pytest.approx(
        2.07e-7, rel=1e-2
    )  # unfloored, for contrast


def test_levels_between_whole_numbers_count_from_the_next_whole_number():
    body, p = make(2.5, 0.05), pmf(2.5, 0.05)
    assert body.reach(2.5)[0] == pytest.approx(p[3:].sum(), rel=1e-6)
    assert body.given(8.4)[0] == pytest.approx(p[9:].sum() / p[1:].sum(), rel=1e-6)
    assert body.given(2)[0] == pytest.approx(p[2:].sum() / p[1:].sum(), rel=1e-6)


def test_a_level_below_one_is_refused():
    with pytest.raises(ValueError):
        make(2.5, 1.0).reach(0)


def test_take_picks_the_same_cells_of_every_part():
    rng = np.random.default_rng(2)
    nb = NB(rng.normal(0, 2, (4, 6)), rng.normal(-3, 2, (4, 6)))
    mix = Mixture(
        rng.normal(0, 2, (4, 6)),
        NB(rng.normal(-1, 2, (4, 6)), rng.normal(-3, 2, (4, 6))),
        NB(rng.normal(2, 2, (4, 6)), rng.normal(-3, 2, (4, 6))),
    )
    where = (2, np.array([0, 3, 5]))
    for body in (nb, mix):
        for level in (1, 3, 40):
            assert body.take(where).reach(level) == pytest.approx(
                body.reach(level)[where], rel=1e-12
            )
        assert body.take(where).mean() == pytest.approx(body.mean()[where], rel=1e-12)


def test_a_size_is_never_zero_even_at_the_very_end_of_the_uniform():
    assert make(2.5, 0.05).sizes(np.array([1 - 2**-53]))[0] == 1


def test_anchor_refuses_if_any_cell_wants_a_mean_of_one_or_less():
    body = NB(np.log([1.0, 1.0]), np.log([1.0, 1.0]))
    with pytest.raises(ValueError):
        anchor(body, np.array([1.0, 2.0]))


def test_anchored_with_a_wanted_mean_of_exactly_one_is_size_one():
    a = Anchored(make(0.2, 0.01), np.array([1.0]))
    assert a.cond_mean()[0] == 1 and a.given(2)[0] == 0
