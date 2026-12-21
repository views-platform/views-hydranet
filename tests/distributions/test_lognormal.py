"""The lognormal body that is not truncated (story #802; decisions on #801).

`ln Z ~ Normal(m, s^2)`. A recorded count `y >= 1` is the interval `y - 1 < Z <= y`, so
`P(y) = Phi(u(y)) - Phi(u(y - 1))` with `u(x) = (ln x - m) / s` and `u(0) = -inf`. A draw is `Z`
rounded up. A cell with no death is the gate's: the body never puts probability on 0.

The two activated outputs are the centre `m = raw_0` as it comes and `s = softplus(raw_1)`.

References are computed with mpmath at 50 digits, never with the code under test.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
mpmath = pytest.importorskip("mpmath")

from views_hydranet.distributions import get_family  # noqa: E402
from views_hydranet.distributions.lognormal import LognormalFamily  # noqa: E402

mpmath.mp.dps = 120


def _phi_cdf(x):
    return mpmath.ncdf(x)


def _ref_prob(y: int, m, s):
    """P(y) at 120 digits, from the tail on the interval's side (no cancellation near 1)."""
    ub = (mpmath.log(y) - m) / s
    if y == 1:
        return _phi_cdf(ub)
    ua = (mpmath.log(y - 1) - m) / s
    if ub < 0:
        return _phi_cdf(ub) - _phi_cdf(ua)
    return _phi_cdf(-ua) - _phi_cdf(-ub)


def _ref_log_prob(y: int, m: float, s: float):
    """log P(y) at 120 digits."""
    return mpmath.log(_ref_prob(y, mpmath.mpf(m), mpmath.mpf(s)))


def _ref_grad(y: int, m: float, s: float):
    """d(-log P)/dm and d(-log P)/ds at 50 digits, from the formulas (not from autograd)."""
    m, s = mpmath.mpf(m), mpmath.mpf(s)
    ub = (mpmath.log(y) - m) / s
    p = _ref_prob(y, m, s)
    pdf_b = mpmath.npdf(ub)
    if y == 1:
        pdf_a, ua = mpmath.mpf(0), mpmath.mpf(0)
    else:
        ua = (mpmath.log(y - 1) - m) / s
        pdf_a = mpmath.npdf(ua)
    d_m = (pdf_b - pdf_a) / (s * p)
    d_s = (ub * pdf_b - ua * pdf_a) / (s * p)
    return float(d_m), float(d_s)


CASES = [
    (1, 0.0, 2.0),
    (2, 0.0, 2.0),
    (25, 1.0, 1.5),
    (1, -3.0, 0.5),
    (1, 4.0, 0.7),
    (7, -1.3, 1.7),
    (1000, 2.0, 1.0),
    (3, 8.0, 0.2),  # far below the centre
    (3, 8.0, 0.15),  # so far below that only the side of the smaller tail resolves it
    (2, 10.0, 0.2),
    (50_000, 0.5, 0.4),  # far above the centre
    (2, 0.0, 0.01),  # a very narrow distribution
    (1_000_000, 0.0, 6.0),  # a very wide one
]


def _family():
    return LognormalFamily()


def _log_prob(y, m, s):
    t = lambda v: torch.tensor([float(v)], dtype=torch.float64)  # noqa: E731
    return LognormalFamily.log_prob_counts(t(m), t(s), t(y))


@pytest.mark.parametrize("y,m,s", CASES)
def test_the_probability_of_each_count_matches_a_50_digit_reference(y, m, s):
    got = float(_log_prob(y, m, s))
    want = float(_ref_log_prob(y, m, s))
    assert math.isfinite(got)
    assert abs(got - want) <= 1e-9 * max(1.0, abs(want)), (got, want)


@pytest.mark.parametrize("m,s", [(0.0, 2.0), (1.0, 0.8), (-2.0, 1.5), (3.0, 0.3)])
def test_the_probabilities_sum_to_one(m, s):
    n = 20_000
    y = torch.arange(1, n + 1, dtype=torch.float64)
    total = torch.exp(
        LognormalFamily.log_prob_counts(torch.full_like(y, m), torch.full_like(y, s), y)
    ).sum()
    rest = 1 - float(_phi_cdf((mpmath.log(n) - m) / s))  # P(Z > n)
    assert abs(float(total) + rest - 1.0) < 1e-10


@pytest.mark.parametrize("y,m,s", CASES)
def test_the_gradients_equal_the_formulas(y, m, s):
    mm = torch.tensor([m], dtype=torch.float64, requires_grad=True)
    ss = torch.tensor([s], dtype=torch.float64, requires_grad=True)
    (
        -LognormalFamily.log_prob_counts(mm, ss, torch.tensor([float(y)], dtype=torch.float64))
    ).sum().backward()
    d_m, d_s = _ref_grad(y, m, s)
    assert torch.isfinite(mm.grad).all() and torch.isfinite(ss.grad).all()
    assert abs(float(mm.grad) - d_m) <= 1e-7 * max(1.0, abs(d_m)), (float(mm.grad), d_m)
    assert abs(float(ss.grad) - d_s) <= 1e-7 * max(1.0, abs(d_s)), (float(ss.grad), d_s)


def test_the_output_step_takes_the_centre_as_it_comes_and_softplus_on_the_spread():
    raw = torch.tensor([[-90.0, -2.0], [-1.0, 0.5], [0.0, 3.0], [5.0, 1.0], [40.0, -5.0]])
    out = _family().activate(raw)
    assert torch.equal(out[..., 0], raw[..., 0])
    assert torch.equal(out[..., 1], torch.nn.functional.softplus(raw[..., 1]))


def test_the_gradient_is_finite_far_below_zero():
    # Code review of #826: rebuilding m from softplus(raw_0) gave -inf at raw_0 = -90 in float32.
    raw = torch.tensor([[-90.0, 0.5], [-110.0, 0.5]], requires_grad=True)
    loss = _family().nll(_family().activate(raw), torch.log1p(torch.tensor([5.0, 1.0])))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(raw.grad).all()


def test_a_bad_target_is_refused_as_for_every_family():
    params = _params(0.0, 2.0, shape=(2,))
    for bad in (torch.tensor([float("nan"), 1.0]), torch.tensor([-1.0, 1.0])):
        with pytest.raises(ValueError):
            _family().nll(params, bad)


def _params(m: float, s: float, shape=(4, 5), dtype=torch.float32):
    full = torch.full(shape, 0.0, dtype=torch.float64)
    return torch.stack([full + m, full + s], dim=-1).to(dtype)


def test_draws_follow_the_probabilities():
    m, s = 0.5, 1.5
    params = _params(m, s, shape=(200_000,))
    draws = _family().sample(params, 1, torch.Generator().manual_seed(3)).squeeze(-1).double()
    assert torch.equal(draws, draws.round()) and float(draws.min()) >= 1.0
    n = draws.numel()
    for y in range(1, 7):
        p = math.exp(float(_ref_log_prob(y, m, s)))
        freq = float((draws == y).double().mean())
        se = math.sqrt(p * (1 - p) / n)
        assert abs(freq - p) < 5 * se, (y, freq, p)


def test_the_same_generator_gives_the_same_draws_and_another_does_not():
    params = _params(1.0, 1.0)
    a = _family().sample(params, 3, torch.Generator().manual_seed(7))
    b = _family().sample(params, 3, torch.Generator().manual_seed(7))
    c = _family().sample(params, 3, torch.Generator().manual_seed(8))
    assert a.shape == (4, 5, 3)
    assert torch.equal(a, b) and not torch.equal(a, c)


@pytest.mark.parametrize("m,s", [(0.0, 2.0), (1.0, 0.8), (-2.0, 1.5), (2.5, 1.2)])
def test_the_mean_equals_a_direct_sum(m, s):
    # E[ceil Z] = 1 + sum_{k>=1} P(Z > k): the first million terms summed exactly (scipy, fsum),
    # the rest as the integral, whose correction terms are below 1e-12 that far out.
    np = pytest.importorskip("numpy")
    stats = pytest.importorskip("scipy.stats")
    big_k = 1_000_000
    k = np.arange(1, big_k + 1, dtype=float)
    head = math.fsum(stats.norm.sf((np.log(k) - m) / s))
    s_k = stats.norm.sf((math.log(big_k) - m) / s)
    rest = math.exp(m + s * s / 2) * stats.norm.cdf((m + s * s - math.log(big_k)) / s)
    ref = 1.0 + head + rest - big_k * s_k - 0.5 * s_k
    got = float(_family().mean(_params(m, s, shape=(1,), dtype=torch.float64))[0])
    assert abs(got - ref) <= 1e-9 * ref, (got, ref)


def test_the_body_never_says_no_death():
    assert torch.equal(_family().prob_positive(_params(0.0, 2.0)), torch.ones(4, 5))


def test_a_cell_without_a_death_does_not_enter_the_loss_or_its_gradient():
    # Cells with no death carry numbers that would give NaN or inf in the formula.
    raw = torch.tensor([[0.0, 0.5], [80.0, -60.0], [-90.0, 90.0]], requires_grad=True)
    params = _family().activate(raw)
    target = torch.log1p(torch.tensor([3.0, 0.0, 0.0]))
    loss = _family().nll(params, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.equal(raw.grad[1:], torch.zeros_like(raw.grad[1:]))
    assert torch.isfinite(raw.grad).all() and bool((raw.grad[0] != 0).any())


def test_the_loss_is_divided_by_all_cells():
    params = _params(0.0, 2.0, shape=(10,))
    counts = torch.tensor([0, 0, 1, 0, 25, 0, 0, 0, 3, 0], dtype=torch.float32)
    loss = _family().nll(params, torch.log1p(counts))
    y = counts[counts > 0].double()
    by_hand = -LognormalFamily.log_prob_counts(torch.zeros_like(y), torch.full_like(y, 2.0), y)
    assert abs(float(loss) - float(by_hand.sum()) / 10) < 1e-6


def test_the_loss_honours_a_weight():
    params = _params(0.0, 2.0, shape=(4,))
    counts = torch.tensor([1.0, 2.0, 0.0, 5.0])
    weight = torch.tensor([2.0, 0.0, 1.0, 0.5])
    loss = _family().nll(params, torch.log1p(counts), weight=weight)
    y = torch.tensor([1.0, 5.0], dtype=torch.float64)
    terms = -LognormalFamily.log_prob_counts(torch.zeros_like(y), torch.full_like(y, 2.0), y)
    by_hand = (2.0 * terms[0] + 0.5 * terms[1]) / 3.5
    assert abs(float(loss) - float(by_hand)) < 1e-6


def test_a_count_is_read_as_the_whole_number_it_is():
    # float32 log1p(25) read back with float32 expm1 is 24.999998 (#730); the loss must see 25.
    # Compared in float64 at 1e-12: reading 24.999998 moves -log P by about 1e-7.
    params = _params(1.0, 1.5, shape=(1,), dtype=torch.float64)
    target = torch.log1p(torch.tensor([25.0]))  # float32, as the training data are
    got = float(_family().nll(params, target))
    want = -float(_ref_log_prob(25, 1.0, 1.5))
    assert abs(got - want) < 1e-12 * abs(want)


@pytest.mark.parametrize("y,m,s", [(50_000, 0.5, 0.4), (1_000_000, 0.0, 6.0), (3, 8.0, 0.2)])
def test_the_loss_is_computed_in_float64_inside(y, m, s):
    params = _params(m, s, shape=(1,), dtype=torch.float64)
    target = torch.log1p(torch.tensor([float(y)], dtype=torch.float64))
    got = float(_family().nll(params, target))
    want = -float(_ref_log_prob(y, m, s))
    assert abs(got - want) <= 1e-9 * max(1.0, abs(want)), (got, want)


def test_draws_are_made_in_float64():
    # float32 normal draws stop at about 5.8 standard deviations; the family draws in float64.
    m, s = 0.3, 1.7
    params = _params(m, s, shape=(500,), dtype=torch.float64)
    got = _family().sample(params, 2, torch.Generator().manual_seed(11))
    e = torch.randn((500, 2), generator=torch.Generator().manual_seed(11), dtype=torch.float64)
    log_z = params[..., 0].unsqueeze(-1) + s * e
    want = torch.where(log_z <= 0, torch.ones_like(log_z), torch.ceil(torch.exp(log_z)))
    assert torch.equal(got, want)


def test_no_death_anywhere_gives_a_zero_loss_connected_to_the_graph():
    raw = torch.zeros(3, 2, requires_grad=True)
    loss = _family().nll(_family().activate(raw), torch.zeros(3))
    loss.backward()
    assert float(loss) == 0.0 and raw.grad is not None


def test_the_start_is_centre_zero_and_spread_two():
    bias = _family().initial_raw_bias()
    out = _family().activate(bias.unsqueeze(0))[0].double()
    assert abs(float(out[0])) < 1e-6
    assert abs(float(out[1]) - 2.0) < 1e-6


def test_the_registry_knows_the_family():
    from views_hydranet.distributions.registry import FAMILY_N_PARAMS

    assert isinstance(get_family("lognormal"), LognormalFamily)
    assert FAMILY_N_PARAMS["lognormal"] == 2 == LognormalFamily().n_params
