"""Known answers for the pieces of pull_back_simulation.py."""

import numpy as np
import pull_back_simulation as sim
import torch


class Fixed:
    """A body with a mean we choose: `rule(last, average)` in counts, shape 0.5."""

    def __init__(self, rule):
        self.rule = rule

    def __call__(self, last, average):
        return torch.log(self.rule(last, average)), torch.full_like(last, sim.SHAPE)


def start(level, n):
    return np.full((sim.WINDOW, n), float(level))


def test_feeding_back_the_right_mean_gives_the_exact_expected_path():
    rng = np.random.default_rng(0)
    draws, stopped = sim.roll(Fixed(sim.right_mean), start(500, 40_000), rng, limit=1e12)
    truth = sim.expected(start(500, 1))[:, 0]
    assert not stopped.any()
    for month in (1, 18, 36):
        assert abs(draws[month - 1].mean() / truth[month - 1] - 1) < 0.05


def test_the_average_fed_back_is_the_last_12_months_not_last_month_alone():
    rng = np.random.default_rng(1)
    history = start(0, 20_000)
    history[-1] = 1200.0  # one month with deaths after eleven without: the average is 100
    draws, _ = sim.roll(Fixed(lambda last, average: average + 1e-9), history, rng, limit=1e12)
    assert abs(draws[0].mean() / 100 - 1) < 0.05


def test_a_cell_that_passes_the_limit_is_stopped_and_counts_as_zero_from_then_on():
    rng = np.random.default_rng(2)
    draws, stopped = sim.roll(
        Fixed(lambda last, average: 10 * (1 + last)), start(100, 50), rng, 1e6
    )
    assert stopped.all()
    assert (draws <= 1e6).all() and (draws[-1] == 0).all()


def test_the_two_bounded_forms_stay_under_the_envelope_whatever_the_weights_are():
    last = torch.tensor([0.0, 3.0, 1e3, 1e6, 1e9, 0.0, 1e9])
    average = torch.tensor([0.0, 50.0, 10.0, 1e6, 1e2, 1e9, 1e9])
    for form in ("bounded_last", "bounded_mix"):
        for seed in range(20):
            torch.manual_seed(seed)
            body = sim.Body(form, largest_seen=5000.0, largest_slope=0.9)
            with torch.no_grad():
                for p in body.parameters():
                    p.mul_(30.0).add_(torch.randn_like(p))  # far from any trained network
                share = float(torch.sigmoid(body.raw_share))
                log_mean = body(last, average)[0].double()
            recent = last if form == "bounded_last" else share * last + (1 - share) * average
            envelope = body.log_k + 0.9 * torch.log1p(recent.double())
            assert (log_mean <= envelope + 1e-3).all()  # float32 inside the body


def test_the_other_two_forms_can_leave_the_envelope():
    last = average = torch.tensor([1e6, 1e9])
    for form in ("free", "slope_only"):
        above = 0
        for seed in range(20):
            torch.manual_seed(seed)
            body = sim.Body(form, largest_seen=5000.0, largest_slope=0.9)
            with torch.no_grad():
                for p in body.parameters():
                    p.mul_(30.0)
                above += int((body(last, average)[0] > body.log_k + 0.9 * torch.log1p(last)).any())
        assert above > 0
