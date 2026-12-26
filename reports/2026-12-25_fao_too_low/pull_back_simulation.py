"""Simulation: which form of the log-link body cannot run away when its own draws are fed back?

    python pull_back_simulation.py [seed] [largest slope B] [training steps]

Synthetic months with a known answer. The right mean of a cell is

    0.01 + 0.5 * last month + 0.45 * average of the last 12 months,      shape 0.5,

so a cell follows its own recent level, and ten times more deaths give ten times the mean.
A small network sees log1p(last month) and log1p(that average) and gives a mean and a shape.
In the forecast each month's draw is fed back, into "last month" and into the average.
Four forms of the mean, same data, same training, all with the negative binomial loss:

    free          exp(r)                                  today's log-link body
    slope_only    exp(r) * (1+last)^b                     b between 0 and 1, r free
    bounded_last  K * sigmoid(r) * (1+last)^b             b at most B, multiplier at most K
    bounded_mix   K * sigmoid(r) * (1+recent)^b           recent = w*last + (1-w)*average

r and b come from the network and may depend on everything it sees. w is one learned number, the
same for every cell. K = (1 + 10 * largest training value)^(1 - B). For the two bounded forms it
is proved (PULL_BACK.md, Propositions 1 and 2) that the average forecast of a cell never passes
the larger of its starting size and about 10 times the largest training value. No form has an
upper limit on a single month's mean: a larger last month always gives a larger mean.

Three tests:
  1. one month ahead, no feedback: the mean in % of the right mean, by deaths last month;
  2. 36 months from the last training month, draws fed back: the total in % of the exact
     expected total, and how many of 32 trajectories are stopped;
  3. a war larger than anything in training: cells that held 1, 10 or 100 times the largest
     training value for 12 months. 200 trajectories, draws fed back.
A trajectory is "stopped" when a draw passes 1000 times the largest training value (the package's
rule, ADR-082). Its cell then counts as 0, as the package does not feed such a value back.

Written down before running:
  - free: beyond the training values its slope is not set by any data. In at least one of six
    seeds it is above 1 there, and cells started at 10 or 100 times the largest training value
    are then stopped in more than 10% of trajectories.
  - slope_only: no better than free in this respect, because r can grow with last month.
  - bounded_last and bounded_both: no trajectory stopped, in any seed (this is the proof; a stop
    would mean an error in the proof or the code).
  - bounded_last: far too low (under 30% of the right mean) where last month was 0 and the
    12-month average is 10 or more, because its mean cannot pass K after a month without deaths.
  - bounded_mix: within 70% to 130% of the right mean in every class of test 1. In test 3 at
    forecast month 1 about 100% for the cell at the largest training value, and at most about
    79% and 63% for the cells at 10 and 100 times (at B = 0.9 the mean cannot follow a
    proportional rise beyond the data by more than the power 0.9: 10^-0.1 and 100^-0.1).
"""

import sys

import numpy as np
import torch

CELLS, WINDOW, BURN, FIT, AHEAD = 40_000, 12, 12, 12, 36
BIRTH, OWN, AVERAGE, SHAPE = 0.01, 0.5, 0.45, 0.5
EDGES = np.array([0.5, 9.5, 99.5, 999.5])
NAMES = ("0", "1-9", "10-99", "100-999", "1000+")
FORMS = ("free", "slope_only", "bounded_last", "bounded_mix")
TRAJECTORIES, PROBE_TRAJECTORIES, PROBES = 32, 200, (1, 10, 100)
LEVEL_FACTOR, STOP_FACTOR, SHOWN = 10, 1000, (1, 18, 36)
TOO_LARGE_TO_DRAW = 1e15  # numpy cannot draw a Poisson above about 9e18


def right_mean(last, average):
    return BIRTH + OWN * last + AVERAGE * average


def world(rng):
    """[months, cells] counts; 3% of cells start with a lognormal level held for 12 months."""
    level = np.zeros(CELLS)
    active = rng.random(CELLS) < 0.03
    level[active] = np.round(np.exp(rng.normal(2.0, 2.2, active.sum())))
    y = [level] * WINDOW
    for _ in range(BURN + FIT + AHEAD):
        mean = right_mean(y[-1], np.mean(y[-WINDOW:], axis=0))
        y.append(rng.poisson(rng.gamma(SHAPE, mean / SHAPE)))
    return np.array(y, dtype=np.float64)


def expected(history):
    """Exact expected counts [AHEAD, cells] of the true process given 12 months [12, cells]."""
    months = list(history)
    for _ in range(AHEAD):
        months.append(right_mean(months[-1], np.mean(months[-WINDOW:], axis=0)))
    return np.array(months[WINDOW:])


class Body(torch.nn.Module):
    def __init__(self, form, largest_seen, largest_slope):
        super().__init__()
        self.form, self.largest_slope = form, largest_slope
        self.log_k = (1 - largest_slope) * np.log1p(LEVEL_FACTOR * largest_seen)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 3),
        )  # fmt: skip
        self.raw_share = torch.nn.Parameter(torch.zeros(()))  # w = 1/2 at the start

    def forward(self, last, average):
        """(log mean, shape)."""
        x1, x2 = torch.log1p(last), torch.log1p(average)
        r, raw_shape, u = self.net(torch.stack([x1, x2], dim=1)).unbind(dim=1)
        shape = torch.nn.functional.softplus(raw_shape).clamp_min(1e-6)
        if self.form == "free":
            return r, shape
        if self.form == "slope_only":
            return r + torch.sigmoid(u) * x1, shape
        multiplier = self.log_k + torch.nn.functional.logsigmoid(r)
        slope = self.largest_slope * torch.sigmoid(u)
        if self.form == "bounded_last":
            return multiplier + slope * x1, shape
        share = torch.sigmoid(self.raw_share)
        return multiplier + slope * torch.log1p(share * last + (1 - share) * average), shape


def loss_of(log_mean, shape, y):
    mean = torch.exp(log_mean)
    return -(
        torch.lgamma(y + shape) - torch.lgamma(shape) - torch.lgamma(y + 1)
        + shape * torch.log(shape / (shape + mean)) + y * (log_mean - torch.log(shape + mean))
    ).mean()  # fmt: skip


def train(form, inputs, target, largest_seen, largest_slope, seed, steps=4000):
    torch.manual_seed(seed)
    body = Body(form, largest_seen, largest_slope)
    opt = torch.optim.Adam(body.parameters(), lr=1e-3)
    pick = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(0, len(target), (65_536,), generator=pick)
        opt.zero_grad()
        loss_of(*body(inputs[0][i], inputs[1][i]), target[i]).backward()
        opt.step()
    return body


def answer(body, last, average):
    """(log mean, shape) as float64 arrays."""
    with torch.no_grad():
        log_mean, shape = body(
            torch.tensor(last, dtype=torch.float32), torch.tensor(average, dtype=torch.float32)
        )
    return log_mean.numpy().astype(np.float64), shape.numpy().astype(np.float64)


def roll(body, history, rng, limit):
    """Draws [AHEAD, n] with each draw fed back, and which of the n were stopped.

    `history` is [12, n]. A stopped cell counts as 0 from its stop on."""
    months, stopped, out = list(history), np.zeros(history.shape[1], bool), []
    for _ in range(AHEAD):
        log_mean, shape = answer(body, months[-1], np.mean(months[-WINDOW:], axis=0))
        mean = np.exp(np.minimum(log_mean, np.log(TOO_LARGE_TO_DRAW)))
        draw = rng.poisson(rng.gamma(shape, mean / shape)).astype(np.float64)
        stopped |= (draw > limit) | (log_mean >= np.log(TOO_LARGE_TO_DRAW))
        draw[stopped] = 0.0
        months.append(draw)
        out.append(draw)
    return np.array(out), stopped


def by_class(mean, right, last, average):
    group = np.digitize(last, EDGES)
    parts = [
        f"{n}: {100 * mean[group == g].sum() / right[group == g].sum():.0f}%"
        for g, n in enumerate(NAMES) if (group == g).any()
    ]  # fmt: skip
    back = (last == 0) & (average >= 10)
    parts.append(
        f"0 after an average of 10+: {100 * mean[back].sum() / right[back].sum():.0f}%"
        f" ({back.sum()} cell-months)"
    )
    return "; ".join(parts)


def percent(part, whole):
    return f"{100 * part / whole:.0f}%"


def slopes_beyond(body, largest_seen):
    """Slope of the log mean from 10 to 100 times the largest training value: when last month
    and the average grow together, and when only last month grows."""
    far = np.array([10.0, 100.0]) * largest_seen
    span = np.log1p(far[1]) - np.log1p(far[0])
    together = answer(body, far, far)[0]
    alone = answer(body, far, np.full(2, far[0]))[0]
    return (together[1] - together[0]) / span, (alone[1] - alone[0]) / span


def main(seed=0, largest_slope=0.9, steps=4000):
    seed, largest_slope, steps = int(seed), float(largest_slope), int(steps)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    y = world(rng)
    origin = WINDOW + BURN + FIT - 1  # the last training month
    # average[t] is the average of the 12 months that end with month t
    average = np.full_like(y, np.nan)
    for t in range(WINDOW - 1, len(y)):
        average[t] = y[t - WINDOW + 1 : t + 1].mean(axis=0)
    before = slice(WINDOW + BURN - 1, origin)  # the months just before the training targets
    largest_seen = float(y[: origin + 1].max())
    limit = STOP_FACTOR * largest_seen
    inputs = tuple(torch.tensor(a[before].ravel(), dtype=torch.float32) for a in (y, average))
    target = torch.tensor(y[before.start + 1 : origin + 1].ravel(), dtype=torch.float32)
    print(
        f"seed {seed}, largest slope {largest_slope}. largest training value {largest_seen:.0f};"
        f" training pairs with 100 or more last month: {(y[before] >= 100).sum()}"
    )
    test_last, test_average = y[origin:-1].ravel(), average[origin:-1].ravel()
    right = right_mean(test_last, test_average)
    history = y[origin - WINDOW + 1 : origin + 1]
    expected_total = expected(history).sum(axis=1)
    for form in FORMS:
        body = train(form, inputs, target, largest_seen, largest_slope, seed, steps)
        print(f"\n{form}")
        mean = np.exp(answer(body, test_last, test_average)[0])
        print("  1. one month ahead, mean in % of the right mean, by deaths last month:")
        print("     " + by_class(mean, right, test_last, test_average))
        draws, stopped = roll(body, np.tile(history, (1, TRAJECTORIES)), rng, limit)
        totals = draws.reshape(AHEAD, TRAJECTORIES, CELLS).sum(axis=2).mean(axis=1)
        hit = stopped.reshape(TRAJECTORIES, CELLS).any(axis=1).sum()
        shown = ", ".join(
            f"month {t}: {percent(totals[t - 1], expected_total[t - 1])}" for t in SHOWN
        )
        print("  2. 36 months, draws fed back, total in % of the exact expected total:")
        print(f"     {shown}; trajectories with a stop: {hit} of {TRAJECTORIES};", end=" ")
        print(f"largest draw {draws.max():.0f}")
        together, alone = slopes_beyond(body, largest_seen)
        print("  3. slope of the log mean from 10 to 100 times the largest training value:")
        print(f"     {together:.2f} when last month and the average grow together,", end=" ")
        print(f"{alone:.2f} when only last month grows")
        if form == "bounded_mix":
            share = float(torch.sigmoid(body.raw_share))
            print(f"     learned share of last month in 'recent': {share:.2f}")
        for k in PROBES:
            start = np.full((WINDOW, PROBE_TRAJECTORIES), k * largest_seen)
            truth = expected(start[:, :1])[:, 0]
            draws, stopped = roll(body, start, rng, limit)
            going = draws[:, ~stopped]
            shown = ", ".join(
                f"month {t}: "
                + (percent(going[t - 1].mean(), truth[t - 1]) if going.size else "none left")
                for t in SHOWN
            )
            print(f"     cell at {k} times the largest training value: stopped", end=" ")
            print(
                f"{stopped.sum()} of {PROBE_TRAJECTORIES}; the others' mean in % of the", end=" "
            )
            print(f"right mean: {shown}")


if __name__ == "__main__":
    main(*sys.argv[1:])
