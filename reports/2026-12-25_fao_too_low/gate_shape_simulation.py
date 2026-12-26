"""Simulation: the gate as the negative binomial's chance of deaths, the body as its shape r.

    python gate_shape_simulation.py <shape of the world> [seed]

The world is the one of `link_simulation.py`: y[t] ~ NB(mean 0.01 + 0.95 * y[t-1], shape), with
the shape given on the command line (2 as there, or 0.5, close to the recorded state-based
deaths). A small network sees log1p(y[t-1]) and gives two numbers. Four arms, same data, same
training:

    softplus_nb  mean = softplus(raw), r = softplus(raw)      today's body
    exp_nb       mean = exp(raw),      r = softplus(raw)      the body on the pods
    gate_joint   chance of deaths g = sigmoid(z), r = softplus(raw); the negative binomial with
                 P(0) = 1 - g and shape r; both trained through its likelihood
    gate_split   the same distribution, but z is trained only on "deaths or none" (the gate's
                 loss today) and r through the likelihood with z held fixed

Every arm is held as (x, r) with x = -log p, p the negative binomial's probability parameter:
mean = r * (e^x - 1), P(0) = e^(-r x). For the gate arms x = softplus(z) / r, for the others
x = log(1 + mean / r). One likelihood and one sampler serve all four.

Written down before running:
  1. gate_joint gives 80-120% of the recorded deaths one month ahead in every size class, in
     both worlds, and an r within a factor 1.5 of the truth: it is the same family with a
     gradient that does not vanish (GATE_AS_P.md, Proposition 3).
  2. gate_split gives the right chance of zero in every class. In the world with shape 2 its
     r in the classes from 100 upwards is not within a factor 1.5 of the truth, because "deaths
     or none" says almost nothing there (P(0) below 0.001) and r has to repair the mean.
  3. In the world with shape 0.5 gate_split is closer than in the world with shape 2.
  4. No gate arm is better than exp_nb over 36 months of fed-back draws, and a gate arm can
     stop on the size limit.

Also printed: the true mean in % of the recorded deaths per class, which shows how noisy a
class is, and the mean each arm gives for counts far above the training months.

A forecast stops, as in the package, when a mean is not finite or a draw is above 1,000 times
the largest count of the training months.
"""

import sys

import numpy as np
import torch

EDGES = np.array([0.5, 9.5, 99.5, 999.5])
NAMES = ("0", "1-9", "10-99", "100-999", "1000+")
CELLS, MONTHS = 40_000, 48
TRAJECTORIES, SHOWN, LIMIT = 64, (1, 6, 12, 18, 24, 36), 1000
ARMS = ("softplus_nb", "exp_nb", "gate_joint", "gate_split")
BEYOND = (1e2, 1e3, 1e4, 1e5, 1e6, 1e7)
softplus = torch.nn.functional.softplus


def world(rng, shape):
    """[months, cells]: 3% of cells start with a lognormal size, each month follows the last."""
    y = np.zeros((MONTHS, CELLS))
    start = rng.random(CELLS) < 0.03
    y[0, start] = np.round(np.exp(rng.normal(2.0, 2.2, start.sum())))
    for t in range(1, MONTHS):
        y[t] = rng.poisson(rng.gamma(shape, (0.01 + 0.95 * y[t - 1]) / shape))
    return y


def x_of_gate(z, r):
    """-log p of the negative binomial with shape r whose chance of deaths is sigmoid(z)."""
    return softplus(z) / r


def x_of_mean(mean, r):
    return torch.log1p(mean / r)


def log_likelihood(x, r, y):
    """log NB(y; shape r, p = e^-x). With y = 0 it is -r x, the log of the chance of none."""
    return (
        torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1)
        - r * x + torch.xlogy(y, -torch.expm1(-x))
    )  # fmt: skip


class Net(torch.nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.body = torch.nn.Sequential(
            torch.nn.Linear(1, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 2),
        )  # fmt: skip

    def forward(self, count):
        """(x, r, z); z is the gate's logit and None in the arms without a gate."""
        raw = self.body(torch.log1p(count)[:, None])
        r = softplus(raw[:, 1]).clamp_min(1e-6)
        if self.arm.startswith("gate"):
            return x_of_gate(raw[:, 0], r), r, raw[:, 0]
        mean = torch.exp(raw[:, 0]) if self.arm == "exp_nb" else softplus(raw[:, 0])
        return x_of_mean(mean.clamp_min(1e-6), r), r, None


def loss_of(arm, net, before, after):
    x, r, z = net(before)
    if arm != "gate_split":
        return -log_likelihood(x, r, after).mean()
    some = (after > 0).float()
    gate = torch.nn.functional.binary_cross_entropy_with_logits(z, some)
    return gate - log_likelihood(x_of_gate(z.detach(), r), r, after).mean()


def train(arm, before, after, seed):
    torch.manual_seed(seed)
    net = Net(arm)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    pick = torch.Generator().manual_seed(seed)
    for _ in range(4000):
        i = torch.randint(0, len(before), (65_536,), generator=pick)
        opt.zero_grad()
        loss_of(arm, net, before[i], after[i]).backward()
        opt.step()
    return net


def given(net, count):
    """x and r for an array of last month's counts, float64."""
    with torch.no_grad():
        x, r, _ = net(torch.tensor(count, dtype=torch.float32))
    return x.numpy().astype(np.float64), r.numpy().astype(np.float64)


def against(totals, expected):
    """[months, trajectories] totals as text: mean and 5th-95th percentile of single ones."""
    out = []
    for t in SHOWN:
        if t > len(totals):
            break
        one = 100 * totals[t - 1] / expected[t - 1]
        low, high = np.percentile(one, [5, 95])
        out.append(f"month {t}: {one.mean():.0f}% ({low:.0f}-{high:.0f})")
    return ", ".join(out)


def roll(net, start, top, rng):
    """36 months, each month's draw fed back. Returns the totals and why it stopped, if it did."""
    state, totals = np.tile(start, TRAJECTORIES), []
    for t in range(1, 37):
        x, r = given(net, state)
        with np.errstate(over="ignore"):
            scale = np.expm1(x)
        if not np.isfinite(r * scale).all():
            return np.array(totals), f"stopped at month {t}: a mean is not finite"
        rate = rng.gamma(r) * scale
        if rate.max() > LIMIT * top:
            return np.array(totals), f"stopped at month {t}: a draw above {LIMIT} x {top:.0f}"
        state = rng.poisson(rate).astype(np.float64)
        totals.append(state.reshape(TRAJECTORIES, CELLS).sum(1))
    return np.array(totals), ""


def by_class(group, text):
    return "; ".join(f"{n}: {text(group == g)}" for g, n in enumerate(NAMES) if (group == g).any())


def main(shape, seed=0):
    shape, seed = float(shape), int(seed)
    rng = np.random.default_rng(seed)
    y = world(rng, shape)
    fit, test = y[:12], y[12:]  # training months, then 36 months to forecast
    before = torch.tensor(fit[:-1].ravel(), dtype=torch.float32)
    after = torch.tensor(fit[1:].ravel(), dtype=torch.float32)
    large = int((fit[:-1] >= 100).sum())
    print(
        f"world with shape {shape}, seed {seed}. training pairs with 100 or more deaths ", end=""
    )
    print(f"last month: {large} of {before.numel()}")
    months = np.arange(1, 37)
    expected = 0.95**months * fit[-1].sum() + 0.01 * CELLS * (1 - 0.95**months) / 0.05
    state, truth = np.tile(fit[-1], TRAJECTORIES), []
    for _ in range(36):
        state = rng.poisson(rng.gamma(shape, (0.01 + 0.95 * state) / shape))
        truth.append(state.reshape(TRAJECTORIES, CELLS).sum(1))
    print("64 continuations of the true process, total in % of the exact expected total, ", end="")
    print(f"mean (5th-95th percentile of single ones): {against(np.array(truth), expected)}")
    prev, nxt = test[:-1].ravel(), test[1:].ravel()
    group = np.digitize(prev, EDGES)
    none = by_class(group, lambda u: f"{100 * (nxt[u] == 0).mean():.2f}%")
    print(f"recorded share of cells with no deaths next month, by deaths last month: {none}")
    right = 0.01 + 0.95 * prev
    noise = by_class(group, lambda u: f"{100 * right[u].sum() / max(nxt[u].sum(), 1):.0f}%")
    print(f"the true mean in % of recorded deaths (how noisy each class is): {noise}")
    print(f"largest count in the training months: {fit.max():.0f}")
    for arm in ARMS:
        net = train(arm, before, after, seed)
        x, r = given(net, prev)
        with np.errstate(over="ignore"):
            mean = r * np.expm1(x)
        print(f"\n{arm}")
        if not np.isfinite(mean).all():
            print(f"  one month ahead: {int((~np.isfinite(mean)).sum())} means are not finite")
        ok = np.isfinite(mean)
        one = by_class(group, lambda u: f"{100 * mean[u & ok].sum() / max(nxt[u].sum(), 1):.0f}%")
        print(f"  one month ahead, mean in % of recorded deaths, by deaths last month: {one}")
        zero = by_class(group, lambda u: f"{100 * np.exp(-r[u] * x[u]).mean():.2f}%")
        print(f"  forecast chance of no deaths next month: {zero}")
        size = by_class(group, lambda u: f"{np.median(r[u]):.2f}")
        print(f"  median shape r given (truth {shape}): {size}")
        print(f"  largest mean given: {mean[ok].max():.0f} (largest recorded: {test.max():.0f})")
        xs, rs = given(net, np.array(BEYOND))
        with np.errstate(over="ignore"):
            far = "; ".join(
                f"{c:.0e}: {v:.3g} (r {q:.2f})" for c, v, q in zip(BEYOND, rs * np.expm1(xs), rs)
            )
        print(f"  mean given for a count last month of (the right mean is 0.95 times it): {far}")
        totals, why = roll(net, fit[-1], fit.max(), np.random.default_rng(seed + 1))
        print("  36 months, draws fed back, total in % of the exact expected total: ", end="")
        print(against(totals, expected) or "no month finished")
        if why:
            print(f"  {why}")


if __name__ == "__main__":
    main(*sys.argv[1:])
