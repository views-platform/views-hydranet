"""Simulation: does a softplus mean on log1p inputs compress large counts, and does it collapse in the rollout?

    python link_simulation.py [seed]

Synthetic months with a known answer: y[t] ~ NB(mean 0.01 + 0.95 * y[t-1], shape 2), so the right mean is
linear in last month's count. A small network sees log1p(y[t-1]) (as HydraNet does) and gives a mean and a
shape. Three arms, same data, same training:

    softplus_nb       mean = softplus(raw), negative binomial loss   (HydraNet's `nll_softplus_nb`)
    softplus_poisson  mean = softplus(raw), Poisson loss             (same link, no down-weighting by variance)
    exp_nb            mean = exp(raw),      negative binomial loss   (log link)

Written down before running: softplus_nb gives well under half the recorded deaths where last month had 100
or more, and its 36-month forecast (each month's draw fed back) falls far below the truth; exp_nb does
neither and does not explode. softplus_poisson tells whether the loss or the link is the cause.

Changed after the markov session's review (2026-12-25): the 36-month totals were first compared with the one
realised world, which is itself very noisy. They are now compared with the exact expected total given the
last training month, E[total at t] = 0.95^t * total(0) + 0.01 * cells * (1 - 0.95^t) / 0.05, from 64
trajectories, and the realised world and 64 continuations of the true process are shown beside them.
"""

import sys

import numpy as np
import torch

EDGES = np.array([0.5, 9.5, 99.5, 999.5])
NAMES = ("0", "1-9", "10-99", "100-999", "1000+")
CELLS, MONTHS, SHAPE = 40_000, 48, 2.0
TRAJECTORIES, SHOWN = 64, (1, 6, 12, 18, 24, 36)


def world(rng):
    """[months, cells] counts: 3% of cells start with a lognormal size, each month follows the last."""
    y = np.zeros((MONTHS, CELLS))
    start = rng.random(CELLS) < 0.03
    y[0, start] = np.round(np.exp(rng.normal(2.0, 2.2, start.sum())))
    for t in range(1, MONTHS):
        mean = 0.01 + 0.95 * y[t - 1]
        y[t] = rng.poisson(rng.gamma(SHAPE, mean / SHAPE))
    return y


class Net(torch.nn.Module):
    def __init__(self, link):
        super().__init__()
        self.link = link
        self.body = torch.nn.Sequential(
            torch.nn.Linear(1, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2)
        )

    def forward(self, count):
        raw = self.body(torch.log1p(count)[:, None])
        mean = torch.exp(raw[:, 0]) if self.link == "exp" else torch.nn.functional.softplus(raw[:, 0])
        return mean.clamp_min(1e-6), torch.nn.functional.softplus(raw[:, 1]).clamp_min(1e-6)


def loss_of(kind, mean, shape, y):
    if kind == "poisson":
        return (mean - y * torch.log(mean)).mean()
    return -(
        torch.lgamma(y + shape) - torch.lgamma(shape) - torch.lgamma(y + 1)
        + shape * torch.log(shape / (shape + mean)) + y * torch.log(mean / (shape + mean))
    ).mean()  # fmt: skip


def train(link, kind, before, after, seed):
    torch.manual_seed(seed)
    net = Net(link)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    pick = torch.Generator().manual_seed(seed)
    for _ in range(4000):
        i = torch.randint(0, len(before), (65_536,), generator=pick)
        opt.zero_grad()
        loss_of(kind, *net(before[i]), after[i]).backward()
        opt.step()
    return net


def against(totals, expected):
    """[months, trajectories] totals as text: mean over trajectories and the 5th to 95th percentile of single ones."""
    out = []
    for t in SHOWN:
        one = 100 * totals[t - 1] / expected[t - 1]
        out.append(f"month {t}: {one.mean():.0f}% ({np.percentile(one, 5):.0f}-{np.percentile(one, 95):.0f})")
    return ", ".join(out)


def main(seed=0):
    rng = np.random.default_rng(seed)
    y = world(rng)
    fit, test = y[:12], y[12:]  # training months, then 36 months to forecast
    before = torch.tensor(fit[:-1].ravel(), dtype=torch.float32)
    after = torch.tensor(fit[1:].ravel(), dtype=torch.float32)
    print(f"seed {seed}. training pairs with 100 or more deaths last month: {(fit[:-1] >= 100).sum()} of {before.numel()}")
    months = np.arange(1, 37)
    expected = 0.95**months * fit[-1].sum() + 0.01 * CELLS * (1 - 0.95**months) / 0.05
    realised = ", ".join(f"month {t}: {100 * test[t - 1].sum() / expected[t - 1]:.0f}%" for t in SHOWN)
    print(f"the realised world, total in % of the exact expected total: {realised}")
    state, truth = np.tile(fit[-1], TRAJECTORIES), []
    for _ in range(36):
        state = rng.poisson(rng.gamma(SHAPE, (0.01 + 0.95 * state) / SHAPE))
        truth.append(state.reshape(TRAJECTORIES, CELLS).sum(1))
    print(f"64 continuations of the true process, same measure, mean (5th-95th percentile of single ones): {against(np.array(truth), expected)}")
    for link, kind in (("softplus", "nb"), ("softplus", "poisson"), ("exp", "nb")):
        net = train(link, kind, before, after, seed)
        with torch.no_grad():
            prev, nxt = test[:-1].ravel(), test[1:].ravel()
            mean = net(torch.tensor(prev, dtype=torch.float32))[0].numpy().astype(np.float64)
            group = np.digitize(prev, EDGES)
            one = "; ".join(
                f"{n}: {100 * mean[group == g].sum() / nxt[group == g].sum():.0f}%"
                for g, n in enumerate(NAMES) if (group == g).any() and nxt[group == g].sum() > 0
            )  # fmt: skip
            state = torch.tensor(np.tile(fit[-1], TRAJECTORIES), dtype=torch.float32)
            draw = torch.Generator().manual_seed(seed + 1)
            totals, largest = [], 0.0
            for t in range(36):
                m, sh = net(state)
                if kind == "poisson":
                    state = torch.poisson(m, generator=draw)
                else:
                    state = torch.poisson(torch._standard_gamma(sh, generator=draw) * m / sh, generator=draw)
                totals.append(state.reshape(TRAJECTORIES, CELLS).sum(1).numpy())
                largest = max(largest, float(state.max()))
        roll = against(np.array(totals), expected)
        print(f"\n{link}_{kind}")
        print(f"  one month ahead, mean in % of recorded deaths, by deaths last month: {one}")
        print(f"  largest mean given: {mean.max():.0f} (largest recorded count: {test.max():.0f})")
        print(f"  36 months, draws fed back, total in % of the exact expected total: {roll}")
        print(f"  largest draw in the 36 months: {largest:.0f}")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
