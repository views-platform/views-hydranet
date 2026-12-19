# ruff: noqa: E501  (analysis script, read only)
"""Story #801, decision 1, second question: how fast does gradient descent reach the right level,
for each choice of outputs of the lognormal cut at 1 (Body T)?

Made-up data with a known answer. No recorded deaths are scored here; only their x values are used,
so that the mix of quiet and large cells is the real one.

  truth      Body T, m = -1.287 + 1.163 x, log s = 0.552 - 0.057 x  (the straight-line fit to
             state-based deaths, `d1_outputs_on_recorded_data.py`); x = the recorded recent levels
             of the 78,385 state-based cell-months with deaths in months 133-456; one draw each.
  model      a small network on x (1 -> 16 tanh -> 2), the same for every choice.
  choices    m_s        m = out1                     s = softplus(out2)
             tau_s      tau = softplus(out1)         s = softplus(out2)
             tau_c      tau = softplus(out1)         1/s^2 = softplus(out2)
             tau_one_s  tau = softplus(out1)         s = softplus(one learned number)
  start      every choice starts at the same distribution in every cell: m = 0, s = 2.
  training   Adam, rate 0.001, batches of 1,024 cell-months, 20,000 steps, 3 seeds.
  loss       the interval likelihood, in the stable form of the review (`lnproto.stable_logpmf_A`).

Read at steps 500, 2,000, 5,000 and 20,000, by cell group: the model's expected deaths divided by
the TRUE expected deaths (from the truth's numbers, not from the sample), and the same for the
expected number of cell-months with 1,000 deaths or more.

Prediction, written before running: at 5,000 steps m_s is below 0.9 in the 10 largest cells (the
review saw 0.77 for one pair of numbers); tau_s and tau_c are within 10% there at 5,000 steps; all
three are within 10% at 20,000; tau_one_s never gets within 10% in the 10 largest cells.

Second run, after the review of 2026-12-19: the same with the truth of the FLEXIBLE fit to
state-based deaths (`results/d1_flexible_numbers.json`), where cells with no recent deaths have
m = -7.6 and s = 3.1, that is, where m and s are tied most strongly. Only m_s and tau_s.

Usage: python d1_descent.py <cells.npz> <out.csv> [flexible]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "2026-12-18_forecast_level_check"
        / "reviews"
        / "numerics"
    ),
)
import cells  # noqa: E402
import lnproto as L  # noqa: E402
import lognormal_np as ln  # noqa: E402

torch.set_default_dtype(torch.float64)
F = torch.nn.functional
TRUTH = (-1.287, 1.163, 0.552, -0.057)
READ_AT = (500, 2000, 5000, 20000)


def lam_t(a):
    return L.SQRT_2_OVER_PI / torch.special.erfcx(-a * L.INV_SQRT2)


def a_from_ratio_t(r):
    """Solve a + lam(a) = r. Newton without a graph, then one step that carries the gradient.
    Below r = 0.03 the series of `lognormal_np.a_from_ratio` (differentiable as written)."""
    small = r < 0.03
    rs = torch.where(small, torch.full_like(r, 0.03), r)
    with torch.no_grad():
        a = rs.clone()
        for _ in range(60):
            la = lam_t(a)
            a = a - (a + la - rs) / (1.0 - la * (a + la)).clamp_min(1e-300)
        la = lam_t(a)
        slope = (1.0 - la * (a + la)).clamp_min(1e-300)
        resid = a + la
    newton = a - (resid - rs) / slope
    rr = torch.where(small, r, torch.ones_like(r))
    return torch.where(small, -(1.0 / rr - 2.0 * rr), newton)


def inv_sp(v):
    return float(np.log(np.expm1(v)))


class Net(torch.nn.Module):
    def __init__(self, choice, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.choice = choice
        self.hidden = torch.nn.Linear(1, 16)
        self.out = torch.nn.Linear(16, 2)
        torch.nn.init.normal_(self.out.weight, std=0.01)
        m0, s0 = 0.0, 2.0
        tau0 = m0 + s0 * float(ln.lam(np.array(m0 / s0)))
        first = m0 if choice == "m_s" else inv_sp(tau0)
        second = inv_sp(s0**-2) if choice == "tau_c" else inv_sp(s0)
        with torch.no_grad():
            self.out.bias.copy_(torch.tensor([first, second]))
        self.one_s = torch.nn.Parameter(torch.tensor(inv_sp(s0)))

    def forward(self, x):
        o = self.out(torch.tanh(self.hidden(x.unsqueeze(-1) / 4.0 - 1.0)))
        if self.choice == "m_s":
            return o[:, 0], F.softplus(o[:, 1])
        tau = F.softplus(o[:, 0])
        s = (
            F.softplus(o[:, 1])
            if self.choice == "tau_s"
            else F.softplus(o[:, 1]) ** -0.5
            if self.choice == "tau_c"
            else F.softplus(self.one_s).expand_as(tau)
        )
        return s * a_from_ratio_t(tau / s), s


def truth_of(which, x):
    """(m, s) of the truth at x (numpy in, numpy out)."""
    if which == "straight":
        return TRUTH[0] + TRUTH[1] * x, np.exp(TRUTH[2] + TRUTH[3] * x)
    import json

    from d1_outputs_on_recorded_data import to_ms

    num = json.loads((Path(__file__).parent / "results" / "d1_flexible_numbers.json").read_text())
    return to_ms("reference", np.array(num["state-based"]["reference"]), x)


def main(cache, out, which="straight", choices=("m_s", "tau_s", "tau_c", "tau_one_s")):
    d = cells.load(cache)["state-based"]
    d = d[d.month <= cells.FIT[1]]
    x = torch.tensor(d.x.to_numpy())
    group = d.group.to_numpy(int)
    m_true, s_true = (torch.tensor(v) for v in truth_of(which, x.numpy()))
    g = torch.Generator().manual_seed(20261219)
    y = torch.floor(L.stable_sample_A(m_true, s_true, 1, generator=g)[:, 0])
    xg = np.unique(np.round(x.numpy(), 2))
    idx = np.searchsorted(xg, np.round(x.numpy(), 2))
    tm, tsf = ln.mean_and_sf("T", *truth_of(which, xg), ts=(1000,))
    print(
        f"made-up data: {len(y):,} cell-months; share with 1 death {float((y == 1).double().mean()):.2f}; largest {float(y.max()):,.0f}; sample deaths / true expected deaths by group:",
        [round(float(y[group == gi].sum()) / tm[idx[group == gi]].sum(), 2) for gi in range(4)],
    )
    rows = []
    for choice in choices:
        for seed in (0, 1, 2):
            net = Net(choice, seed)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            gb = torch.Generator().manual_seed(1000 + seed)
            for step in range(1, READ_AT[-1] + 1):
                b = torch.randint(0, len(y), (1024,), generator=gb)
                m, s = net(x[b])
                loss = -L.stable_logpmf_A(m, s, y[b]).mean()
                opt.zero_grad()
                loss.backward()
                if not all(
                    torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None
                ):
                    raise RuntimeError(
                        f"{choice} seed {seed} step {step}: a gradient is not finite"
                    )
                opt.step()
                if step in READ_AT:
                    with torch.no_grad():
                        mg, sg = net(torch.tensor(xg))
                        full = -L.stable_logpmf_A(*net(x), y).mean().item()
                    em, esf = ln.mean_and_sf("T", mg.numpy(), sg.numpy(), ts=(1000,))
                    for gi, gname in enumerate(cells.GROUPS):
                        k = group == gi
                        rows.append(
                            dict(
                                choice=choice,
                                seed=seed,
                                step=step,
                                cells=gname,
                                loss=full,
                                level=em[idx[k]].sum() / tm[idx[k]].sum(),
                                over1000=esf[1000][idx[k]].sum() / tsf[1000][idx[k]].sum(),
                            )
                        )
            print(choice, "seed", seed, "done; loss", round(full, 4), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    t = (
        res.groupby(["choice", "step", "cells"])
        .agg(
            level_min=("level", "min"),
            level_max=("level", "max"),
            over1000_min=("over1000", "min"),
            over1000_max=("over1000", "max"),
            loss=("loss", "mean"),
        )
        .round(3)
    )
    print(t.to_string())


if __name__ == "__main__":
    if (
        len(sys.argv) > 3
    ):  # second run, after the review: the flexible truth, the two choices in question
        main(sys.argv[1], sys.argv[2], which=sys.argv[3], choices=("m_s", "tau_s"))
    else:
        main(sys.argv[1], sys.argv[2])
