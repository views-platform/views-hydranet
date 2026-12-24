"""What each arm costs on a forecast that is already right, so nothing should change (PLAN.md 10).

    python handicap.py

Prints the change in fair CRPS in percent, mean and standard error over 4 made-up forecasts, for
several true chances of deaths. Above 0 is a cost of the method itself.
"""

import numpy as np
from sizes import METHODS, fair_crps_of_sizes, redraw

S = 16


def run(lo, hi, seed, n=150_000):
    rng = np.random.default_rng(seed)
    p = rng.uniform(lo, hi, n) if hi > lo else np.full(n, lo)
    size = np.exp(rng.normal(1.5, 0.8, n))[:, None]
    x = np.where(
        rng.random((n, S + 1)) < p[:, None], np.ceil(size * rng.exponential(1, (n, S + 1))), 0
    )
    d, y = x[:, :S], x[:, S]
    c = lambda a: fair_crps_of_sizes(np.sort(a, 1), np.full(n, S), y).mean()
    b = c(d)
    has = (d > 0).any(1)
    L = y[(y > 0) & ~has]
    L = L if len(L) else np.array([4.0])
    pr = (y > 0) & has
    out = {"chance": c(redraw(d, p, L, rng)) / b - 1}
    for m in METHODS:
        e = METHODS[m](d[pr], y[pr], rng).correct(d)
        out["size_" + m] = c(e) / b - 1
        out["chance_size_" + m] = c(redraw(e, p, L, rng)) / b - 1
    return out


for lo, hi in [(0.05, 0.05), (0.1, 0.1), (0.25, 0.25), (0.6, 0.6), (0.2, 0.7)]:
    r = [run(lo, hi, s) for s in range(4)]
    print(
        lo,
        hi,
        {
            k: f"{100 * np.mean([q[k] for q in r]):+.1f}±{100 * np.std([q[k] for q in r]) / 2:.1f}"
            for k in r[0]
        },
    )
