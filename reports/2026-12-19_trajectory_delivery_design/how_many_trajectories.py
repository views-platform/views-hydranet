# ruff: noqa
"""Story #786: how many trajectories does the evaluation need? Made-up data with a known answer.

A made-up world of 1,000 cells in three groups, 13 months. A cell-month has deaths with
probability p; the number is a lognormal rounded up. Three made-up forecasts, each delivered as S
draws per cell-month:
  right    the true distribution;
  tenth    the true distribution, but in the 10 largest cells the size is a tenth (the fault of #722);
  narrow   the right median, but 0.6 of the spread on the log scale, in every group.
Each measure is computed 300 times with fresh truth and fresh draws. Reported: the middle 90% of
the measure for each forecast, and how often the measure puts `right` ahead of the faulty one.
All numbers of the made-up world are invented for this check; none is a result about real data.
"""

import numpy as np

GROUPS = {
    "10 largest": (10, 0.90, 4.6, 1.5),
    "next 90": (90, 0.60, 2.5, 1.4),
    "other 900": (900, 0.08, 0.7, 1.1),
}
MONTHS, REPS = 13, 200
rng = np.random.default_rng(20261219)


def world(n, p, mu, s, size_factor=1.0, spread=1.0, draws=None):
    shape = (MONTHS, n) if draws is None else (MONTHS, n, draws)
    z = np.ceil(np.exp(mu + np.log(size_factor) + s * spread * rng.standard_normal(shape)))
    return z * (rng.random(shape) < p)


def crps_fair(x, y):
    """Fair CRPS estimate from S draws x[..., S] for truth y[...] (unbiased in S)."""
    S = x.shape[-1]
    xs = np.sort(x, axis=-1)
    w = 2 * np.arange(1, S + 1) - S - 1
    spread = (xs * w).sum(-1) / (
        S * (S - 1)
    )  # = sum_{i<j}|xi-xj| / (S(S-1)) * ... (half mean abs diff)
    return np.abs(x - y[..., None]).mean(-1) - spread


FORECASTS = {
    "right": {},
    "tenth": {"10 largest": dict(size_factor=0.1)},
    "narrow": {g: dict(spread=0.6) for g in GROUPS},
}
rows = []
for S in (4, 16, 64, 256):
    res = {
        (f, g, m): []
        for f in FORECASTS
        for g in GROUPS
        for m in ("level", "above", "crps", "size")
    }
    for _ in range(REPS):
        for g, (n, p, mu, s) in GROUPS.items():
            y = world(n, p, mu, s)
            for f, changes in FORECASTS.items():
                x = world(n, p, mu, s, draws=S, **changes.get(g, {}))
                res[(f, g, "level")].append(x.mean(-1).sum() / y.sum())
                pos = y > 0
                # Rank of the recorded value among the S draws, over ALL cell-months, ties broken
                # at random: under a right forecast every rank 0..S has chance 1/(S+1).
                lt, eq = (x < y[..., None]).sum(-1), (x == y[..., None]).sum(-1)
                rank = lt + np.floor(rng.random(y.shape) * (eq + 1))
                res[(f, g, "above")].append((rank == S).mean() * (S + 1))
                # Version 1 of the score: all draws, scored only where deaths were recorded.
                res[(f, g, "crps")].append(crps_fair(np.log1p(x), np.log1p(y))[pos].mean())
                # Version 2: the size alone. Draws above zero against recorded values above zero,
                # pooled over the group (the made-up cells of a group share one distribution).
                xp, yp = np.log(x[x > 0]), np.log(y[pos])
                xp = rng.choice(xp, size=min(xp.size, 1000), replace=False)
                a = np.abs(xp[None, :] - yp[:, None]).mean()
                b = np.abs(xp[None, :] - xp[:, None]).sum() / (xp.size * (xp.size - 1))
                res[(f, g, "size")].append(a - 0.5 * b)
    for g in GROUPS:
        for m, label in (
            ("level", "forecast total / recorded total"),
            ("above", "recorded above every draw, times S+1 (1 if right)"),
            ("crps", "score, all draws, on cells with deaths (lower=better)"),
            ("size", "score of the size alone, draws>0 vs recorded>0"),
        ):
            r = np.array(res[("right", g, m)])
            line = f"S={S:3d} | {g:10s} | {label:52s} | right {np.percentile(r, 5):6.2f}..{np.percentile(r, 95):6.2f}"
            for f in ("tenth", "narrow"):
                if f == "tenth" and g != "10 largest":
                    continue
                v = np.array(res[(f, g, m)])
                if m in ("crps", "size"):
                    won = (r < v).mean()
                elif m == "level":
                    won = (np.abs(np.log(r)) < np.abs(np.log(v))).mean()
                else:
                    won = (
                        np.abs(np.log(np.maximum(r, 1e-9))) < np.abs(np.log(np.maximum(v, 1e-9)))
                    ).mean()
                line += f" | {f} {np.percentile(v, 5):6.2f}..{np.percentile(v, 95):6.2f} (right ahead in {100 * won:3.0f}%)"
            print(line)
    print()
