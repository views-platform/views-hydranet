# ruff: noqa: E501  (analysis script, not package code)
"""NB tail test, step 1b (PLAN.md, change 2026-12-11). Top 5% of cell-months by mu, 20 bins; per bin search a scale c on mu and theta.

Usage: python tail_test_1b.py <outdir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import betainc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tail_test import CACHE, SEEDS, TARGETS, THETAS, truth  # noqa: E402

SCALES = np.logspace(-1, 1, 21)
THRESH = (1, 10, 100, 300, 1000)
NBINS = 20


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    _, Y = truth()
    rows = []
    for seed in SEEDS:
        z = np.load(CACHE / f"nb_seed{seed}_step1.npz")
        for tg in TARGETS:
            mu, y = z[f"mu_{tg}"].ravel().astype(float), Y[tg].ravel()
            top = mu >= np.quantile(mu, 0.95)
            mu, y = mu[top], y[top]
            edges = np.quantile(mu, np.linspace(0, 1, NBINS + 1))
            b = np.clip(np.searchsorted(edges, mu, side="right") - 1, 0, NBINS - 1)
            for k in range(NBINS):
                m, yy = mu[b == k], y[b == k]
                obs = {t: int((yy >= t).sum()) for t in THRESH}
                for c in SCALES:
                    for th in THETAS:
                        p = th / (th + c * m)
                        r = dict(seed=seed, target=tg, bin=k, n=len(m), mu_lo=edges[k], mu_hi=edges[k + 1], scale=c, theta=th,
                                 exp_nonzero=float((1 - p ** th).sum()))
                        for t in THRESH:
                            r[f"exp_ge{t}"] = float(betainc(t, th, 1 - p).sum())
                            r[f"obs_ge{t}"] = obs[t]
                        rows.append(r)
            print(f"done seed {seed} {tg}", flush=True)
    g = pd.DataFrame(rows)
    g.to_csv(out / "grid_1b.csv", index=False)
    ok_nz = (g.exp_nonzero - g.obs_ge1).abs() <= 0.10 * g.obs_ge1
    ok_tail = np.ones(len(g), bool)
    for t in (100, 300, 1000):
        ok_tail &= (g[f"obs_ge{t}"] == 0) | (g[f"exp_ge{t}"] >= g[f"obs_ge{t}"])
    g["pass"] = ok_nz & ok_tail
    s = g.groupby(["seed", "target", "bin"]).agg(obs100=("obs_ge100", "first"), obs1000=("obs_ge1000", "first"), any_pass=("pass", "any")).reset_index()
    s.to_csv(out / "bins_1b.csv", index=False)
    with_events = s[s.obs100 > 0]
    print(with_events.groupby("target").any_pass.agg(["sum", "count"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
