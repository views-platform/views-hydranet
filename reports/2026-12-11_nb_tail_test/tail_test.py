# ruff: noqa: E501  (analysis script, not package code)
"""NB tail test, step 1 (PLAN.md): with the model's mu fixed, can any dispersion theta produce the observed large events?

NB(mu, theta) as in views_hydranet/distributions/nb_core.py: total_count = theta, success prob p = theta/(theta+mu),
E[Y] = mu, Var = mu + mu^2/theta. Then
  P(Y = 0)  = p^theta
  P(Y >= t) = betainc(t, theta, 1 - p)            (t >= 1)
  log P(y)  = lgamma(y+theta) - lgamma(theta) - lgamma(y+1) + theta log p + y log(1-p)

Writes grid.csv: one row per seed, target, mu-bin, theta, with the log-likelihood, expected and observed zeros, and
expected and observed counts of cell-months with deaths >= t.

Usage: python tail_test.py <outdir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import betainc, gammaln

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "2026-12-06_nb_arm_prereg" / "scoring" / "cache"
B = Path("/home/simon/Documents/scripts/views_platform/pod_deliverables/ranking_realrun_729")
MONTHS = list(range(457, 470))
TARGETS = ("sb", "ns", "os")
SEEDS = (42, 43, 44, 45, 46)
THETAS = np.logspace(-4, 4, 41)
THRESH = (1, 3, 10, 30, 100, 300, 1000)
NBINS = 20


def truth():
    t = pd.read_parquet(B / "calm" / "calm_counter" / "step1" / "step1_truth.parquet")
    cells = np.sort(t.priogrid_id.unique())
    return cells, {tg: t.pivot(index="month_id", columns="priogrid_id", values=f"lr_{tg}_best").loc[MONTHS, cells].to_numpy(float) for tg in TARGETS}


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    cells, Y = truth()
    rows = []
    for seed in SEEDS:
        z = np.load(CACHE / f"nb_seed{seed}_step1.npz")
        for tg in TARGETS:
            mu = z[f"mu_{tg}"].ravel().astype(float)
            y = Y[tg].ravel()
            assert mu.shape == y.shape and np.isfinite(mu).all() and (mu > 0).all()
            edges = np.quantile(np.log(mu), np.linspace(0, 1, NBINS + 1))
            b = np.clip(np.searchsorted(edges, np.log(mu), side="right") - 1, 0, NBINS - 1)
            for k in range(NBINS):
                m, yy = mu[b == k], y[b == k]
                obs0 = int((yy == 0).sum())
                obs = {t: int((yy >= t).sum()) for t in THRESH}
                for th in THETAS:
                    p = th / (th + m)
                    ll = float((gammaln(yy + th) - gammaln(th) - gammaln(yy + 1) + th * np.log(p) + yy * np.log1p(-p)).sum())
                    r = dict(seed=seed, target=tg, bin=k, mu_lo=float(np.exp(edges[k])), mu_hi=float(np.exp(edges[k + 1])),
                             n=int(len(m)), mu_mean=float(m.mean()), y_max=float(yy.max()), theta=float(th), loglik=ll,
                             exp_zero=float((p ** th).sum()), obs_zero=obs0)
                    for t in THRESH:
                        r[f"exp_ge{t}"] = float(betainc(t, th, 1 - p).sum())
                        r[f"obs_ge{t}"] = obs[t]
                    rows.append(r)
            print(f"done seed {seed} {tg}", flush=True)
    pd.DataFrame(rows).to_csv(out / "grid.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
