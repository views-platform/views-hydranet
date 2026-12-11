# ruff: noqa: E501  (analysis script, not package code)
"""NB tail test, step 2 (PLAN.md, change 2026-12-11): the model's own tail, from the 16 delivered step-1 draws.

Usage: python step2_draws.py <outdir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tail_test import CACHE, MONTHS, SEEDS, TARGETS, THETAS, truth  # noqa: E402

NB = Path("/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-06_nb_realrun")
NAME = {42: "calm", 43: "keen", 44: "mellow", 45: "nimble", 46: "quiet"}
THRESH = (1, 10, 100, 300, 1000)
NBINS = 20


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    cells, Y = truth()
    rows = []
    for seed in SEEDS:
        z = np.load(CACHE / f"nb_seed{seed}_step1.npz")
        p = pd.read_parquet(NB / NAME[seed] / f"{NAME[seed]}_sampler" / "step1" / "step1_predictions.parquet")
        dcols = [f"draw_{i:02d}" for i in range(16)]
        for tg in TARGETS:
            q = p[p.target == f"lr_{tg}_best"].set_index(["month_id", "priogrid_id"])[dcols]
            D = q.reindex(pd.MultiIndex.from_product([MONTHS, cells])).to_numpy(float)  # (13*ncell, 16), month-major like ravel()
            assert np.isfinite(D).all()
            mu, g, y = z[f"mu_{tg}"].ravel().astype(float), z[f"gate_{tg}"].ravel().astype(float), Y[tg].ravel()
            top = mu >= np.quantile(mu, 0.95)
            mu, g, y, D = mu[top], g[top], y[top], D[top]
            edges = np.quantile(mu, np.linspace(0, 1, NBINS + 1))
            b = np.clip(np.searchsorted(edges, mu, side="right") - 1, 0, NBINS - 1)
            for k in range(NBINS):
                s = b == k
                m, gg, yy, dd = mu[s], g[s], y[s], D[s]
                r = dict(seed=seed, target=tg, bin=k, n=int(s.sum()), mu_lo=edges[k], mu_hi=edges[k + 1])
                for t in THRESH:
                    r[f"obs_ge{t}"] = int((yy >= t).sum())
                    r[f"fc_ge{t}"] = float((dd >= t).sum() / 16)
                mm, gb, yd = np.repeat(m, 16), np.repeat(gg, 16), dd.ravel()
                best, best_th = -np.inf, np.nan
                for th in THETAS:
                    pp = th / (th + mm)
                    lnb = gammaln(yd + th) - gammaln(th) - gammaln(yd + 1) + th * np.log(pp) + yd * np.log1p(-pp)
                    ll = np.where(yd == 0, np.log(np.clip(1 - gb + gb * pp ** th, 1e-300, None)), np.log(np.clip(gb, 1e-300, None)) + lnb).sum()
                    if ll > best:
                        best, best_th = ll, th
                r["theta_from_draws"] = float(best_th)
                rows.append(r)
            print(f"done seed {seed} {tg}", flush=True)
    pd.DataFrame(rows).to_csv(out / "step2_bins.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
