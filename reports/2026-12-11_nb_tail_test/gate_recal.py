# ruff: noqa: E501  (analysis script, not package code)
"""NB tail test, step 4 (PLAN.md): Platt recalibration of the NB models' gate, overall and per state.

Usage: python gate_recal.py <outdir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HZ = Path(__file__).resolve().parents[1] / "2026-12-07_ranker_horizon_prereg" / "scoring"
sys.path.insert(0, str(HZ))
import horizon  # noqa: E402
from battery_lib import ap_star  # noqa: E402  (on the path via horizon)

FIT = np.arange(13) % 2 == 0
EPS = 1e-6
CACHE = Path("/tmp/claude-1000/-home-simon-Documents-scripts-views-platform-views-hydranet/1aa67234-87c0-4cb7-8a95-e7bdf2827ad4/scratchpad/gate_cache.npz")


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def platt(x, y):
    def nll(ab):
        z = ab[0] + ab[1] * x
        return np.sum(np.logaddexp(0, z) - y * z)

    def grad(ab):
        r = 1 / (1 + np.exp(-(ab[0] + ab[1] * x))) - y
        return np.array([r.sum(), (r * x).sum()])

    return minimize(nll, np.array([0.0, 1.0]), jac=grad, method="L-BFGS-B").x


def apply(ab, x):
    return 1 / (1 + np.exp(-(ab[0] + ab[1] * x)))


def scores(p, y):
    q = np.clip(p, EPS, 1 - EPS)
    return -np.mean(y * np.log(q) + (1 - y) * np.log1p(-q)), np.mean((p - y) ** 2)


def load():
    if CACHE.exists():
        z = np.load(CACHE)
        return {tuple(k.split("|")): z[k] for k in z.files}
    cells = horizon.cell_ids()
    truth = horizon.load_truth(cells)
    import nb_horizon
    fc = nb_horizon.nb_forecasts(cells)
    d = {}
    for tg in horizon.TARGETS:
        w = truth[tg]
        for k in horizon.STEPS:
            d[(tg, str(k), "y")] = np.stack([(w.loc[f + k - 1].to_numpy(float) > 0) for f in horizon.FIRST]).astype(float)
            d[(tg, str(k), "active")] = np.stack([(w.loc[f - 12:f - 1].to_numpy(float) > 0).any(axis=0) for f in horizon.FIRST])
            for seed in horizon.SEED.values():
                d[(tg, str(k), str(seed))] = fc[("nb_gate", seed, tg, k)]
    np.savez(CACHE, **{"|".join(k): v for k, v in d.items()})
    return d


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    d = load()
    rows = []
    for tg in horizon.TARGETS:
        for k in map(str, horizon.STEPS):
            Y, A = d[(tg, k, "y")], d[(tg, k, "active")]
            for seed in map(str, horizon.SEED.values()):
                G = d[(tg, k, seed)]
                X = logit(G)
                fx, fy, fa = X[FIT].ravel(), Y[FIT].ravel(), A[FIT].ravel()
                ab_all = platt(fx, fy)
                ab_st = {s: platt(fx[fa == s], fy[fa == s]) for s in (True, False)}
                Pt = {"raw": G[~FIT], "platt": apply(ab_all, X[~FIT]),
                      "platt_state": np.where(A[~FIT], apply(ab_st[True], X[~FIT]), apply(ab_st[False], X[~FIT]))}
                yt, at = Y[~FIT], A[~FIT]
                for v, P in Pt.items():
                    ls, br = scores(P.ravel(), yt.ravel())
                    ap = np.mean([ap_star(yt[i], P[i], 1) for i in range(len(yt))])
                    r = dict(target=tg, step=int(k), seed=int(seed), version=v, logscore=ls, brier=br, AP=ap)
                    for s, nm in ((True, "active"), (False, "quiet")):
                        r[f"ratio_{nm}"] = P[at == s].sum() / yt[at == s].sum()
                    rows.append(r)
                print(f"done {tg} {k} {seed}: platt {np.round(ab_all, 2)} active {np.round(ab_st[True], 2)} quiet {np.round(ab_st[False], 2)}", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(out / "gate_recal.csv", index=False)
    m = r.groupby(["target", "step", "version"])[["logscore", "brier", "AP", "ratio_active", "ratio_quiet"]].mean()
    print(m.round(4).to_string())
    p = r.pivot_table(index=["target", "step", "seed"], columns="version", values="logscore")
    gain = pd.DataFrame({"state_vs_raw": p.raw - p.platt_state, "state_vs_platt": p.platt - p.platt_state})
    print("log-score gain (positive = better), mean / min / max over seeds:")
    print(gain.groupby(["target", "step"]).agg(["mean", "min", "max"]).round(5).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
