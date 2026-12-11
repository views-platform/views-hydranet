# ruff: noqa: E501  (analysis script, not package code)
"""NB tail test, step 3 (PLAN.md): which family fits deaths given deaths > 0, out of sample.

Usage: python positive_family.py <outdir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, log_ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-07_ranker_horizon_prereg" / "scoring"))
import horizon  # noqa: E402

NGROUPS = 10
THRESH = (10, 100, 1000)
FIT = np.arange(13) % 2 == 0  # origins 1st, 3rd, ..., 13th


def log1mexp(a):  # log(1 - exp(a)), a <= 0
    return np.where(a > -0.693, np.log(-np.expm1(a)), np.log1p(-np.exp(a)))


def nb_logpmf(k, m, th):
    return gammaln(k + th) - gammaln(th) - gammaln(k + 1) + th * np.log(th / (th + m)) + k * np.log(m / (th + m))


def ztnb(y, p):
    m, th = np.exp(p)
    return nb_logpmf(y, m, th) - log1mexp(th * np.log(th / (th + m)))


def snb(y, p):
    m, th = np.exp(p)
    return nb_logpmf(y - 1, m, th)


def dln(y, p):
    m, s = p[0], np.exp(p[1])
    a, b = (np.log(y) - m) / s, (np.log(y + 1) - m) / s
    la, lb = log_ndtr(-a), log_ndtr(-b)  # log survival
    return la + log1mexp(lb - la) - log_ndtr(m / s)


def _logG(x, sig, xi, ka):
    return ka * log1mexp(-np.log1p(xi * x / sig) / xi)


def degpd(y, p):
    sig, xi, ka = np.exp(p)
    z = y - 1
    hi, lo = _logG(z + 1, sig, xi, ka), np.where(z > 0, _logG(np.maximum(z, 1e-300), sig, xi, ka), -np.inf)
    return hi + log1mexp(np.minimum(lo - hi, -1e-15))


def ztnb_sf(t, p):  # P(Y >= t | Y > 0)
    m, th = np.exp(p)
    k = np.arange(t)
    c = np.exp(nb_logpmf(k, m, th)).sum()
    return max(1 - c, 0) / (1 - np.exp(th * np.log(th / (th + m))))


def snb_sf(t, p):
    m, th = np.exp(p)
    return max(1 - np.exp(nb_logpmf(np.arange(t - 1), m, th)).sum(), 0)


def dln_sf(t, p):
    m, s = p[0], np.exp(p[1])
    return np.exp(log_ndtr(-(np.log(t) - m) / s) - log_ndtr(m / s))


def degpd_sf(t, p):
    sig, xi, ka = np.exp(p)
    return -np.expm1(_logG(t - 1, sig, xi, ka))


FAM = {"ztnb": (ztnb, ztnb_sf), "snb": (snb, snb_sf), "dlnorm": (dln, dln_sf), "degpd": (degpd, degpd_sf)}


def starts(name, y):
    lm, lv = np.log(y.mean()), np.log(y.var() + 1)
    th0 = [np.log(0.3), np.log(1.0), np.log(3.0)]
    if name in ("ztnb", "snb"):
        return [np.array([lm if name == "ztnb" else np.log(max(y.mean() - 1, 0.05)), t]) for t in th0]
    if name == "dlnorm":
        ly = np.log(y)
        return [np.array([ly.mean() - 0.5, np.log(ly.std() + 0.3)]), np.array([0.0, 0.0])]
    return [np.array([np.log(max(np.median(y) - 1, 0.5)), np.log(x), np.log(k)]) for x in (0.3, 0.8) for k in (0.5, 1.0)]


def fit(name, y):
    u, w = np.unique(y, return_counts=True)
    f = FAM[name][0]

    def nll(p):
        v = f(u, p)
        return 1e12 if not np.all(np.isfinite(v)) else -(w * v).sum()

    best = None
    for s0 in starts(name, y):
        r = minimize(nll, s0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-8))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def load():
    cells = horizon.cell_ids()
    truth = horizon.load_truth(cells)
    import nb_horizon
    fc = nb_horizon.nb_forecasts(cells)
    out = {}
    for seed in horizon.SEED.values():
        for tg in horizon.TARGETS:
            for k in horizon.STEPS:
                Y = np.stack([truth[tg].loc[f + k - 1].to_numpy(float) for f in horizon.FIRST])
                out[(seed, tg, k)] = (fc[("nb_body", seed, tg, k)], Y)
    return out


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rows, tail = [], []
    for (seed, tg, k), (mu, Y) in load().items():
        o = np.broadcast_to(np.arange(13)[:, None], Y.shape)
        pos = Y > 0
        m, y, fitm = mu[pos], np.rint(Y[pos]), FIT[o[pos]]
        assert (y >= 1).all()
        edges = np.quantile(np.log(m), np.linspace(0, 1, NGROUPS + 1))
        g = np.clip(np.searchsorted(edges, np.log(m), side="right") - 1, 0, NGROUPS - 1)
        for gi in range(NGROUPS):
            tr, te = y[(g == gi) & fitm], y[(g == gi) & ~fitm]
            for name, (f, sf) in FAM.items():
                p = fit(name, tr)
                rows.append(dict(seed=seed, target=tg, step=k, group=gi, family=name, n_fit=len(tr), n_test=len(te),
                                 logscore_sum=float(f(te, p).sum()), params=" ".join(f"{v:.4g}" for v in p)))
                for t in THRESH:
                    tail.append(dict(seed=seed, target=tg, step=k, group=gi, family=name, t=t,
                                     expected=len(te) * float(sf(t, p)), observed=int((te >= t).sum())))
        print(f"done seed {seed} {tg} step {k}", flush=True)
    r, t = pd.DataFrame(rows), pd.DataFrame(tail)
    r.to_csv(out / "logscore_groups.csv", index=False)
    t.to_csv(out / "tail_groups.csv", index=False)
    s = r.groupby(["target", "step", "seed", "family"])[["logscore_sum", "n_test"]].sum()
    s["ls"] = s.logscore_sum / s.n_test
    ls = s.ls.unstack("family")
    d = ls.sub(ls["snb"], axis=0)
    summ = d.groupby(["target", "step"]).agg(["mean", "min", "max"]).round(4)
    print("held-out mean log score, family minus shifted NB (positive = better than shifted NB):")
    print(summ.to_string())
    ls.groupby(["target", "step"]).mean().round(4).to_csv(out / "logscore_mean.csv")
    summ.to_csv(out / "logscore_vs_snb.csv")
    tt = t.groupby(["target", "step", "family", "t"])[["expected", "observed"]].sum()
    tt["exp_over_obs"] = tt.expected / tt.observed
    tt.round(2).to_csv(out / "tail_summary.csv")
    print(tt.round(2).unstack("family")["exp_over_obs"].to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
