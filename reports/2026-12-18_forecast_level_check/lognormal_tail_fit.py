# ruff: noqa: E501  (analysis script, read only)
"""Can a lognormal, with any parameters, describe the recorded deaths in cell-months with deaths >= 1?

Simon's question, 2026-12-18. Data: every cell-month with deaths >= 1, months 121-562, the 64,742
land_gaul cells, per violence type, pooled (no conditioning on anything).

Written before running. Prediction: the best-likelihood lognormal gives too few cell-months above
1,000 deaths for state-based and one-sided, by more than 3 times; a lognormal fitted to the tail
alone can match the tail counts within 2 times.

Fits (maximum likelihood, lognormal discretised to whole numbers: P(y) = F(y+1) - F(y), y >= 1):
  A  all cell-months with deaths >= 1
  B  only cell-months with deaths >= 10   (the lognormal is free to fit the tail alone)
  C  only cell-months with deaths >= 100
Reference: zero-truncated negative binomial, maximum likelihood, on all cell-months >= 1.
Read: expected against observed number of cell-months with deaths >= t.
"""

import sys

import numpy as np
import pandas as pd
from datafactory_query import regions
from scipy import optimize, stats

PULL = "/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-13_hydranet_695_rehearsal/leg3/forecasting_datafactory_df.parquet"
T = (1, 2, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000)


def ln_sf(x, m, s):
    return stats.norm.sf((np.log(x) - m) / s)


def fit_lognormal(vals, cnts, lo):
    """Discretised lognormal, left-truncated at lo, by maximum likelihood."""

    def nll(p):
        m, s = p[0], np.exp(p[1])
        pm = ln_sf(vals, m, s) - ln_sf(vals + 1, m, s)
        return -(
            cnts * (np.log(np.clip(pm, 1e-300, None)) - np.log(max(ln_sf(lo, m, s), 1e-300)))
        ).sum()

    best = min(
        (
            optimize.minimize(
                nll, x0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=4000)
            )
            for x0 in ([1.0, 0.0], [0.0, 0.7], [-3.0, 1.2], [-10.0, 1.8])
        ),
        key=lambda r: r.fun,
    )
    return best.x[0], float(np.exp(best.x[1])), best.fun


def fit_ztnb(vals, cnts):
    def nll(p):
        mu, th = np.exp(p)
        q = th / (th + mu)
        return -(
            cnts * (stats.nbinom.logpmf(vals, th, q) - np.log(-np.expm1(th * np.log(q))))
        ).sum()

    best = min(
        (
            optimize.minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=4000))
            for x0 in ([1.0, -1.0], [0.0, -4.0], [-3.0, -6.0])
        ),
        key=lambda r: r.fun,
    )
    return float(np.exp(best.x[0])), float(np.exp(best.x[1])), best.fun


df = pd.read_parquet(PULL).reset_index()
df = df[df.priogrid_id.isin(regions.load_region_pgids("land_gaul"))]
print(f"months {df.month_id.min()}-{df.month_id.max()}, cells {df.priogrid_id.nunique()}")
out = []
for tg, name in (
    ("lr_sb_best", "state-based"),
    ("lr_ns_best", "non-state"),
    ("lr_os_best", "one-sided"),
):
    y = df.loc[df[tg] >= 1, tg].to_numpy(float)
    frac = float((y != np.round(y)).mean())
    y = np.floor(y)
    vals, cnts = np.unique(y, return_counts=True)
    n = len(y)
    print(
        f"\n== {name}: {n:,} cell-months with deaths >= 1; not whole numbers {frac:.4f}; total deaths {y.sum():,.0f}; largest {y.max():,.0f}; deaths in cell-months >= 100: {y[y >= 100].sum() / y.sum():.0%}; >= 1000: {y[y >= 1000].sum() / y.sum():.0%}"
    )
    fits = {}
    for label, lo in (("A all >= 1", 1), ("B only >= 10", 10), ("C only >= 100", 100)):
        k = vals >= lo
        m, s, f = fit_lognormal(vals[k], cnts[k], lo)
        fits[label] = (lo, m, s, int(cnts[k].sum()))
        print(f"  lognormal {label}: m = {m:.3f}, s = {s:.3f}  (n = {cnts[k].sum():,})")
    mu, th, _ = fit_ztnb(vals, cnts)
    print(f"  truncated NB: mu = {mu:.4g}, theta = {th:.4g}")
    q = th / (th + mu)
    for t in T:
        obs = int((y >= t).sum())
        row = dict(target=name, t=t, observed=obs)
        for label, (lo, m, s, nn) in fits.items():
            row[label] = nn * ln_sf(t, m, s) / ln_sf(lo, m, s) if t >= lo else np.nan
        row["truncated NB"] = n * stats.nbinom.sf(t - 1, th, q) / -np.expm1(th * np.log(q))
        out.append(row)
    lo, m, s, nn = fits["A all >= 1"]
    mean_fit = (
        sum(v * (ln_sf(v, m, s) - ln_sf(v + 1, m, s)) for v in range(1, 2_000_000))
        / ln_sf(1, m, s)
        if s < 3
        else float("nan")
    )
    print(
        f"  mean deaths per cell-month with deaths: observed {y.mean():.2f}; lognormal A {mean_fit:.2f}"
    )
res = pd.DataFrame(out)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:,.1f}" if abs(v) < 100 else f"{v:,.0f}")
print("\nNumber of cell-months with deaths >= t: observed, and expected under each fit")
print(res.to_string(index=False))
if len(sys.argv) > 1:
    res.to_csv(sys.argv[1], index=False)
