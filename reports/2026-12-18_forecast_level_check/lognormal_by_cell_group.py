# ruff: noqa: E501  (analysis script, read only)
""" "How many deaths, given at least one": a lognormal whose centre follows the cell's recent level.

Simon said yes to this test on 2026-12-18. No model of ours is involved: only recorded deaths.

Data: cell-months with deaths >= 1, the 64,742 land_gaul cells, per violence type.
Recent level of a cell in month t: x = log(1 + mean deaths in months t-12 .. t-1). Known at t.
Fit on months 133-456 (the calibration training months that have 12 months before them).
Check on months 457-562, which the fit never saw.

Size models, each with 4 numbers, fitted by maximum likelihood:
  lognormal   whole-number lognormal on y >= 1, centre m = a + b x, log spread = c + d x
  NB          zero-truncated negative binomial, log mean = a + b x, log theta = c + d x  (reference)
Third reference, no fitting: "same as recent level", i.e. the prior 12-month mean itself.

Cell groups, set each month from the prior 12-month mean: the 10 largest, the next 90, other cells
with any death in those 12 months, cells with none.

Read, on the check months, per group, over the cell-months that DID have deaths (so the question
"whether" is taken as answered correctly; only "how many" is tested):
  total deaths: expected / observed
  number of cell-months with deaths >= 10, >= 100, >= 1000: expected against observed

Session's choices, not Simon's: the 12-month mean as "recent level"; the split 133-456 / 457-562;
the spread also depending on x; the NB and the "same as recent level" references.

Prediction, written before running: both fitted models get the total within 0.5 to 2 times in the
10 largest cells; the lognormal matches the counts >= 100 within 1.5 times in every group with at
least 20 such cell-months; the NB gives too few cell-months >= 1000.
"""

import sys

import numpy as np
import pandas as pd
from datafactory_query import regions
from scipy import optimize, special, stats

PULL = "/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-13_hydranet_695_rehearsal/leg3/forecasting_datafactory_df.parquet"
FIT, CHECK = (133, 456), (457, 562)
GROUPS = ("10 largest", "next 90", "other active", "none recent")
K = 20_000  # exact sum up to K, closed-form tail above


def ln_logsf(z, m, s):
    return stats.norm.logsf((np.log(z) - m) / s)


def ln_nll(p, x, y):
    m, s = p[0] + p[1] * x, np.exp(p[2] + p[3] * x)
    a, b = (np.log(y) - m) / s, (np.log(y + 1) - m) / s
    logpm = stats.norm.logsf(a) + np.log1p(
        -np.exp(np.clip(stats.norm.logsf(b) - stats.norm.logsf(a), None, -1e-12))
    )
    return -(logpm - stats.norm.logsf(-m / s)).sum()


def ln_mean_and_sf(p, xg, ts):
    """E[Y | Y >= 1] and P(Y >= t | Y >= 1) for each x on the grid xg."""
    m, s = p[0] + p[1] * xg, np.exp(p[2] + p[3] * xg)
    k = np.arange(1, K + 1, dtype=float)[None, :]
    sf1 = stats.norm.sf(-m / s)
    head = stats.norm.sf((np.log(k) - m[:, None]) / s[:, None]).sum(1)
    tail = np.exp(m + s**2 / 2) * stats.norm.cdf((m + s**2 - np.log(K)) / s) - K * stats.norm.sf(
        (np.log(K) - m) / s
    )
    mean = (head + tail) / sf1
    sf = {t: stats.norm.sf((np.log(t) - m) / s) / sf1 for t in ts}
    return mean, sf


def nb_parts(p, x):
    mu, th = np.exp(p[0] + p[1] * x), np.exp(np.clip(p[2] + p[3] * x, -30, 30))
    q = th / (th + mu)
    return mu, th, q, -np.expm1(th * np.log(q))  # last: 1 - P(0)


def nb_nll(p, x, y):
    mu, th, q, pos = nb_parts(p, x)
    logpmf = (
        special.gammaln(y + th)
        - special.gammaln(th)
        - special.gammaln(y + 1)
        + th * np.log(q)
        + y * np.log1p(-q)
    )
    return -(logpmf - np.log(pos)).sum()


def best(fun, starts, args):
    runs = [
        optimize.minimize(
            fun,
            x0,
            args=args,
            method="Nelder-Mead",
            options=dict(maxiter=6000, xatol=1e-5, fatol=1e-5),
        )
        for x0 in starts
    ]
    return min(runs, key=lambda r: r.fun)


df = pd.read_parquet(PULL).reset_index()
df = df[df.priogrid_id.isin(regions.load_region_pgids("land_gaul"))]
rows = []
for tg, name in (
    ("lr_sb_best", "state-based"),
    ("lr_ns_best", "non-state"),
    ("lr_os_best", "one-sided"),
):
    w = df.pivot(index="month_id", columns="priogrid_id", values=tg).fillna(0.0)
    prior = w.rolling(12).mean().shift(1)
    recs = []
    for t in range(FIT[0], CHECK[1] + 1):
        y, pr = w.loc[t].to_numpy(float), prior.loc[t].to_numpy(float)
        rank = (-pr).argsort().argsort()
        g = np.where(pr <= 0, 3, np.where(rank < 10, 0, np.where(rank < 100, 1, 2)))
        k = y >= 1
        recs.append(pd.DataFrame(dict(month=t, y=np.floor(y[k]), prior=pr[k], group=g[k])))
    d = pd.concat(recs, ignore_index=True)
    d["x"] = np.log1p(d.prior)
    fit, chk = d[d.month <= FIT[1]], d[d.month >= CHECK[0]]
    xf, yf = fit.x.to_numpy(), fit.y.to_numpy()
    ln = best(
        ln_nll, ([0.0, 0.8, 0.3, 0.0], [-2.0, 1.0, 0.8, -0.1], [0.5, 0.5, 0.0, 0.1]), (xf, yf)
    )
    nb = best(
        nb_nll, ([0.0, 0.8, -2.0, 0.0], [-3.0, 1.0, -4.0, 0.3], [1.0, 0.5, 0.0, 0.0]), (xf, yf)
    )
    n_test = len(chk)
    ln_ll = -ln_nll(ln.x, chk.x.to_numpy(), chk.y.to_numpy()) / n_test
    nb_ll = -nb_nll(nb.x, chk.x.to_numpy(), chk.y.to_numpy()) / n_test
    print(f"\n== {name}: fit on {len(fit):,} cell-months with deaths, check on {n_test:,}")
    print(
        f"   lognormal: centre = {ln.x[0]:.3f} + {ln.x[1]:.3f} x ; log spread = {ln.x[2]:.3f} + {ln.x[3]:.3f} x   (spread at x=0: {np.exp(ln.x[2]):.2f}; at x=5: {np.exp(ln.x[2] + 5 * ln.x[3]):.2f})"
    )
    print(
        f"   NB:        log mean = {nb.x[0]:.3f} + {nb.x[1]:.3f} x ; log theta = {nb.x[2]:.3f} + {nb.x[3]:.3f} x"
    )
    print(
        f"   log score per cell-month on the check months: lognormal {ln_ll:.4f} ; NB {nb_ll:.4f} ; difference {ln_ll - nb_ll:+.4f}"
    )
    ts = (10, 100, 1000)
    xg = np.unique(np.round(chk.x.to_numpy(), 2))
    lmean, lsf = ln_mean_and_sf(ln.x, xg, ts)
    idx = np.searchsorted(xg, np.round(chk.x.to_numpy(), 2))
    mu, th, q, pos = nb_parts(nb.x, chk.x.to_numpy())
    chk = chk.assign(
        ln_mean=lmean[idx],
        nb_mean=mu / pos,
        **{f"ln_{t}": lsf[t][idx] for t in ts},
        **{f"nb_{t}": stats.nbinom.sf(t - 1, th, q) / pos for t in ts},
    )
    for gi, gname in enumerate(GROUPS):
        c = chk[chk.group == gi]
        row = dict(
            type=name,
            cells=gname,
            cell_months=len(c),
            deaths=c.y.sum(),
            ln_total=c.ln_mean.sum() / c.y.sum(),
            nb_total=c.nb_mean.sum() / c.y.sum(),
            same_as_recent=c.prior.sum() / c.y.sum(),
        )
        for t in ts:
            row[f"obs>={t}"] = int((c.y >= t).sum())
            row[f"ln>={t}"] = c[f"ln_{t}"].sum()
            row[f"nb>={t}"] = c[f"nb_{t}"].sum()
        rows.append(row)
res = pd.DataFrame(rows)
pd.set_option("display.width", 260)
pd.set_option("display.float_format", lambda v: f"{v:,.2f}" if abs(v) < 10 else f"{v:,.0f}")
print("\nCheck months 457-562, cell-months with deaths. Totals are expected / observed.")
print(res.to_string(index=False))
if len(sys.argv) > 1:
    res.to_csv(sys.argv[1], index=False)
