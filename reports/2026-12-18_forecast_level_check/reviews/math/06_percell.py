# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Own refit of the per-cell version (section 6, third bullet): m = a + b x, log s = c + d x, x = log(1 + mean deaths of the 12 months before).
Fit on months 133-456, check on 457-562, cell-months with deaths >= 1. Forms A (interval), B, C (point)."""

import numpy as np
from scipy import optimize, special, stats
import lib

FIT, CHECK = (133, 456), (457, 562)
GROUPS = ("10 largest", "next 90", "other active", "none recent")
MLIM = {"state-based": 35767, "non-state": 1653, "one-sided": 212017}
K = 20000
kk = np.arange(1, K + 1, dtype=float)


def sumS(m, s):  # vector m, s -> sum_{k>=1} S(k), chunked
    out = np.empty(len(m))
    for i in range(0, len(m), 200):
        mm, ss = m[i : i + 200, None], s[i : i + 200, None]
        head = stats.norm.sf((np.log(kk)[None, :] - mm) / ss).sum(1)
        mm, ss = mm[:, 0], ss[:, 0]
        SK = stats.norm.sf((np.log(K) - mm) / ss)
        with np.errstate(over="ignore"):
            I = np.exp(mm + ss**2 / 2) * stats.norm.cdf((mm + ss**2 - np.log(K)) / ss) - K * SK
        out[i : i + 200] = (
            head + I - SK / 2 + stats.norm.pdf((np.log(K) - mm) / ss) / (ss * K) / 12
        )
    return out


FORMS = {
    "A": (
        lib.lp_A_int,
        lambda m, s: sumS(m, s) / stats.norm.cdf(m / s),
        lambda t, m, s: np.exp(lib.L(t, m, s) - special.log_ndtr(m / s)),
    ),
    "B": (lib.lp_B, lambda m, s: 1 + sumS(m, s), lambda t, m, s: np.exp(lib.L(t - 1, m, s))),
    "C": (lib.lp_C_pt, lambda m, s: np.exp(m + s**2 / 2), lambda t, m, s: np.exp(lib.L(t, m, s))),
}

df = lib.load()
for tg, name in lib.TYPES:
    w = df.pivot(index="month_id", columns="priogrid_id", values=tg).fillna(0.0)
    months = w.index.to_numpy()
    W = np.floor(w.to_numpy(float))
    cs = np.cumsum(np.vstack([np.zeros((1, W.shape[1])), W]), axis=0)
    rec = []
    for t in range(FIT[0], CHECK[1] + 1):
        i = int(np.where(months == t)[0][0])
        prior = (cs[i] - cs[i - 12]) / 12.0  # mean of the 12 months before month t
        y = W[i]
        order = np.argsort(-prior, kind="stable")
        rank = np.empty(len(prior), int)
        rank[order] = np.arange(len(prior))
        g = np.where(prior <= 0, 3, np.where(rank < 10, 0, np.where(rank < 100, 1, 2)))
        k = y >= 1
        rec.append(np.column_stack([np.full(k.sum(), t), y[k], prior[k], g[k]]))
    d = np.vstack(rec)
    mo, y, prior, grp = d[:, 0], d[:, 1], d[:, 2], d[:, 3].astype(int)
    x = np.log1p(prior)
    fi, ch = mo <= FIT[1], mo >= CHECK[0]
    print(
        f"\n===== {name}: fit on {fi.sum():,} cell-months with deaths, check on {ch.sum():,}; observed check deaths by group: "
        + ", ".join(
            f"{GROUPS[g]} {y[ch & (grp == g)].sum():,.0f} in {(ch & (grp == g)).sum():,}"
            for g in range(4)
        )
    )
    for form, (lp, meanf, sf) in FORMS.items():

        def nll(p, xx=x[fi], yy=y[fi]):
            v = -lp(yy, p[0] + p[1] * xx, np.exp(p[2] + p[3] * xx)).sum()
            return v if np.isfinite(v) else 1e300

        runs = []
        for x0 in (
            [0.0, 0.8, 0.3, 0.0],
            [-2.0, 1.0, 0.8, -0.1],
            [0.5, 0.5, 0.0, 0.1],
            [-5.0, 1.5, 1.0, -0.1],
        ):
            r = optimize.minimize(
                nll,
                x0,
                method="Nelder-Mead",
                options=dict(maxiter=20000, maxfev=20000, xatol=1e-7, fatol=1e-8),
            )
            r2 = optimize.minimize(nll, r.x, method="BFGS")
            runs.append(r2 if r2.fun < r.fun else r)
        b = min(runs, key=lambda r: r.fun)
        p = b.x
        print(
            f"  Form {form}: m = {p[0]:.3f} + {p[1]:.3f} x ; log s = {p[2]:.3f} + {p[3]:.3f} x ; s at x=0: {np.exp(p[2]):.2f}, x=5: {np.exp(p[2] + 5 * p[3]):.2f}, x=8: {np.exp(p[2] + 8 * p[3]):.2f};"
            f" nll/n fit {b.fun / fi.sum():.4f}; other starts nll-best {[round(r.fun - b.fun, 3) for r in runs]}; log score per check cell-month {lp(y[ch], p[0] + p[1] * x[ch], np.exp(p[2] + p[3] * x[ch])).mean():.4f}"
        )
        xu, inv = np.unique(x[ch], return_inverse=True)
        mu_, s_ = p[0] + p[1] * xu, np.exp(p[2] + p[3] * xu)
        mean = meanf(mu_, s_)[inv]
        m_c, s_c = p[0] + p[1] * x[ch], np.exp(p[2] + p[3] * x[ch])
        yc, gc = y[ch], grp[ch]
        # per-draw chance above 1000 x largest training value
        T = 1000 * MLIM[name]
        q = np.exp(
            lib.L(T + 1 if form == "A" else T, m_c, s_c)
            - (special.log_ndtr(m_c / s_c) if form == "A" else 0.0)
        )
        for g in range(4):
            sel = gc == g
            if sel.sum() == 0:
                continue
            print(
                f"     {GROUPS[g]:13s} expected/recorded deaths = {mean[sel].sum() / yc[sel].sum():8.2f} | cell-months >=10: {sf(10, m_c[sel], s_c[sel]).sum():7.1f} (obs {(yc[sel] >= 10).sum()}), >=100: {sf(100, m_c[sel], s_c[sel]).sum():7.1f} (obs {(yc[sel] >= 100).sum()}), >=1000: {sf(1000, m_c[sel], s_c[sel]).sum():6.1f} (obs {(yc[sel] >= 1000).sum()})"
                f" | median m {np.median(m_c[sel]):6.2f}, median s {np.median(s_c[sel]):5.2f} | chance above 1000 x {MLIM[name]:,}: summed over these cell-months {q[sel].sum():.2e}, largest single {q[sel].max():.2e}"
            )
        print(
            f"     all groups: expected/recorded = {mean.sum() / yc.sum():.2f}; summed chance of a stop over the {ch.sum():,} check cell-months with deaths, one draw each: {q.sum():.3e}"
        )
