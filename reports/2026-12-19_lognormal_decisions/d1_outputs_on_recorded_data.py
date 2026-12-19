# ruff: noqa: E501  (analysis script, read only)
"""Story #801, decision 1: which numbers the network outputs for the lognormal cut at 1 (Body T).

Question this script can answer: when the numbers BEFORE the activation are a straight line in the
cell's recent level x (a stand-in for "what a head can express without effort"), which choice of
outputs can express the recorded sizes, in the largest cells too?

Every choice has softplus on every output (ADR-079 Rule 1) except the reference, which is the fit of
2026-12-18 (m a straight line, log s a straight line).

  reference   m = a + b x            log s = c + d x
  tau_s       tau = sp(a + b x)      s = sp(c + d x)          option 1 of the math page
  tau_c       tau = sp(a + b x)      1/s^2 = sp(c + d x)      option 1, second form
  alpha_c     -m/s^2 = sp(a + b x)   1/s^2 = sp(c + d x)      option 2
  tau_one_s   tau = sp(a + b x)      s = sp(c), one number    option 3
  P_m_s       Body P: m = a + b x    s = sp(c + d x)          the plain lognormal, for comparison
tau = E[ln Z | Z >= 1] = m + s * lam(m/s).

Fit on months 133-456, read on months 457-562 (never seen by the fit), cell-months with deaths.
Read: expected / recorded deaths by cell group; cell-months >= 100 and >= 1000; log score.

Prediction, written before running: alpha_c cannot follow the 10 largest cells (its m cannot be
above 0) and gives well under half of their recorded deaths; tau_s and tau_c are within 10% of the
reference in every group with at least 500 cell-months; tau_one_s is more than 20% off in the 10
largest cells.

Second run, after the first: the straight line is replaced by a broken line through 7 knots in x
(14 numbers), so that every choice that can express the same distributions gets the same room.
The first run mixed two things: the choice of outputs, and how straight each output is in x.

Usage: python d1_outputs_on_recorded_data.py <cells.npz> [out.csv] [flexible]
"""

import sys

import cells
import lognormal_np as ln
import numpy as np
import pandas as pd
from scipy import optimize

sp = ln.softplus


KNOTS = np.array([0.0, 1.0, 2.0, 3.5, 5.0, 6.5, 8.5])


def curve(v, x):
    """A straight line (2 numbers) or a broken line through the knots (7 numbers), in x."""
    return v[0] + v[1] * x if len(v) == 2 else np.interp(x, KNOTS, v)


def to_ms(kind, p, x):
    h = len(p) // 2 if kind != "tau_one_s" else len(p) - 1
    lin1, lin2 = curve(p[:h], x), (curve(p[h:], x) if kind != "tau_one_s" else p[-1])
    if kind == "reference":
        return lin1, np.exp(lin2)
    if kind == "P_m_s":
        return lin1, sp(lin2)
    if kind == "alpha_c":
        c = sp(lin2)
        return -sp(lin1) / c, c**-0.5
    tau = sp(lin1)
    s = (
        sp(lin2)
        if kind == "tau_s"
        else sp(lin2) ** -0.5
        if kind == "tau_c"
        else np.full_like(x, sp(lin2))
    )
    return s * ln.a_from_ratio(tau / s), s


def nll(p, kind, x, y, w):
    m, s = to_ms(kind, p, x)
    lp = ln.log_interval_P(y, m, s) if kind == "P_m_s" else ln.log_interval_T(y, m, s)
    v = -(w * lp).sum()
    return v if np.isfinite(v) else 1e18


STARTS = {
    "reference": ([0.0, 0.8, 0.3, 0.0], [-2.0, 1.0, 0.8, -0.1]),
    "P_m_s": ([0.0, 0.8, 1.0, 0.0], [0.5, 0.5, 1.5, 0.0]),
    "tau_s": ([0.0, 0.8, 1.0, 0.0], [-1.0, 1.0, 1.5, -0.1]),
    "tau_c": ([0.0, 0.8, 0.0, 0.0], [-1.0, 1.0, -0.5, 0.1]),
    "alpha_c": ([0.0, -0.3, 0.0, 0.0], [1.0, -0.5, -0.5, 0.1], [-2.0, 0.0, -1.0, 0.0]),
    "tau_one_s": ([0.0, 0.8, 1.0], [-1.0, 1.0, 1.5]),
}


def compress(d):
    """Unique (x rounded to 2 decimals, y) pairs with their counts: same likelihood, fewer rows."""
    g = d.assign(xr=d.x.round(2)).groupby(["xr", "y"]).size().reset_index(name="n")
    return g.xr.to_numpy(), g.y.to_numpy(), g.n.to_numpy(float)


def main(cache, out=None, flexible=False):
    data = cells.load(cache)
    rows = []
    for name, d in data.items():
        fit, chk = d[d.month <= cells.FIT[1]], d[d.month >= cells.CHECK[0]]
        xf, yf, wf = compress(fit)
        xc, yc, wc = compress(chk)
        print(f"\n== {name}: fit on {len(fit):,} cell-months with deaths, read on {len(chk):,}")
        for kind, starts in STARTS.items():
            runs = [
                optimize.minimize(
                    nll,
                    x0,
                    args=(kind, xf, yf, wf),
                    method="Nelder-Mead",
                    options=dict(maxiter=4000, xatol=1e-6, fatol=1e-6),
                )
                for x0 in starts
            ]
            r = min(runs, key=lambda q: q.fun)
            if (
                flexible
            ):  # start the broken line on the best straight line, then let every knot move
                x0 = np.concatenate(
                    [
                        r.x[0] + r.x[1] * KNOTS,
                        (r.x[2] + r.x[3] * KNOTS) if kind != "tau_one_s" else r.x[2:3],
                    ]
                )
                runs = [
                    optimize.minimize(
                        nll,
                        x0,
                        args=(kind, xf, yf, wf),
                        method="L-BFGS-B",
                        options=dict(maxiter=600, maxfun=60000),
                    )
                ]
                r = runs[0]
            body = "P" if kind == "P_m_s" else "T"
            score = -nll(r.x, kind, xc, yc, wc) / len(chk)
            xg = np.unique(chk.x.round(2).to_numpy())
            m, s = to_ms(kind, r.x, xg)
            mean, sf = ln.mean_and_sf(body, m, s)
            idx = np.searchsorted(xg, chk.x.round(2).to_numpy())
            print(
                f"   {kind:10s} numbers {np.round(r.x, 2).tolist()} | fit nll per cell-month {r.fun / len(fit):.4f} (other starts {[round(q.fun / len(fit), 4) for q in runs]}) | log score on the read months {score:.4f}"
            )
            for gi, gname in enumerate(cells.GROUPS):
                k = (chk.group == gi).to_numpy()
                c = chk[k]
                mg, sg = m[idx[k]], s[idx[k]]
                tau = mg + sg * ln.lam(mg / sg)
                rows.append(
                    dict(
                        kind=name,
                        outputs=kind,
                        cells=gname,
                        cell_months=len(c),
                        recorded=c.y.sum(),
                        ratio=mean[idx[k]].sum() / c.y.sum(),
                        obs100=int((c.y >= 100).sum()),
                        exp100=sf[100][idx[k]].sum(),
                        obs1000=int((c.y >= 1000).sum()),
                        exp1000=sf[1000][idx[k]].sum(),
                        med_m=np.median(mg),
                        med_s=np.median(sg),
                        med_tau=np.median(tau),
                        med_alpha=np.median(-mg / sg**2),
                        score=score,
                    )
                )
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print("\nRead months 457-562, cell-months with deaths. ratio = expected / recorded deaths.")
    print(res.drop(columns=["score"]).to_string(index=False))
    if out:
        res.to_csv(out, index=False)


if __name__ == "__main__":
    main(
        sys.argv[1],
        sys.argv[2] if len(sys.argv) > 2 else None,
        flexible=len(sys.argv) > 3 and sys.argv[3] == "flexible",
    )
