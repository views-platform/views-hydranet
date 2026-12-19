# ruff: noqa: E501  (analysis script, read only)
"""Story #801, decision 2: what the size loss is divided by (views-hydranet#755), for the new bodies.

The size loss is formed per window and month. Two choices for its denominator:
  positives   the number of cells with deaths in that window and month.
              Every window-month with deaths then counts the same, so one death cell alone in its
              window weighs as much as 50 death cells that share a window.
  all cells   the number of cells of the window (a constant). Every death cell then counts the same.

On a model that could express anything, both have the same best fit. A real model cannot, so the
weights decide where it fits well. This script fits the same flexible curve as decision 1 to
recorded data under both weightings and reads the level by cell group.

Stand-in for a training window: the 32 x 32 tile of the grid a cell lies in (`cells.py`). The real
windows are drawn at random around events, so the weights here are an approximation of theirs.

Fit months 133-456, read months 457-562, cell-months with deaths.

Prediction, written before running: under 'positives' the 10 largest cells carry less than half the
share of the weight they carry under 'all cells', and their expected / recorded deaths moves by
more than 10%.

Usage: python d2_denominator.py <cells.npz> <out.csv>
"""

import sys

import cells
import lognormal_np as ln
import numpy as np
import pandas as pd
from d1_outputs_on_recorded_data import KNOTS, STARTS, nll, to_ms
from scipy import optimize


def compress_w(d, w):
    g = d.assign(xr=d.x.round(2), w=w).groupby(["xr", "y"]).w.sum().reset_index()
    return g.xr.to_numpy(), g.y.to_numpy(), g.w.to_numpy(float)


def main(cache, out):
    rows = []
    for name, d in cells.load(cache).items():
        fit, chk = d[d.month <= cells.FIT[1]], d[d.month >= cells.CHECK[0]]
        weights = {
            "all cells": np.ones(len(fit)),
            "positives": (1.0 / fit.n_block.to_numpy())
            * len(fit)
            / (1.0 / fit.n_block.to_numpy()).sum(),
        }
        share = {
            k: [w[(fit.group == gi).to_numpy()].sum() / w.sum() for gi in range(4)]
            for k, w in weights.items()
        }
        print(
            f"\n== {name}: share of the weight by cell group (10 largest, next 90, other active, none recent)"
        )
        for k, v in share.items():
            print(f"   {k:10s} " + "  ".join(f"{q:.3f}" for q in v))
        print(
            f"   cells with deaths per tile-month: median {fit.n_block.median():.0f}, mean {fit.n_block.mean():.1f}, largest {fit.n_block.max():.0f}; tile-months with one death cell: {(fit.n_block == 1).sum():,} of {fit.groupby(['month', 'block']).ngroups:,}"
        )
        xg = np.unique(chk.x.round(2).to_numpy())
        idx = np.searchsorted(xg, chk.x.round(2).to_numpy())
        for kind in ("reference", "P_m_s"):
            body = "P" if kind == "P_m_s" else "T"
            for wname, w in weights.items():
                xf, yf, wf = compress_w(fit, w)
                r0 = min(
                    (
                        optimize.minimize(
                            nll,
                            x0,
                            args=(kind, xf, yf, wf),
                            method="Nelder-Mead",
                            options=dict(maxiter=4000, xatol=1e-6, fatol=1e-6),
                        )
                        for x0 in STARTS[kind]
                    ),
                    key=lambda q: q.fun,
                )
                x0 = np.concatenate([r0.x[0] + r0.x[1] * KNOTS, r0.x[2] + r0.x[3] * KNOTS])
                r = optimize.minimize(
                    nll,
                    x0,
                    args=(kind, xf, yf, wf),
                    method="L-BFGS-B",
                    options=dict(maxiter=600, maxfun=60000),
                )
                m, s = to_ms(kind, r.x, xg)
                mean, sf = ln.mean_and_sf(body, m, s)
                for gi, gname in enumerate(cells.GROUPS):
                    k = (chk.group == gi).to_numpy()
                    c = chk[k]
                    rows.append(
                        dict(
                            kind=name,
                            body=body,
                            denominator=wname,
                            cells=gname,
                            ratio=mean[idx[k]].sum() / c.y.sum(),
                            obs1000=int((c.y >= 1000).sum()),
                            exp1000=sf[1000][idx[k]].sum(),
                            med_m=np.median(m[idx[k]]),
                            med_s=np.median(s[idx[k]]),
                        )
                    )
                print(f"   Body {body}, {wname}: done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print("\nRead months 457-562: expected / recorded deaths")
    print(
        res.pivot_table(index=["kind", "body", "denominator"], columns="cells", values="ratio")[
            list(cells.GROUPS)
        ].to_string()
    )
    print("\nmedian s")
    print(
        res.pivot_table(index=["kind", "body", "denominator"], columns="cells", values="med_s")[
            list(cells.GROUPS)
        ].to_string()
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
