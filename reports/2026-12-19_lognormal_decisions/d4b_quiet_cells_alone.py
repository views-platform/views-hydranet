# ruff: noqa: E501  (analysis script, read only)
"""Story #801, decision 4, added after the review of 2026-12-19.

The reviewer's finding: the chances of a stop in `d3_d4_start_and_limit.py` are set by the shape of
the fitted curve near x = 0, not by the data of the quiet cells. This script asks the quiet cells
alone. Every cell-month with deaths in a cell with NO death in the 12 months before has x = 0
exactly, so one pair (m, s) is the whole model for that group and no curve is involved.

Per kind of violence, fit months 133-456:
  Body T: for each spread s on a grid, the best m, and the loss above the best of the grid
          (1.92 units is the usual 95% range for one number);
  Body P: the best pair.
For each: the chance per draw of a value above the size limit of ADR-082, and the chance per
forecast (36 months x 16 trajectories x the mean number of such cell-months per month in months
457-562), the expected value of one draw, and the tail exponent -m/s^2 that a power law with the
same start would have (at or below 1 the expected value of the power law is infinite).

Usage: python d4b_quiet_cells_alone.py <cells.npz>
"""

import sys

import cells
import lognormal_np as ln
import numpy as np
from scipy import optimize

LIMIT = {k: 1000.0 * v for k, v in cells.LARGEST_TRAINING.items()}
GRID = (1.5, 2.0, 2.5, 3.0, 3.6, 4.4, 5.7, 7.0, 9.5, 14.0, 20.0, 30.0)


def main(cache):
    for name, d in cells.load(cache).items():
        q = d[(d.month <= cells.FIT[1]) & (d.group == 3)]
        u, c = np.unique(q.y.to_numpy(), return_counts=True)
        per_month = ((d.month >= cells.CHECK[0]) & (d.group == 3)).sum() / (
            cells.CHECK[1] - cells.CHECK[0] + 1
        )
        draws = per_month * 36 * 16
        print(
            f"\n== {name}: {len(q):,} quiet cell-months with deaths in the fit months; {np.mean(q.y == 1):.0%} are 1 death, {np.mean(q.y <= 3):.0%} are 1 to 3; largest {q.y.max():,.0f}; limit {LIMIT[name]:.3g}; {per_month:.0f} such cell-months per month = {draws:,.0f} draws per forecast"
        )
        prof = {}
        for s in GRID:
            r = optimize.minimize_scalar(
                lambda m: -(c * ln.log_interval_T(u, m, s)).sum(),
                bounds=(-1500, 10),
                method="bounded",
                options=dict(xatol=1e-7),
            )
            prof[s] = (r.fun, r.x)
        best = min(v[0] for v in prof.values())
        print(
            "   Body T   s      best m   loss above best   exponent -m/s^2   expected value of a draw   chance per draw   chance per forecast"
        )
        for s, (f, m) in prof.items():
            mean = ln.mean_and_sf("T", m, s, K=200_000)[0][0]
            p = float(np.exp(ln.log_sf_T(LIMIT[name], m, s)))
            print(
                f"          {s:5.1f}  {m:9.1f}   {f - best:14.1f}   {-m / s**2:15.2f}   {mean:24.4g}   {p:15.2e}   {-np.expm1(draws * np.log1p(-p)):18.2e}"
            )
        r = optimize.minimize(
            lambda p: -(c * ln.log_interval_P(u, p[0], np.exp(p[1]))).sum(),
            [0.0, 0.5],
            method="Nelder-Mead",
            options=dict(xatol=1e-7, fatol=1e-7),
        )
        m, s = r.x[0], float(np.exp(r.x[1]))
        p = float(np.exp(ln.log_sf_P(LIMIT[name], m, s)))
        print(
            f"   Body P   best m {m:.2f}, s {s:.2f}; loss {r.fun - best:+.1f} against Body T's best; expected value of a draw {ln.mean_and_sf('P', m, s, K=200_000)[0][0]:.4g}; chance per draw {p:.2e}; per forecast {-np.expm1(draws * np.log1p(-p)):.2e}"
        )
        print(
            f"   recorded mean of these cell-months: fit months {q.y.mean():.1f}; read months {d[(d.month >= cells.CHECK[0]) & (d.group == 3)].y.mean():.1f}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
