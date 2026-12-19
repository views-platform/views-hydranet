# ruff: noqa: E501  (analysis script, read only)
"""Story #801, decisions 3 and 4.

Decision 3, starting values. The network's head starts every cell and every kind of violence at one
constant per output. Which constant? Read on recorded data (cell-months with deaths, months
133-456): the loss per cell-month at the start, beside the loss of the fitted curve, for each kind.

Decision 4, the size limit of ADR-082. A forecast stops when one drawn value is above 1,000 times
the largest value of that kind in the training months. Chance of that, for a model whose numbers
are those of the flexible fit to recorded data (`results/d1_flexible_numbers.json`, rounded to two
decimals as printed): one draw in every cell-month that had deaths in months 457-562, scaled to a
forecast of 36 months x 16 trajectories. And a table for single cells: the chance per draw as a
function of the cell's median size and its spread s, because a trained network may give a single
cell a wider spread than a fitted curve does.

Usage: python d3_d4_start_and_limit.py <cells.npz>
"""

import json
import sys
from pathlib import Path

import cells
import lognormal_np as ln
import numpy as np
from d1_outputs_on_recorded_data import to_ms
from scipy import stats

LIMIT = {
    k: 1000.0 * v for k, v in cells.LARGEST_TRAINING.items()
}  # December 2026 production input, months 121-562
NUM = json.loads((Path(__file__).parent / "results" / "d1_flexible_numbers.json").read_text())


def main(cache):
    data = cells.load(cache)
    print("DECISION 3: loss per cell-month with deaths at the start (months 133-456)")
    starts = [
        ("m 0, s 0.69 (zero bias)", 0.0, np.log(2.0)),
        ("m 0, s 1", 0.0, 1.0),
        ("m 0, s 1.5", 0.0, 1.5),
        ("m 0, s 2", 0.0, 2.0),
        ("m 0, s 3", 0.0, 3.0),
        ("m 1, s 2", 1.0, 2.0),
        ("m -1, s 2", -1.0, 2.0),
    ]
    for name, d in data.items():
        f = d[d.month <= cells.FIT[1]]
        x, y = f.x.to_numpy(), f.y.to_numpy()
        fitted = {
            b: -(ln.log_interval_T if b == "T" else ln.log_interval_P)(
                y, *to_ms(k, np.array(NUM[name][k]), x)
            ).mean()
            for b, k in (("T", "reference"), ("P", "P_m_s"))
        }
        print(f"  {name}: fitted curve: Body T {fitted['T']:.3f}, Body P {fitted['P']:.3f}")
        for label, m0, s0 in starts:
            lt, lp = -ln.log_interval_T(y, m0, s0), -ln.log_interval_P(y, m0, s0)
            tau0 = m0 + s0 * ln.lam(np.array(m0 / s0))
            print(
                f"     start {label:24s} (tau {tau0:.2f}): Body T mean {lt.mean():6.3f} largest {lt.max():8.1f} | Body P mean {lp.mean():6.3f} largest {lp.max():8.1f}"
            )

    print(
        "\nDECISION 4: chance that the size limit stops a forecast of 36 months x 16 trajectories"
    )
    for name, d in data.items():
        c = d[d.month >= cells.CHECK[0]]
        x = c.x.to_numpy()
        months = cells.CHECK[1] - cells.CHECK[0] + 1
        line = []
        for body, k in (
            ("T", "reference"),
            ("T", "tau_s"),
            ("T", "tau_c"),
            ("T", "tau_one_s"),
            ("P", "P_m_s"),
        ):
            m, s = to_ms(k, np.array(NUM[name][k]), x)
            lsf = (ln.log_sf_T if body == "T" else ln.log_sf_P)(LIMIT[name], m, s)
            per_draw = np.exp(lsf)
            per_forecast = per_draw.sum() / months * 36 * 16
            by_group = [
                per_draw[(c.group == gi).to_numpy()].sum() / months * 36 * 16 for gi in range(4)
            ]
            line.append(
                f"{body} ({k}): {per_forecast:.2e}  [by group {', '.join(f'{v:.1e}' for v in by_group)}; widest s {s.max():.2f}; largest single draw {per_draw.max():.1e}]"
            )
        print(f"  {name} (limit {LIMIT[name]:.3g}):")
        for t in line:
            print("     " + t)

    print(
        "\n  single cell, open in every month of every trajectory (576 draws): chance that the forecast is stopped by this cell alone"
    )
    for name in data:
        print(
            f"  {name} (limit {LIMIT[name]:.3g}); rows: median size of the cell; columns: s = 1.0, 1.5, 2.0, 2.5, 3.0, 4.0"
        )
        for med in (10.0, 100.0, 1000.0, 10000.0):
            row = []
            for s in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
                p = stats.norm.sf(
                    (np.log(LIMIT[name]) - np.log(med)) / s
                )  # Body P; Body T differs by the factor 1/S(1), close to 1 here
                row.append(f"{-np.expm1(576 * np.log1p(-p)):.1e}")
            print(f"     median {med:7.0f}: " + "  ".join(row))


if __name__ == "__main__":
    main(sys.argv[1])
