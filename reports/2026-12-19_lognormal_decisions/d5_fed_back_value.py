# ruff: noqa: E501  (analysis script, read only)
"""Story #801, decision 5: what is delivered and fed back, the continuous draw or the whole number.

The loss treats a recorded whole number as an interval of the lognormal Z:
  Body P: y deaths means y-1 < Z <= y   -> the whole-number draw is Z rounded UP
  Body T: y deaths means y <= Z < y+1   -> the whole-number draw is Z rounded DOWN
The network was trained on inputs log1p(recorded whole number). In a forecast its input is
log1p(what was fed back). This script reads how far the fed-back input level is from the level of
recorded inputs, for the continuous draw and for the whole-number draw.

Numbers of the distribution: the flexible fit to recorded data (`results/d1_flexible_numbers.json`).
One draw per cell-month with deaths in months 457-562, fixed seed. Per kind of violence and cell
group: the mean of log1p(recorded), of log1p(continuous draw), of log1p(whole-number draw); and the
share of draws that are below 1 (Body P only).

Usage: python d5_fed_back_value.py <cells.npz>
"""

import json
import sys
from pathlib import Path

import cells
import numpy as np
from d1_outputs_on_recorded_data import to_ms
from scipy import stats

NUM = json.loads((Path(__file__).parent / "results" / "d1_flexible_numbers.json").read_text())


def main(cache):
    rng = np.random.default_rng(20261219)
    for name, d in cells.load(cache).items():
        c = d[d.month >= cells.CHECK[0]]
        x, y, g = c.x.to_numpy(), c.y.to_numpy(), c.group.to_numpy(int)
        print(
            f"\n== {name}: mean log1p of the value, by cell group (10 largest, next 90, other active, none recent)"
        )
        print(
            "   recorded                 "
            + "  ".join(f"{np.log1p(y[g == gi]).mean():.3f}" for gi in range(4))
        )
        for body, k in (("P", "P_m_s"), ("T", "reference")):
            m, s = to_ms(k, np.array(NUM[name][k]), x)
            u = rng.uniform(size=len(x))
            if body == "P":
                z = np.exp(m + s * stats.norm.ppf(u))
                whole = np.ceil(z)
            else:  # Z given Z >= 1: upper-tail inversion
                z = np.exp(m + s * stats.norm.isf(u * stats.norm.sf(-m / s)))
                whole = np.floor(z)
            print(
                f"   Body {body}, continuous draw   "
                + "  ".join(f"{np.log1p(z[g == gi]).mean():.3f}" for gi in range(4))
                + (f"   share of draws below 1: {(z < 1).mean():.2f}" if body == "P" else "")
            )
            print(
                f"   Body {body}, whole-number draw "
                + "  ".join(f"{np.log1p(whole[g == gi]).mean():.3f}" for gi in range(4))
            )


if __name__ == "__main__":
    main(sys.argv[1])
