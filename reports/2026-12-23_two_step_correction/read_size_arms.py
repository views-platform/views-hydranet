"""Read the size-only arms of one scored run next to the uncorrected forecast.

    python read_size_arms.py <rows.csv> [<pairs.csv>]

Per type and forecast month (1, 18, 36), never pooled over either. Each number is the median over
the start months (origins), with the lowest and highest in brackets, because the origins share
outcome months and are not independent.

- level: the forecast (mean of the 16 draws, summed over the cells of the group) in % of the
  recorded deaths in those cells. 100 is right.
- CRPS: the fair CRPS of the arm in % of the uncorrected forecast's, per origin. Below 100 is
  better. "lower in" counts the origins where the arm is lower.
"""

import sys

import numpy as np
import pandas as pd

STEPS = (1, 18, 36)
ARMS = ("uncorrected", "size_a", "size_b")
GROUPS = {
    "more than 100 deaths in the last known month": "lastmonth_gt100",
    "10 largest cells of the last 12 months": "level_top10",
    "next 90 cells": "level_next90",
    "all cells (world)": "world",
}


def _spread(values) -> str:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return "no origin with recorded deaths there"
    return f"{np.median(v):6.0f} [{v.min():.0f} to {v.max():.0f}], {len(v)} origins"


def main(rows_path: str, pairs_path: str | None = None) -> None:
    rows = pd.read_csv(rows_path)
    pairs = None if pairs_path is None else pd.read_csv(pairs_path)
    for target in ("lr_sb_best", "lr_ns_best", "lr_os_best"):
        for step in STEPS:
            part = rows[(rows.target == target) & (rows.step == step)].set_index("origin")
            print(f"\n=== {target}, forecast month {step}")
            if pairs is not None:
                p = pairs[(pairs.target == target) & (pairs.step == step)].iloc[0]
                print(f"fitted on {p.event_cells_size} cells with deaths and a non-zero draw")
            for title, column in GROUPS.items():
                print(f"level, {title}:")
                for arm in ARMS:
                    a = part[part.arm == arm]
                    print(f"  {arm:12s} {_spread(100 * a[f'{column}_ratio'])}")
            base = part[part.arm == "uncorrected"]
            for title, column in (("cells with deaths", "crps_events"), ("all cells", "crps_all")):
                print(f"CRPS in % of uncorrected, {title}:")
                for arm in ARMS[1:]:
                    a = part[part.arm == arm]
                    both = a.index.intersection(base.index)
                    share = 100 * a.loc[both, column] / base.loc[both, column]
                    lower = int((share < 100).sum())
                    print(f"  {arm:12s} {_spread(share)}; lower in {lower} of {len(both)}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
