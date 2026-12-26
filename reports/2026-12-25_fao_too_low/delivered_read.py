"""Delivered draws of the log-link run beside today's model, calibration period (#847).

    python delivered_read.py <rows of the log-link run> <rows of today's model>

Both files come from delivered_score.py. Median [smallest to largest] over the start months;
each type and each of forecast months 1, 18 and 36 on its own. "confl" is 16 draws from the
cell's own last 36 months.
"""

import sys

import numpy as np
import pandas as pd

LEVELS = (
    ("lastmonth_gt100_ratio", "level >100 last month"),
    ("level_top10_ratio", "level 10 largest"),
    ("level_next90_ratio", "level next 90"),
    ("world_ratio", "level world"),
)
SCORES = (("crps_events", "CRPS cells with deaths"), ("crps_all", "CRPS all cells"))


def med(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return "   none"
    return f"{np.median(v):7.2f} [{v.min():.2f} to {v.max():.2f}] n={len(v)}"


def main(loglink_rows, today_rows):
    for target in ("lr_sb_best", "lr_ns_best", "lr_os_best"):
        for step in (1, 18, 36):
            e, n = (
                rows[(rows.target == target) & (rows.step == step)].pivot(
                    index="origin", columns="arm"
                )
                for rows in (loglink_rows, today_rows)
            )
            print(f"\n== {target} month {step}: origins E {len(e)}, N {len(n)}")
            if len(n) == 0:
                print("   today's model not scored yet")
                continue
            for col, name in LEVELS:
                print(
                    f"  {name:22s} today {med(n[col]['uncorrected'])}"
                    f" | loglink {med(e[col]['uncorrected'])}"
                    f" | confl {med(e[col]['conflictology'])}"
                )
            for col, name in SCORES:
                a, b = e[col]["uncorrected"], n[col]["uncorrected"]
                c, p = e[col]["conflictology"], e[col]["persistence"]
                print(
                    f"  {name:22s} loglink/today {med(a / b)};"
                    f" loglink lower than today in {(a < b).sum()},"
                    f" than confl in {(a < c).sum()},"
                    f" than persistence in {(a < p).sum()} of {len(a)};"
                    f" today lower than confl in {(b < c).sum()}"
                )
            high = [
                r["world_forecast_q95"]["uncorrected"] / r["world_recorded"]["uncorrected"]
                for r in (n, e)
            ]
            print(
                "  world q95 of draws' totals / recorded:"
                f" today {med(high[0])} | loglink {med(high[1])}"
            )


if __name__ == "__main__":
    main(pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]))
