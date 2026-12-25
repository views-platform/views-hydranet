"""Quick check, run B's recorded file written in: recorded state-based deaths h months later over deaths now, by size class; and how one large cell varies from one month to the next."""
import sys
from pathlib import Path
import numpy as np
F = Path("reports/2026-12-25_fao_too_low").resolve()
sys.path.insert(0, str(F.parents[0] / "2026-12-24_scaling_plan"))
from score_run import Recorded
V = "/home/simon/Documents/scripts/views_platform/views-models/reports/2026-12-24_scaling_runs"
r = Recorded(f"{V}/run_B_validation/model/raw/validation_datafactory_df.parquet", 121)
y = r.values[0]  # state-based, [months, cells]
months = r.months
lo, hi = np.searchsorted(months, 156), np.searchsorted(months, 551)
print("months", months[0], months[-1], "cells", y.shape[1])
for name, a, b in (("100-999", 100, 999), ("1000+", 1000, 1e12)):
    out = []
    for h in (1, 6, 12, 18, 36):
        num = den = 0.0
        for t in range(lo, min(hi, len(months) - 1 - h) + 1):
            u = (y[t] >= a) & (y[t] <= b)
            num += y[t + h][u].sum(); den += y[t][u].sum()
        out.append(f"h={h}: {num/den:.2f}")
    print(name, " ".join(out))
ratios, zeros, n = [], 0, 0
for t in range(lo, hi):
    u = y[t] >= 100
    ratios.extend(y[t + 1][u] / y[t][u]); zeros += (y[t + 1][u] == 0).sum(); n += u.sum()
ratios = np.array(ratios)
print("cells with 100+: cell-months", n, "share zero next month", round(zeros / n, 3), "median next/last", round(float(np.median(ratios)), 2), "10th-90th", np.round(np.percentile(ratios, [10, 90]), 2))
