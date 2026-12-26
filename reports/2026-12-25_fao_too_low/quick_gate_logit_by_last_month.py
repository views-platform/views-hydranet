"""Quick look, paths of the two test runs written in: what today's gate says at forecast month 1,
by last month's recorded deaths, and which shape r a negative binomial would need for that gate
to carry the recorded size (GATE_AS_P.md section 8.3).

Per run, type and size class, start months pooled: cell-months, mean recorded deaths next month,
recorded share with deaths next month, the gate's mean chance of deaths (as trained, and with the
odds halved because it was trained with a weight of 2 on cells with deaths), the median logit,
and `r needed`: the r for which a negative binomial whose chance of deaths is the class's
mean gate has the class's recorded mean. Last: the mean the gate would imply cell by cell with one
fixed r, in % of the recorded mean. Descriptive only: the gate was not trained
for this, and a class mean is not a cell.
"""

import sys
from pathlib import Path

import numpy as np

F = Path("reports/2026-12-25_fao_too_low").resolve()
sys.path.insert(0, str(F))
sys.path.insert(0, str(F.parents[0] / "2026-12-24_scaling_plan"))
from compose2 import DRAWS, Record  # noqa: E402
from score_run import FIRST_MONTH, TARGETS, Recorded  # noqa: E402

V = "/home/simon/Documents/scripts/views_platform/views-models/reports/2026-12-24_scaling_runs"
EDGES = np.array([0.5, 9.5, 31.5, 99.5, 315.5, 999.5, 3161.5])
FIXED = (0.2, 0.3, 0.5)
NAMES = ["0", "1-9", "10-31", "32-99", "100-315", "316-999", "1000-3161", "3162+"]
RUNS = (
    ("A", f"{V}/run_A_calibration/record_calibration",
     f"{V}/run_A_calibration/model/raw/calibration_datafactory_df.parquet"),
    ("B", f"{V}/run_B_validation/record_validation",
     f"{V}/run_B_validation/model/raw/validation_datafactory_df.parquet"),
)  # fmt: skip


def shape_needed(g, m):
    """r with r * ((1 - g)^(-1/r) - 1) = m. The mean falls in r, towards -log(1 - g)."""
    s = -np.log1p(-g)
    if not (0 < g < 1) or m <= s:
        return np.nan
    lo, hi = np.log(1e-3), np.log(1e4)
    for _ in range(80):
        mid = (lo + hi) / 2
        r = np.exp(mid)
        with np.errstate(over="ignore"):
            too_large = r * np.expm1(s / r) > m
        lo, hi = (mid, hi) if too_large else (lo, mid)
    return np.exp((lo + hi) / 2)


for run, rec, dea in RUNS:
    record = Record(rec)
    recorded = Recorded(dea, record.origins[0] + FIRST_MONTH - 35)
    rows = {}
    for origin in record.origins:
        last = origin + FIRST_MONTH
        z = np.zeros((3, len(record.cells)))
        for t in range(DRAWS):
            with np.load(record.folder / f"origin{origin}_t{t}.npz") as f:
                z += f["logit_gate"][0].astype(np.float64) / DRAWS
        for k in range(3):
            prev = recorded.get(k, np.array([last]), record.cells)[0]
            nxt = recorded.get(k, np.array([last + 1]), record.cells)[0]
            b = np.digitize(prev, EDGES)
            for j in range(len(NAMES)):
                u = b == j
                rows.setdefault((k, j), []).append((nxt[u], z[k][u]))
    print(f"\nrun {run}, forecast month 1")
    for k in range(3):
        print(
            f" {TARGETS[k][3:5]}: last month | cell-months | recorded mean next | recorded share"
        )
        print("     with deaths | gate as trained | gate, odds halved | median logit, odds halved")
        print(
            "     | r needed (odds halved; as trained) | mean implied, cell by cell, odds halved,"
        )
        print("     in % of recorded, with r = 0.2, 0.3, 0.5")
        for j, name in enumerate(NAMES):
            y = np.concatenate([a for a, _ in rows[(k, j)]])
            z = np.concatenate([b for _, b in rows[(k, j)]])
            if not len(y):
                continue
            raw, fixed = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-(z - np.log(2))))
            need = [shape_needed(g.mean(), y.mean()) for g in (fixed, raw)]
            soft = np.logaddexp(0, z - np.log(2))  # -log(1 - gate), cell by cell
            with np.errstate(over="ignore"):
                made = [100 * (r * np.expm1(soft / r)).mean() / y.mean() for r in FIXED]
            print(
                f"   {name:>10} {len(y):>8} {y.mean():>10.2f} {100 * (y > 0).mean():>7.2f}% "
                f"{100 * raw.mean():>7.2f}% {100 * fixed.mean():>7.2f}% "
                f"{np.median(z) - np.log(2):>7.2f} | {need[0]:>5.2f} {need[1]:>5.2f} | "
                + "  ".join(f"{v:,.0f}%" for v in made)
            )
