"""Quick check, paths of the two test runs written in: the body's mean at forecast month 1 against last month's recorded deaths, in fine size classes."""
import sys
from pathlib import Path
import numpy as np
F = Path("reports/2026-12-25_fao_too_low").resolve()
sys.path.insert(0, str(F)); sys.path.insert(0, str(F.parents[0] / "2026-12-24_scaling_plan"))
from bodies import LOG_FLOOR
from compose2 import DRAWS, Record
from score_run import FIRST_MONTH, TARGETS, Recorded
V = "/home/simon/Documents/scripts/views_platform/views-models/reports/2026-12-24_scaling_runs"
EDGES = np.array([0.5, 1.5, 3.5, 9.5, 31.5, 99.5, 315.5, 999.5, 3161.5])
NAMES = ["0", "1", "2-3", "4-9", "10-31", "32-99", "100-315", "316-999", "1000-3161", "3162+"]
for run, rec, dea in (("A", f"{V}/run_A_calibration/record_calibration", f"{V}/run_A_calibration/model/raw/calibration_datafactory_df.parquet"),
                      ("B", f"{V}/run_B_validation/record_validation", f"{V}/run_B_validation/model/raw/validation_datafactory_df.parquet")):
    record = Record(rec)
    recorded = Recorded(dea, record.origins[0] + FIRST_MONTH - 35)
    acc = {}
    top = np.zeros(3)
    for origin in record.origins:
        last = origin + FIRST_MONTH
        mu = np.zeros((3, len(record.cells)))
        for t in range(DRAWS):
            with np.load(record.folder / f"origin{origin}_t{t}.npz") as f:
                m = np.exp(np.maximum(f["log_mu"][0].astype(np.float64), LOG_FLOOR))
                mu += m / DRAWS
                top = np.maximum(top, m.max(1))
        for k in range(3):
            prev = recorded.get(k, np.array([last]), record.cells)[0]
            nxt = recorded.get(k, np.array([last + 1]), record.cells)[0]
            b = np.digitize(prev, EDGES)
            for j in range(len(NAMES)):
                u = b == j
                a = acc.setdefault((k, j), np.zeros(5))
                a += [u.sum(), prev[u].sum(), nxt[u].sum(), mu[k][u].sum(), np.log1p(prev[u]).sum()]
    print(f"\nrun {run}: largest mean the body gave in any cell, month 1, any trajectory: sb {top[0]:.0f}, ns {top[1]:.0f}, os {top[2]:.0f}")
    for k in range(3):
        print(f" {TARGETS[k][3:5]}: deaths last month | cell-months | mean last | mean recorded next | mean body | body/recorded | body / log1p(last)")
        for j, name in enumerate(NAMES):
            n, p, y, m, lp = acc[(k, j)]
            if n == 0: continue
            print(f"   {name:>10} {int(n):>8} {p/n:>10.1f} {y/n:>10.2f} {m/n:>10.2f} {m/max(y,1e-9):>8.2f} {(m/lp if lp>0 else float('nan')):>8.2f}")
