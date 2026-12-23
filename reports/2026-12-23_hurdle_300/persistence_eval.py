"""Persistence reference scored with the hurdle evaluation's own score_origin, on the same cells,
months and truth as one run's draws archive: every step forecasts the last known month's recorded
deaths. Two identical copies stand in for the draws, so the fair CRPS equals the absolute error.

    PYTHONPATH=<eval dir> python persistence_eval.py <run_folder> <truth_parquet> <out_csv>
"""
import glob, subprocess, sys
import numpy as np, pandas as pd
import run_eval as R
from hurdle_eval import match_cells, score_origin

run_folder, truth_path, out_csv = sys.argv[1:]
archive = glob.glob(f"{run_folder}/draws/predictions_calibration_*_lr.tar.zst")[0]
names = subprocess.run(["tar", "--zstd", "-tf", archive], capture_output=True, check=True,
                       text=True).stdout.split()
prefix = names[0].split("/")[0]
origin_dirs = sorted({n.split("/")[1] for n in names if "/origin_" in n},
                     key=lambda s: int(s.split("_")[1]))
t_months, t_cells, truth, _ = R._truth(truth_path)
rows = []
for od in origin_dirs:
    for target in R.TARGETS:
        months, cells, cube = R._draws(archive, prefix, od, target)
        last_known = int(months[0]) - 1
        ti = match_cells(cells, t_cells)
        mi = np.searchsorted(t_months, months)
        assert np.array_equal(t_months[mi], months)
        hm = np.arange(last_known - 11, last_known + 1)
        hi = np.searchsorted(t_months, hm)
        assert np.array_equal(t_months[hi], hm)
        y = truth[target][mi][:, ti].astype(np.float64)
        hist = truth[target][hi][:, ti].astype(np.float64)
        assert not (np.isnan(y).any() or np.isnan(hist).any())
        pers = np.broadcast_to(hist[-1][None, :, None], (len(months), len(cells), 2)).copy()
        rows += score_origin(pers, y, hist, origin=last_known - R.FIRST_MONTH, target=target)
        print("persistence", od, target, flush=True)
pd.DataFrame(rows).to_csv(out_csv, index=False)
