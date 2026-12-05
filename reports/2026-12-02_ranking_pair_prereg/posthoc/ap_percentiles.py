# ruff: noqa: E501  (post-hoc analysis script, not package code)
"""POST-HOC (Simon, 2026-12-05): chance-corrected AP at the 50th, 80th and 95th percentile of the
non-zero events. Threshold per target = that percentile of y over all cell-months with y>0 in the 13
months (pooled, so one fixed death count per target). Positive = y >= threshold. Scored per month,
then the unweighted mean over months; two populations: among cells with y>0, and over all cells."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from deep_battery import MONTHS, TARGETS, load  # noqa: E402
from battery_lib import ap_star  # noqa: E402  (path set by deep_battery)


def main(out):
    cells, truth, scores = load()
    thr = {tg: {p: float(np.percentile(truth[tg][truth[tg] > 0], p)) for p in (50, 80, 95)} for tg in TARGETS}
    rows = []
    for (arm, seed, tg, col), X in scores.items():
        for i, m in enumerate(MONTHS):
            y, x = truth[tg][i], X[i]
            act = y > 0
            for p, t in thr[tg].items():
                rows.append(dict(arm=arm, seed=seed, target=tg, column=col, month=m, pct=p, thr=t,
                                 n_pos=int((y >= t).sum()),
                                 AP_active=ap_star(y[act], x[act], t), AP_all=ap_star(y, x, t)))
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "ap_percentiles_months.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
