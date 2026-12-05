# ruff: noqa: E501  (post-hoc analysis script, not package code)
"""POST-HOC. Discrimination on the count scale from ORDER alone (Arnold et al. 2024, library C-3574):
fit the isotonic (increasing) regression of observed deaths on the score, per month and target, then
DSC = MSE(climatology: the month's mean) - MSE(isotonic fit). Units: deaths^2; also reported as the
share of the month's variance explained by the order (DSC / MSE_clim). IN-SAMPLE: the fit uses the
same month it scores, so it measures the information in the ordering, not a forecast's error.
Run on: all cells; and among cells with y>0 (size information only)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).parent))
from deep_battery import MONTHS, TARGETS, history, load  # noqa: E402


def dsc(y, x):
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y)
    clim = ((y - y.mean()) ** 2).mean()
    fit = ((iso.predict(x) - y) ** 2).mean()
    return clim - fit, (clim - fit) / clim if clim > 0 else np.nan


def main(out):
    cells, truth, scores = load()
    hist = history(cells)
    models = dict(scores)
    for tg in TARGETS:
        w = hist[tg]
        models[("persist1", 0, tg, "body")] = np.nan_to_num(
            np.stack([w.loc[m - 1].to_numpy(float) for m in MONTHS])
        )
        models[("mean12", 0, tg, "body")] = np.nan_to_num(
            np.stack([w.loc[m - 12 : m - 1].mean().to_numpy(float) for m in MONTHS])
        )
    rows = []
    for (arm, seed, tg, col), X in models.items():
        for i, m in enumerate(MONTHS):
            y = truth[tg][i]
            a, sa = dsc(y, X[i])
            act = y > 0
            b, sb = dsc(y[act], X[i][act])
            rows.append(
                dict(
                    arm=arm,
                    seed=seed,
                    target=tg,
                    column=col,
                    month=m,
                    DSC_all=a,
                    DSCshare_all=sa,
                    DSC_active=b,
                    DSCshare_active=sb,
                )
            )
    pd.DataFrame(rows).to_csv(Path(out) / "dsc_months.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
