"""Where the body's mean is too low or too high, and whether the training loss explains it.

    python cause.py <record> <deaths.parquet> <out.csv>

Per start month, type, forecast month and group of cells: recorded deaths, the body's mean summed (floored as
the package floors it, averaged over the 16 trajectories), the deaths of the last known month, and the mean of
the last 36 known months. Cells are grouped twice: by the deaths in the last known month (`by` = last) and by
the body's own mean (`by` = mu).

`wres` is the sum of w * (y - mu) with w = theta / (theta + mu): the derivative of the negative binomial
log-likelihood in log(mu). Training drives that sum towards 0, not the plain sum of y - mu. `wabs` is the
same with |y - mu|, so wres / wabs says how far from balance it is on a scale from -1 to 1; `res` and `abs`
are the plain sums.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-24_scaling_plan"))
from bodies import LOG_FLOOR  # noqa: E402
from compose2 import DRAWS, Record  # noqa: E402
from score_run import FIRST_MONTH, TARGETS, Recorded  # noqa: E402

STEPS = (1, 6, 12, 18, 24, 36)
LAST_EDGES = (0.5, 9.5, 99.5, 999.5)
LAST_NAMES = ("0", "1-9", "10-99", "100-999", "1000+")
MU_EDGES = (0.01, 0.1, 1.0, 10.0, 100.0)
MU_NAMES = ("<0.01", "0.01-0.1", "0.1-1", "1-10", "10-100", "100+")


def main(folder, deaths, out):
    record, rows = Record(folder), []
    if record.kind != "nb":
        raise ValueError("written for the negative binomial body")
    recorded = Recorded(deaths, record.origins[0] + FIRST_MONTH - 35)
    h = [s - 1 for s in STEPS]
    for origin in record.origins:
        last = origin + FIRST_MONTH
        shape = (len(STEPS), 3, len(record.cells))
        mu, log_theta = np.zeros(shape), np.zeros(shape)
        wres, wabs = np.zeros(shape), np.zeros(shape)
        y = np.stack([recorded.get(k, last + np.array(STEPS), record.cells) for k in range(3)], axis=1)
        for t in range(DRAWS):
            with np.load(record.folder / f"origin{origin}_t{t}.npz") as f:
                m = np.exp(np.maximum(f["log_mu"][h].astype(np.float64), LOG_FLOOR))
                lt = np.maximum(f["log_theta"][h].astype(np.float64), LOG_FLOOR)
            w = 1.0 / (1.0 + m / np.exp(lt))
            mu += m / DRAWS
            log_theta += lt / DRAWS
            wres += w * (y - m) / DRAWS
            wabs += w * np.abs(y - m) / DRAWS
        for k, target in enumerate(TARGETS):
            past = recorded.get(k, np.arange(last - 35, last + 1), record.cells)
            for i, step in enumerate(STEPS):
                groups = (
                    ("last", np.digitize(past[-1], LAST_EDGES), LAST_NAMES),
                    ("mu", np.digitize(mu[i, k], MU_EDGES), MU_NAMES),
                )
                for by, index, names in groups:
                    for b, name in enumerate(names):
                        use = index == b
                        if not use.any():
                            continue
                        rows.append(
                            {
                                "type": target[3:5], "origin": origin, "step": step, "by": by, "group": name,
                                "cells": int(use.sum()),
                                "rec_cells": int((y[i, k][use] > 0).sum()),
                                "rec_deaths": y[i, k][use].sum(),
                                "body_mean": mu[i, k][use].sum(),
                                "last_month": past[-1][use].sum(),
                                "mean_36": past.mean(0)[use].sum(),
                                "theta_median": float(np.exp(np.median(log_theta[i, k][use]))),
                                "res": (y[i, k] - mu[i, k])[use].sum(),
                                "abs": np.abs(y[i, k] - mu[i, k])[use].sum(),
                                "wres": wres[i, k][use].sum(),
                                "wabs": wabs[i, k][use].sum(),
                            }
                        )  # fmt: skip
        print("origin", origin, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
