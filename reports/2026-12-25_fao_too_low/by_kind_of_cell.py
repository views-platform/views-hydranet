"""The repair split by kind of cell: cells with, and without, deaths of that type in the 36 months known at the start.

    python by_kind_of_cell.py <record> <deaths.parquet> <out.csv>

Per start month, type, forecast month (1, 18, 36) and kind of cell: recorded cells with deaths and deaths, the
cells the gate expects as it is (`raw`) and after the one shift to the last 36 months (`base36`), and the body's
mean summed (floored as the package floors it, averaged over the 16 trajectories). Written to test what the
independent method review of 2026-12-25 reported; it uses none of that review's code.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-24_scaling_plan"))
from bodies import LOG_FLOOR  # noqa: E402
from compose2 import DRAWS, Record, matched  # noqa: E402
from score_run import FIRST_MONTH, TARGETS, Recorded  # noqa: E402

STEPS = (1, 18, 36)


def main(folder, deaths, out):
    record, rows = Record(folder), []
    if record.kind != "nb":
        raise ValueError("written for the negative binomial body")
    recorded = Recorded(deaths, record.origins[0] + FIRST_MONTH - 35)
    for origin in record.origins:
        last = origin + FIRST_MONTH
        gate = np.zeros((len(STEPS), 3, len(record.cells)))
        mu = np.zeros_like(gate)
        for t in range(DRAWS):
            with np.load(record.folder / f"origin{origin}_t{t}.npz") as f:
                h = [s - 1 for s in STEPS]
                gate += expit(f["logit_gate"][h].astype(np.float64)) / DRAWS
                mu += np.exp(np.maximum(f["log_mu"][h].astype(np.float64), LOG_FLOOR)) / DRAWS
        for k, target in enumerate(TARGETS):
            past = recorded.get(k, np.arange(last - 35, last + 1), record.cells)
            active = (past > 0).any(0)
            wanted = (past > 0).sum(1).mean()
            for i, step in enumerate(STEPS):
                y = recorded.get(k, np.array([last + step]), record.cells)[0]
                p = gate[i, k]
                shifted = matched(np.log(p) - np.log1p(-p), wanted)
                for kind, use in (("with", active), ("without", ~active)):
                    rows.append(
                        {
                            "type": target[3:5], "origin": origin, "step": step, "kind": kind,
                            "cells": int(use.sum()),
                            "rec_cells": int((y[use] > 0).sum()),
                            "exp_cells_raw": p[use].sum(),
                            "exp_cells_base36": shifted[use].sum(),
                            "rec_deaths": y[use].sum(),
                            "body_mean": mu[i, k][use].sum(),
                        }
                    )  # fmt: skip
        print("origin", origin, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
