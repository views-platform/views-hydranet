"""How the trained body answers its own fed-back draw: the mean at month t against the draw at t-1.

    python response_to_own_draw.py <record folder> <draws archive> <truth.parquet> <trained to> \
        <folder of run_eval.py> <out.csv>

Reads saved outputs only. One pair per cell, trajectory and start month: the delivered draw of
forecast month t-1 (what the network read) and the body's mean of month t (what it answered).
"multiplier" is mean / (1 + draw). A cell grows on average where the multiplier is above 1.
Each type and each forecast month on its own; nothing is pooled over months or types.
Quantiles of the multiplier are read from a histogram of its logarithm with steps of 0.05.
<folder of run_eval.py> is reports/2026-12-22_hurdle_experiment/eval on branch story/851-runner.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = (2, 6, 12, 18, 24, 36)
EDGES = np.array([0.5, 9.5, 99.5, 999.5, 9999.5])
NAMES = ("0", "1-9", "10-99", "100-999", "1,000-9,999", "10,000+")
LARGE = 3  # the first class of "100 or more"
SHUT_BELOW = np.log(0.2 / 0.8)  # the tested model delivers 0 where the gate's chance is under 0.20
STEPS = np.arange(-40.0, 20.0001, 0.05)


def quantile(counts: np.ndarray, level: float) -> float:
    """exp of the histogram's quantile (the middle of the step it falls in)."""
    at = np.searchsorted(np.cumsum(counts), level * counts.sum())
    return float(np.exp(STEPS[min(at, len(STEPS) - 2)] + 0.025))


def read(record: Path, archive: str, run_eval):
    """Yields (type, start month, cells, draws [36, cells, 16], log mean, gate [16, 36, cells])."""
    listing = subprocess.run(
        ["tar", "--zstd", "-tf", archive], capture_output=True, check=True, text=True
    ).stdout.split()
    prefix = listing[0].split("/")[0]
    record_cells = np.load(record / "cells.npz")["priogrid_id"]
    for od in sorted({n.split("/")[1] for n in listing if "/origin_" in n}):
        for v, target in enumerate(run_eval.TARGETS):
            months, cells, cube = run_eval._draws(archive, prefix, od, target)
            origin = int(months[0]) - 1 - run_eval.FIRST_MONTH
            at = np.searchsorted(record_cells, cells)
            if not np.array_equal(record_cells[at], cells):
                raise ValueError(f"{od}: the record and the draws do not hold the same cells")
            log_mu, gate = [], []
            for k in range(cube.shape[2]):
                with np.load(record / f"origin{origin}_t{k}.npz") as f:
                    log_mu.append(f["log_mu"][:, v][:, at].astype(np.float32))
                    gate.append(f["logit_gate"][:, v][:, at].astype(np.float32))
            yield target, origin, cells, cube, np.stack(log_mu), np.stack(gate)


def main(record, archive, truth, trained_to, eval_dir, out):
    sys.path.insert(0, eval_dir)
    import run_eval

    recorded = pd.read_parquet(truth, columns=list(run_eval.TARGETS)).reset_index()
    seen = recorded[recorded.month_id <= int(trained_to)][list(run_eval.TARGETS)].max()
    hist, count, large, largest = {}, {}, {}, {}
    for target, origin, cells, cube, log_mu, gate in read(Path(record), archive, run_eval):
        draws = np.moveaxis(cube, 2, 0)  # [16, 36, cells], as the record
        # the record's gate is rounded (float16); a draw behind a clearly shut gate means the
        # 16 delivered draws are not in the order of the 16 recorded trajectories
        wrong = int(((draws > 0) & (gate < SHUT_BELOW - 0.05)).sum())
        if wrong:
            raise ValueError(f"{target} origin {origin}: {wrong} draws above 0 behind a shut gate")
        k, m, c = np.unravel_index(draws.argmax(), draws.shape)
        if draws[k, m, c] > largest.get(target, (0,))[0]:
            largest[target] = (float(draws[k, m, c]), origin, int(m) + 1, int(cells[c]))
        for month in MONTHS:
            last = draws[:, month - 2].astype(np.float64)
            log_multiplier = log_mu[:, month - 1].astype(np.float64) - np.log1p(last)
            group = np.digitize(last, EDGES)
            is_open = gate[:, month - 1] >= SHUT_BELOW
            for g in range(len(NAMES)):
                here = group == g
                if not here.any():
                    continue
                key = (target, month, g)
                hist[key] = hist.get(key, 0) + np.histogram(log_multiplier[here], STEPS)[0]
                n, n_open, origins, cell_set = count.get(key, (0, 0, set(), set()))
                cell_set.update(np.unique(np.broadcast_to(cells, here.shape)[here]).tolist())
                count[key] = (
                    n + here.sum(),
                    n_open + is_open[here].sum(),
                    origins | {origin},
                    cell_set,
                )
                if g >= LARGE:
                    large.setdefault((target, month), []).append(
                        np.column_stack([np.log1p(last[here]), log_mu[:, month - 1][here]])
                    )
        print(target, "start month", origin, "read", flush=True)
    rows = []
    for (target, month, g), counts in sorted(hist.items()):
        n, n_open, origins, cell_set = count[(target, month, g)]
        above = counts[STEPS[:-1] >= 0].sum() / counts.sum()
        rows.append(
            {"target": target, "month": month, "last_draw": NAMES[g], "pairs": n,
             "pairs_in_range": counts.sum(), "cells": len(cell_set), "start_months": len(origins),
             "gate_open_share": n_open / n, "multiplier_median": quantile(counts, 0.5),
             "multiplier_q10": quantile(counts, 0.1), "multiplier_q90": quantile(counts, 0.9),
             "share_multiplier_above_1": above}
        )  # fmt: skip
    for (target, month), parts in sorted(large.items()):
        x, z = np.concatenate(parts).astype(np.float64).T
        slope, intercept = np.polyfit(x, z, 1) if len(x) > 2 else (np.nan, np.nan)
        rows.append(
            {"target": target, "month": month, "last_draw": "100+ (line)", "pairs": len(x),
             "slope_b": slope, "intercept_d": intercept}
        )  # fmt: skip
    pd.DataFrame(rows).to_csv(out, index=False)
    for target in run_eval.TARGETS:
        value, origin, month, cell = largest[target]
        print(
            f"{target}: largest delivered draw {value:.0f} (start month {origin}, forecast month"
            f" {month}, cell {cell}); largest recorded value up to month {trained_to}:"
            f" {seen[target]:.0f}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
