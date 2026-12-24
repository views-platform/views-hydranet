"""Score one run's forecast and its references with every score of PLAN.md section 6.

    python score_run.py <draws.tar.zst> <deaths.parquet> <record folder> <first month> <out>

The recorded deaths must be the file the run itself downloaded. `first month` is the first month
of the test period: 457 for calibration, 505 for validation. The levels come from the 48 months
before it, so no scored month sets them. Writes one row per forecast, type,
origin and month to `rows.csv`, and the levels to `levels.json`. References, all with 16 draws
where they have draws: persistence (the last known month), the mean of the last 12 months, and
conflictology (16 months picked at random from the cell's own last 36).
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoring as sc  # noqa: E402

TARGETS = ("lr_sb_best", "lr_ns_best", "lr_os_best")
HISTORY, LEVEL_MONTHS, FIRST_MONTH = 36, 48, 121


class Recorded:
    """Recorded deaths by month and cell, read in pieces to save memory."""

    def __init__(self, path: str, first_month: int):
        file, kept = pq.ParquetFile(path), []
        for i in range(file.num_row_groups):
            t = file.read_row_group(i, columns=["month_id", "priogrid_id", *TARGETS])
            use = t["month_id"].to_numpy() >= first_month
            kept.append(np.column_stack([t[c].to_numpy()[use] for c in t.column_names]))
        table = np.concatenate(kept)
        self.months, m = np.unique(table[:, 0].astype(int), return_inverse=True)
        self.cells, c = np.unique(table[:, 1].astype(int), return_inverse=True)
        if len(table) != len(self.months) * len(self.cells):
            raise ValueError("the recorded deaths are not one value per month and cell")
        self.values = np.full((3, len(self.months), len(self.cells)), np.nan)
        for k in range(3):
            self.values[k, m, c] = table[:, 2 + k]
        if np.isnan(self.values).any():
            raise ValueError("a recorded value is missing")

    def get(self, k: int, months: np.ndarray, cells: np.ndarray) -> np.ndarray:
        m, c = np.searchsorted(self.months, months), np.searchsorted(self.cells, cells)
        found = (m < len(self.months)).all() and (c < len(self.cells)).all()
        if not found or (self.months[m] != months).any() or (self.cells[c] != cells).any():
            raise ValueError("the forecast has a month or cell without recorded deaths")
        return self.values[k][np.ix_(m, c)]


def forecasts(archive: str):
    """Each origin and type of the draws archive, reading it once from start to end:
    (target, months, cells, draws [month, cell, draw])."""
    reader = subprocess.Popen(["zstd", "-dc", archive], stdout=subprocess.PIPE)
    waiting: dict[tuple[str, str], dict] = {}
    with tarfile.open(fileobj=reader.stdout, mode="r|") as tar:
        for member in tar:
            parts = Path(member.name).parts
            if len(parts) < 3 or parts[-2] not in TARGETS:
                continue
            if parts[-1] not in ("identifiers.npz", "y_pred.npy"):
                continue
            key = (parts[-3], parts[-2])
            waiting.setdefault(key, {})[parts[-1]] = np.load(
                io.BytesIO(tar.extractfile(member).read())
            )
            if len(waiting[key]) == 2:
                ids, y = waiting[key]["identifiers.npz"], waiting.pop(key)["y_pred.npy"]
                months, m = np.unique(ids["time"], return_inverse=True)
                cells, c = np.unique(ids["unit"], return_inverse=True)
                if len(y) != len(months) * len(cells):
                    raise ValueError(f"{key}: not one row per month and cell")
                cube = np.full((len(months), len(cells), y.shape[1]), np.nan, np.float32)
                cube[m, c] = y
                if np.isnan(cube).any():
                    raise ValueError(f"{key}: a month and cell is missing")
                yield key[1], months, cells, cube
    if reader.wait() or waiting:
        raise ValueError(f"the archive ended early; incomplete: {sorted(waiting)}")


def gate_of(record: str, origin: int, k: int, cells: np.ndarray, draws: int) -> np.ndarray:
    """The gate's chance per month and cell, averaged over the draws."""
    known = np.load(Path(record) / "cells.npz")["priogrid_id"]
    at = np.searchsorted(known, cells)
    if not np.array_equal(known[at], cells):
        raise ValueError("the record lacks a forecast cell")
    total = 0.0
    for t in range(draws):
        logit = np.load(Path(record) / f"origin{origin}_t{t}.npz")["logit_gate"][:, k][:, at]
        total = total + 1 / (1 + np.exp(-logit.astype(np.float64)))
    return total / draws


def score_month(draws: np.ndarray, y: np.ndarray, levels: dict, rng) -> dict:
    mean, row = draws.mean(axis=1), {}
    for name, level in levels.items():
        row[f"n_{name}"] = int((y >= level).sum())
        row[f"ap_{name}"] = sc.ap_star(y >= level, mean)
        # the same with cells ranked by the forecast's own chance of reaching the level
        row[f"apc_{name}"] = sc.ap_star(y >= level, (draws >= level).mean(axis=1))
        per_cell = sc.threshold_crps(draws, y, level)
        row[f"crps_{name}"] = float(per_cell.mean())
        row[f"crps_top100_{name}"], row[f"crps_cells_{name}"] = sc.concentration(per_cell, y)
        stated = sc.reliability((draws >= level).mean(axis=1), y >= level, rng)
        row |= {f"{part}_{name}": stated[part] for part in ("mcb", "dsc", "unc", "mcb_floor")}
    row["resolution_70"] = sc.resolution(y, mean)[2]
    return row | sc.firing_and_size(draws, y)


def references(history: np.ndarray, months: int, draws: int, rng) -> dict[str, np.ndarray]:
    """The same forecast for every month. `history` is [36 months, cell], the latest last."""
    n = history.shape[1]
    point = {"persistence": history[-1], "mean_12_months": history[-12:].mean(axis=0)}
    made = {k: np.broadcast_to(v[None, :, None], (months, n, draws)) for k, v in point.items()}
    pick = rng.integers(len(history), size=(months, n, draws))
    return made | {"conflictology": history[pick, np.arange(n)[None, :, None]]}


def main(archive: str, deaths: str, record: str, first_month: int, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recorded = Recorded(deaths, first_month - LEVEL_MONTHS)
    print("cell-months with deaths:", (recorded.values > 0).sum(axis=(1, 2)).tolist(), flush=True)
    levels, rows = {}, []
    for target, months, cells, cube in forecasts(archive):
        k, last = TARGETS.index(target), int(months[0]) - 1
        if last + 1 < first_month:
            raise ValueError(f"a forecast starts in month {last + 1}, before {first_month}")
        if target not in levels:
            before = np.arange(first_month - LEVEL_MONTHS, first_month)
            levels[target] = sc.levels(recorded.get(k, before, cells))
        y = recorded.get(k, months, cells)
        history = recorded.get(k, np.arange(last - HISTORY + 1, last + 1), cells)
        rng = np.random.default_rng([k, last])
        arms = {"model": cube, **references(history, len(months), cube.shape[2], rng)}
        gate = gate_of(record, last - FIRST_MONTH, k, cells, cube.shape[2])
        for t in range(len(months)):
            for arm, draws in arms.items():
                row = {"arm": arm, "target": target, "origin": last - FIRST_MONTH, "step": t + 1}
                row |= score_month(np.asarray(draws[t], np.float64), y[t], levels[target], rng)
                rows.append(row)
            stated = sc.reliability(gate[t], y[t] > 0, rng, repeats=50)
            row = {"arm": "gate", "target": target, "origin": last - FIRST_MONTH, "step": t + 1}
            row |= {f"{part}_any": stated[part] for part in ("mcb", "dsc", "unc", "mcb_floor")}
            row["activation_ratio"] = stated["stated"] / stated["recorded"]
            row |= {f"ap_{n}": sc.ap_star(y[t] >= v, gate[t]) for n, v in levels[target].items()}
            row["resolution_70"] = sc.resolution(y[t], gate[t])[2]
            rows.append(row)
        print(f"scored {target}, last known month {last}", flush=True)
        pd.DataFrame(rows).to_csv(out / "rows.csv", index=False)
    (out / "levels.json").write_text(json.dumps(levels, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    main(*sys.argv[1:4], int(sys.argv[4]), sys.argv[5])
