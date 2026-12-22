"""Score one HydraNet calibration run with the hurdle evaluation (story F3, #842).

    conda run --no-capture-output -n views-hydranet-env python run_eval.py \
        <run_folder> <truth_parquet> <out_dir>

`run_folder` holds `draws/predictions_calibration_*_lr.tar.zst` (per origin and type:
`identifiers.npz` with `time`, `unit`, and `y_pred.npy` of shape (rows, S)) and, if the run set
`dump_body_mean`, `body_mean_calibration_*/bodymean_origin<o>.npz` (`mu` T,n_reg,H,W and
`gate` T,H,W,n_cls). One origin and one type is unpacked at a time, in memory.

Writes `rows.csv` (one row per origin, step and type) and `REPORT.md` (per type: step 1-36 as
rows, the median and range over the 13 origins beside each other; per-origin tables follow).
"""

from __future__ import annotations

import glob
import io
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hurdle_eval import match_cells, score_origin  # noqa: E402

TARGETS = ("lr_sb_best", "lr_ns_best", "lr_os_best")
FIRST_MONTH = 121  # origin o has last known month 121 + o (calibration partition)
GRID_H = 360


def _member(archive: str, name: str) -> io.BytesIO:
    out = subprocess.run(["tar", "--zstd", "-xOf", archive, name], capture_output=True, check=True)
    return io.BytesIO(out.stdout)


def _draws(archive: str, prefix: str, origin_dir: str, target: str):
    """(months, cells, draws array (T, N, S)) from one archived origin and type."""
    ids = np.load(_member(archive, f"{prefix}/{origin_dir}/{target}/identifiers.npz"))
    y = np.load(_member(archive, f"{prefix}/{origin_dir}/{target}/y_pred.npy"))
    months, t_idx = np.unique(ids["time"], return_inverse=True)
    cells, c_idx = np.unique(ids["unit"], return_inverse=True)
    if len(months) * len(cells) != len(y):
        raise ValueError(f"{origin_dir}/{target}: rows {len(y)} != months x cells")
    cube = np.full((len(months), len(cells), y.shape[1]), np.nan, dtype=np.float32)
    cube[t_idx, c_idx] = y
    if np.isnan(cube).any():
        raise ValueError(f"{origin_dir}/{target}: some (month, cell) pairs are missing")
    return months, cells, cube


def _truth(path: str):
    df = pd.read_parquet(path, columns=[*TARGETS, "row", "col"]).reset_index()
    cells = np.sort(df["priogrid_id"].unique())
    months = np.sort(df["month_id"].unique())
    ci = np.searchsorted(cells, df["priogrid_id"].to_numpy())
    mi = np.searchsorted(months, df["month_id"].to_numpy())
    cubes = {}
    for t in TARGETS:
        c = np.full((len(months), len(cells)), np.nan)
        c[mi, ci] = df[t].to_numpy()
        cubes[t] = c
    rc = df.drop_duplicates("priogrid_id").set_index("priogrid_id").loc[cells, ["row", "col"]]
    row, col = rc["row"].to_numpy(), rc["col"].to_numpy()
    if not (np.all(row == np.round(row)) and np.all(col == np.round(col))):
        raise ValueError("row/col in the truth file are not whole numbers")
    row, col = row.astype(np.int64), col.astype(np.int64)
    hw = (GRID_H - 1 - (row - 1), col - 1)  # north-up flip (volume_handler.py:339)
    return months, cells, cubes, hw


def main(run_folder: str, truth_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    archive = glob.glob(f"{run_folder}/draws/predictions_calibration_*_lr.tar.zst")
    if len(archive) != 1:
        raise ValueError(f"expected one draws archive, found {archive}")
    archive = archive[0]
    names = subprocess.run(
        ["tar", "--zstd", "-tf", archive], capture_output=True, check=True, text=True
    ).stdout.split()
    prefix = names[0].split("/")[0]
    origin_dirs = sorted(
        {n.split("/")[1] for n in names if "/origin_" in n}, key=lambda s: int(s.split("_")[1])
    )
    body_files = {
        int(re.search(r"origin(\d+)", f).group(1)): f
        for f in glob.glob(f"{run_folder}/body_mean_calibration_*/bodymean_origin*.npz")
    }
    t_months, t_cells, truth, (H, W) = _truth(truth_path)
    rows = []
    for od in origin_dirs:
        body = None
        for k, target in enumerate(TARGETS):
            months, cells, cube = _draws(archive, prefix, od, target)
            last_known = int(months[0]) - 1
            origin = last_known - FIRST_MONTH
            ti = match_cells(cells, t_cells)
            mi = np.searchsorted(t_months, months)
            if not np.array_equal(t_months[mi], months):
                raise ValueError(f"{od}: forecast months missing from the truth file")
            history_months = np.arange(last_known - 11, last_known + 1)
            hi = np.searchsorted(t_months, history_months)
            if hi.max() >= len(t_months) or not np.array_equal(t_months[hi], history_months):
                raise ValueError(f"{od}: history months missing from the truth file")
            y = truth[target][mi][:, ti]
            hist = truth[target][hi][:, ti]
            if np.isnan(y).any() or np.isnan(hist).any():
                raise ValueError(f"{od}/{target}: recorded values missing")
            gbm = gp = None
            if origin in body_files:
                if body is None:
                    body = np.load(body_files[origin])
                    if int(body["origin"]) != origin:
                        raise ValueError(f"{body_files[origin]} holds origin {body['origin']}")
                h, w = H[ti], W[ti]
                gp = body["gate"][:, h, w, k]
                gbm = gp * body["mu"][:, k, h, w]
            rows += score_origin(
                cube.astype(np.float64),
                y,
                hist,
                origin=origin,
                target=target,
                gated_body_mean=gbm,
                gate_prob=gp,
            )
            print(f"scored {od} (origin {origin}) {target}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "rows.csv", index=False)
    _report(df, out / "REPORT.md", run_folder)


_REPORT_COLUMNS = (
    "world_ratio",
    "world_body_mean_ratio",
    "level_top10_ratio",
    "level_next90_ratio",
    "level_other_active_ratio",
    "level_quiet_forecast",
    "lastmonth_gt100_ratio",
    "exceed_100_forecast",
    "exceed_100_recorded",
    "ap_draws",
    "ap_gate",
    "crps_events",
    "pit_noncalibration_events",
)


def _report(df: pd.DataFrame, path: Path, run_folder: str) -> None:
    cols = [c for c in _REPORT_COLUMNS if c in df.columns]
    lines = [
        f"# Hurdle evaluation of `{run_folder}`",
        "",
        "Every value is per step and per type. Each cell shows the median over the "
        f"{df['origin'].nunique()} origins and, in brackets, their range. The per-origin "
        "rows are in `rows.csv` and in the appendix.",
        "",
    ]
    for target in TARGETS:
        sub = df[df["target"] == target]
        lines += [
            f"## {target}",
            "",
            "| step | " + " | ".join(cols) + " |",
            "|---|" + "---|" * len(cols),
        ]
        for step, g in sub.groupby("step"):
            cells = [f"{g[c].median():.3g} [{g[c].min():.3g}, {g[c].max():.3g}]" for c in cols]
            lines.append(f"| {step} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Appendix: every origin", ""]
    for target in TARGETS:
        for origin, g in df[df["target"] == target].groupby("origin"):
            lines += [
                f"### {target}, origin {origin}",
                "",
                "| step | " + " | ".join(cols) + " |",
                "|---|" + "---|" * len(cols),
            ]
            for _, r in g.iterrows():
                lines.append(f"| {r['step']} | " + " | ".join(f"{r[c]:.3g}" for c in cols) + " |")
            lines.append("")
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
