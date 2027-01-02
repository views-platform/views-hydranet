"""Recorded and forecast maps of one start month, drawn from the files a run saves.

    python draw_forecast.py <predictions folder> <recorded parquet> <out dir> [--origin i]

One picture per violence type. The package is not changed; see README.md.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TARGETS = ("lr_sb_best", "lr_ns_best", "lr_os_best")
NAMES = {
    "lr_sb_best": "state-based violence",
    "lr_ns_best": "non-state violence",
    "lr_os_best": "one-sided violence",
}
HEIGHT, WIDTH = 360, 720
FORECAST_MONTHS = (1, 12, 24, 36)
SCALE_WORDS = "colour: sign(x) * log(1 + |x|), ticks in deaths"
OUTSIDE_LAND = "#b9bdc2"
NOT_FINITE = "#111111"
INK = "#1a1a1a"


def signed_log1p(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def colour_limits(arrays):
    """One (vmin, vmax) in drawn units for every panel given, symmetric around zero."""
    drawn = np.concatenate([np.ravel(signed_log1p(a)) for a in arrays])
    drawn = drawn[np.isfinite(drawn)]
    top = float(np.abs(drawn).max()) if drawn.size else 0.0
    top = top if top > 0 else float(np.log1p(1.0))
    return -top, top


def death_ticks(top):
    """Colour bar positions (drawn units) and their labels (deaths)."""
    smallest = 1 if top < np.log1p(100) else 10
    deaths = []
    value = smallest
    while np.log1p(value) <= top * (1 + 1e-9):
        deaths.append(value)
        value *= 10
    ticks = [-d for d in reversed(deaths)] + [0] + deaths
    return signed_log1p(ticks), [f"{t:,}" for t in ticks]


def number(value):
    if value != 0 and abs(value) < 10:
        return f"{value:.3g}"
    return f"{value:,.0f}"


def stats_text(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size:
        text = (
            f"sum {number(finite.sum())}, largest {number(finite.max())}, "
            f"smallest {number(finite.min())} deaths"
        )
    else:
        text = "no finite value"
    bad = values.size - finite.size
    return text + (f", {bad:,} not finite (black)" if bad else "")


def cell_to_rowcol(cell_ids):
    """PRIO-GRID id -> (image row, image column), north up.

    id = (row - 1) * 720 + col, with row 1 the southernmost and col 1 the westernmost.
    """
    ids = np.asarray(cell_ids, dtype=np.int64)
    if ids.size and (ids.min() < 1 or ids.max() > HEIGHT * WIDTH):
        raise ValueError(f"unknown priogrid id: outside 1..{HEIGHT * WIDTH}")
    south_row, col = np.divmod(ids - 1, WIDTH)
    return HEIGHT - 1 - south_row, col


def to_grid(cell_ids, values):
    """A 360 x 720 array; cells that are not given stay NaN."""
    grid = np.full((HEIGHT, WIDTH), np.nan)
    grid[cell_to_rowcol(cell_ids)] = values
    return grid


def forecast_for(time, unit, y_pred, month):
    """Cells and forecast of one month, the mean over the passes (columns of y_pred)."""
    keep = np.flatnonzero(time == month)
    values = np.asarray(y_pred[keep], dtype=float)
    return unit[keep], values.reshape(len(keep), -1).mean(axis=1)


def recorded_for(frame, target, month, cells):
    """Recorded deaths of one month for exactly these cells. Missing values are an error."""
    at_month = frame[frame["month_id"] == month].set_index("priogrid_id")[target]
    values = at_month.reindex(cells).to_numpy(dtype=float)
    missing = int(np.isnan(values).sum())
    if missing:
        raise ValueError(
            f"no recorded {target} for {missing} of {len(cells)} cells in month_id {month}"
        )
    return values


def month_name(month_id):
    years, month = divmod(int(month_id) - 1, 12)
    return f"{1980 + years}-{month + 1:02d}"


def read_recorded(path, months):
    table = pq.read_table(
        path,
        columns=["month_id", "priogrid_id", *TARGETS],
        filters=[("month_id", "in", [int(m) for m in months])],
    )
    frame = table.to_pandas()
    if "month_id" not in frame.columns:
        frame = frame.reset_index()
    return pd.DataFrame(frame)


def _map_panel(ax, grid, land, limits, extent_rows):
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad(NOT_FINITE)
    drawn = signed_log1p(grid)
    shown = np.ma.array(np.where(np.isfinite(drawn), drawn, 0.0), mask=land & ~np.isfinite(drawn))
    rgba = cmap((np.clip(shown.filled(0.0), *limits) - limits[0]) / (limits[1] - limits[0]))
    rgba[shown.mask] = matplotlib.colors.to_rgba(NOT_FINITE)
    rgba[~land] = matplotlib.colors.to_rgba(OUTSIDE_LAND)
    top, bottom = extent_rows
    ax.imshow(rgba[top:bottom], interpolation="antialiased", interpolation_stage="rgba")
    ax.set_xticks([])
    ax.set_yticks([])
    return cmap


def draw_one(target, origin, horizons, panels, first_month, out_dir):
    """panels[i] = (cells, recorded values, forecast values) of horizons[i]."""
    limits = colour_limits([v for _, recorded, forecast in panels for v in (recorded, forecast)])
    all_rows = np.concatenate([cell_to_rowcol(cells)[0] for cells, _, _ in panels])
    extent = (max(int(all_rows.min()) - 3, 0), min(int(all_rows.max()) + 4, HEIGHT))
    ratio = (extent[1] - extent[0]) / WIDTH
    n = len(horizons)
    height = n * (9 * ratio + 0.7) + 1.7
    fig, axes = plt.subplots(n, 2, figsize=(19.5, height), squeeze=False)
    fig.subplots_adjust(
        left=0.01, right=0.915, bottom=0.01, top=1 - 1.25 / height, wspace=0.02,
        hspace=0.5 / (9 * ratio),
    )  # fmt: skip
    for row, (horizon, (cells, recorded, forecast)) in enumerate(zip(horizons, panels)):
        land = np.zeros((HEIGHT, WIDTH), dtype=bool)
        land[cell_to_rowcol(cells)] = True
        month = first_month + horizon - 1
        for col, (kind, values) in enumerate((("recorded", recorded), ("forecast", forecast))):
            ax = axes[row, col]
            cmap = _map_panel(ax, to_grid(cells, values), land, limits, extent)
            ax.set_title(
                f"{kind}, forecast month {horizon} ({month_name(month)})\n{stats_text(values)}",
                fontsize=12,
                color=INK,
            )
    fig.suptitle(
        f"{NAMES.get(target, target)} ({target}): recorded (left) and forecast (right), "
        f"start month {month_name(first_month)} (month_id {first_month}, origin {origin})\n"
        f"{SCALE_WORDS}; zero is white, below zero blue, above zero red, outside land grey",
        fontsize=15,
        color=INK,
        y=1 - 0.2 / height,
    )
    mappable = matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(*limits), cmap)
    bar = fig.colorbar(mappable, cax=fig.add_axes((0.93, 0.2, 0.014, 0.6)))
    positions, labels = death_ticks(limits[1])
    bar.set_ticks(positions, labels=labels)
    bar.set_label("deaths per cell and month", color=INK)
    path = Path(out_dir) / f"forecast_origin{origin}_{target}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def draw(predictions, recorded, out_dir, origin=0):
    folder = Path(predictions) / f"origin_{origin}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    written = []
    for target in TARGETS:
        ids = np.load(folder / target / "identifiers.npz")
        time, unit = ids["time"], ids["unit"]
        y_pred = np.load(folder / target / "y_pred.npy", mmap_mode="r")
        if len(y_pred) != len(time):
            raise ValueError(f"{target}: {len(y_pred)} predictions for {len(time)} identifiers")
        first = int(time.min())
        horizons = [h for h in FORECAST_MONTHS if np.any(time == first + h - 1)]
        frame = read_recorded(recorded, [first + h - 1 for h in horizons])
        panels = []
        for horizon in horizons:
            month = first + horizon - 1
            cells, forecast = forecast_for(time, unit, y_pred, month)
            panels.append((cells, recorded_for(frame, target, month, cells), forecast))
        written.append(draw_one(target, origin, horizons, panels, first, out_dir))
        print(written[-1])
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="the predictions_<run type>_<time> folder")
    parser.add_argument("recorded", help="parquet of recorded deaths")
    parser.add_argument("out_dir")
    parser.add_argument("--origin", type=int, default=0, help="which start month (0 = first)")
    args = parser.parse_args(argv)
    draw(args.predictions, args.recorded, args.out_dir, args.origin)


if __name__ == "__main__":
    main()
