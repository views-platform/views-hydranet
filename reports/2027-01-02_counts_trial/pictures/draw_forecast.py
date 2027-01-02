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
RECORDED_FILL = "#9aa3ad"
STRIP = (-1.55, -0.45)  # where cells without recorded deaths are drawn, left of the axis
SPREAD = 0.1  # random spread of the dots, in drawn units
KINDS = ("body", "gate", "forecast")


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


def histogram_edges(limits, any_below_zero, bins=40):
    """Shared bin edges in drawn units. Starts at zero unless a value is below zero."""
    low = limits[0] if any_below_zero else 0.0
    return np.linspace(low, limits[1], bins + 1)


def nonzero_histogram(values, edges):
    """Cells per bin, of the cells that are finite and NOT exactly zero; and how many those are."""
    values = np.asarray(values, dtype=float)
    kept = values[np.isfinite(values) & (values != 0)]
    counts, _ = np.histogram(signed_log1p(kept), bins=edges)
    return counts, int(kept.size)


def _histogram_panel(ax, recorded, forecast, edges, show_x_label, what):
    rec_counts, rec_n = nonzero_histogram(recorded, edges)
    fc_counts, fc_n = nonzero_histogram(forecast, edges)
    ax.stairs(
        rec_counts, edges, fill=True, color=RECORDED_FILL, label=f"recorded: {rec_n:,} cells"
    )
    ax.stairs(fc_counts, edges, color=INK, linewidth=1.9, label=f"{what}: {fc_n:,} cells")
    ax.set_yscale("log")
    ax.set_ylim(0.7, None)
    ax.set_xlim(edges[0], edges[-1])
    positions, labels = death_ticks(edges[-1])
    keep = [i for i, p in enumerate(positions) if p >= edges[0] - 1e-9]
    ax.set_xticks([positions[i] for i in keep], labels=[labels[i] for i in keep], fontsize=9)
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(True, which="major", color="#d9dce0", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylabel("number of cells", fontsize=10, color=INK)
    if show_x_label:
        ax.set_xlabel("deaths per cell and month", fontsize=10, color=INK)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.set_title("cells that are not zero, by size", fontsize=12, color=INK)


def cell_by_cell_counts(recorded, forecast):
    """Counts of cells: with deaths; of those, value zero; none recorded but value not zero."""
    recorded, forecast = np.asarray(recorded, float), np.asarray(forecast, float)
    none = recorded == 0
    return {
        "with_deaths": int((~none).sum()),
        "with_deaths_value_zero": int((~none & (forecast == 0)).sum()),
        "none_recorded_value_not_zero": int((none & (forecast != 0)).sum()),
    }


def dot_positions(recorded, forecast, rng):
    """Where each cell's dot goes, in drawn units, and which cells get a dot.

    Across: the recorded deaths; cells with none recorded are spread over the strip STRIP at the
    left. Up: the saved value, sign kept. A cell with none recorded AND a value of exactly zero
    gets no dot (there are tens of thousands). A little random spread keeps equal cells apart.
    """
    recorded, forecast = np.asarray(recorded, float), np.asarray(forecast, float)
    x, y = signed_log1p(recorded), signed_log1p(forecast)
    none = recorded == 0
    shown = np.isfinite(y) & ~(none & (forecast == 0))
    x = np.where(none, rng.uniform(*STRIP, x.size), x + rng.uniform(-SPREAD, SPREAD, x.size))
    y = np.where(forecast == 0, rng.uniform(-SPREAD, SPREAD, y.size), y)
    return x, y, shown


def _cell_by_cell_panel(ax, recorded, forecast, edges, show_x_label, what):
    """One dot per cell: recorded size across, saved value up, the diagonal is "right size"."""
    top, low = edges[-1], edges[0]
    x, y, shown = dot_positions(recorded, forecast, np.random.default_rng(0))
    counts = cell_by_cell_counts(recorded, forecast)
    ax.axvspan(STRIP[0] - 0.1, STRIP[1] + 0.1, color="#eef0f2", zorder=0, linewidth=0)
    ax.plot([0, top], [0, top], color=INK, linewidth=1.2, zorder=1)
    ax.scatter(
        x[shown], y[shown], s=11, color=INK, alpha=0.35, linewidths=0, zorder=2, rasterized=True
    )
    ax.annotate(
        "on the line: right size", (top * 0.8, top * 0.8), xytext=(-8, 2), ha="right",
        textcoords="offset points", fontsize=9.5, color=INK,
    )  # fmt: skip
    ax.text(
        STRIP[0] - 0.05, top * 0.985,
        f"no deaths recorded,\n{what} not zero:\n{counts['none_recorded_value_not_zero']:,} cells",
        ha="left", va="top", fontsize=9.5, color=INK,
    )  # fmt: skip
    ax.text(
        top * 0.99, top * 0.5,
        f"below the line: too low\n(zero in {counts['with_deaths_value_zero']:,} "
        f"of {counts['with_deaths']:,} cells with deaths)",
        ha="right", va="center", fontsize=9.5, color=INK,
    )  # fmt: skip
    ax.set_xlim(STRIP[0] - 0.1, top)
    ax.set_ylim(low if low < 0 else -0.25, top)
    positions, labels = death_ticks(top)
    above = [i for i, p in enumerate(positions) if p > 0]
    ax.set_xticks(
        [float(np.mean(STRIP)), float(signed_log1p(1))] + [positions[i] for i in above],
        labels=["none", "1"] + [labels[i] for i in above], fontsize=9,
    )  # fmt: skip
    keep = [i for i, p in enumerate(positions) if p >= low - 1e-9]
    ax.set_yticks([positions[i] for i in keep], labels=[labels[i] for i in keep], fontsize=9)
    ax.grid(True, color="#d9dce0", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylabel(f"{what}: deaths in the cell", fontsize=10, color=INK)
    if show_x_label:
        ax.set_xlabel("recorded deaths in the same cell", fontsize=10, color=INK)
    ax.set_title("cell by cell: one dot is one cell", fontsize=12, color=INK)


def draw_one(target, origin, horizons, panels, first_month, out_dir, what="kind not stated"):
    """panels[i] = (cells, recorded values, forecast values) of horizons[i]."""
    every = [v for _, recorded, forecast in panels for v in (recorded, forecast)]
    limits = colour_limits(every)
    any_below_zero = any(np.any(np.asarray(v, dtype=float) < 0) for v in every)
    edges = histogram_edges(limits, any_below_zero)
    all_rows = np.concatenate([cell_to_rowcol(cells)[0] for cells, _, _ in panels])
    extent = (max(int(all_rows.min()) - 3, 0), min(int(all_rows.max()) + 4, HEIGHT))
    ratio = (extent[1] - extent[0]) / WIDTH
    n = len(horizons)
    map_width = 9.3
    height = n * (map_width * ratio + 0.9) + 2.7
    width = 34.0
    top, bottom = 1 - 1.25 / height, 1.0 / height
    hspace = 0.8 / (map_width * ratio)
    fig = plt.figure(figsize=(width, height))
    maps = fig.add_gridspec(n, 2, left=0.008, right=0.008 + 2 * map_width / width + 0.006,
                            bottom=bottom, top=top, wspace=0.02, hspace=hspace)  # fmt: skip
    hists = fig.add_gridspec(n, 1, left=0.593, right=0.775, bottom=bottom, top=top, hspace=hspace)
    places = fig.add_gridspec(n, 1, left=0.815, right=0.993, bottom=bottom, top=top, hspace=hspace)
    histogram_axes = []
    for row, (horizon, (cells, recorded, forecast)) in enumerate(zip(horizons, panels)):
        land = np.zeros((HEIGHT, WIDTH), dtype=bool)
        land[cell_to_rowcol(cells)] = True
        month = first_month + horizon - 1
        for col, (kind, values) in enumerate((("recorded", recorded), (what, forecast))):
            ax = fig.add_subplot(maps[row, col])
            cmap = _map_panel(ax, to_grid(cells, values), land, limits, extent)
            ax.set_title(
                f"{kind}, forecast month {horizon} ({month_name(month)})\n{stats_text(values)}",
                fontsize=12,
                color=INK,
            )
        hist_ax = fig.add_subplot(hists[row, 0])
        _histogram_panel(hist_ax, recorded, forecast, edges, row == n - 1, what)
        histogram_axes.append(hist_ax)
        place_ax = fig.add_subplot(places[row, 0])
        _cell_by_cell_panel(place_ax, recorded, forecast, edges, row == n - 1, what)
    tallest = max(ax.get_ylim()[1] for ax in histogram_axes)
    for ax in histogram_axes:
        ax.set_ylim(0.7, tallest * 4)
    fig.suptitle(
        f"{NAMES.get(target, target)} ({target}): recorded and {what.upper()}; "
        f"start month {month_name(first_month)} (month_id {first_month}, origin {origin})\n"
        f"{SCALE_WORDS}; zero is white, below zero blue, above zero red, outside land grey",
        fontsize=15,
        color=INK,
        y=1 - 0.2 / height,
    )
    mappable = matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(*limits), cmap)
    bar = fig.colorbar(
        mappable, cax=fig.add_axes((0.14, 0.42 / height, 0.28, 0.16 / height)),
        orientation="horizontal",
    )  # fmt: skip
    positions, labels = death_ticks(limits[1])
    bar.set_ticks(positions, labels=labels)
    bar.set_label("deaths per cell and month", color=INK)
    path = Path(out_dir) / f"forecast_origin{origin}_{target}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def draw(predictions, recorded, out_dir, origin=0, what="kind not stated"):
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
        written.append(draw_one(target, origin, horizons, panels, first, out_dir, what))
        print(written[-1])
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="the predictions_<run type>_<time> folder")
    parser.add_argument("recorded", help="parquet of recorded deaths")
    parser.add_argument("out_dir")
    parser.add_argument("--origin", type=int, default=0, help="which start month (0 = first)")
    parser.add_argument(
        "--what", required=True, choices=KINDS,
        help="what the saved lr_ values are: the body alone, the gate, or the full forecast",
    )  # fmt: skip
    args = parser.parse_args(argv)
    draw(args.predictions, args.recorded, args.out_dir, args.origin, args.what)


if __name__ == "__main__":
    main()
