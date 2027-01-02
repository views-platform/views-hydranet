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
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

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
ZERO_BELOW = 0.5  # a value counts as zero when it is less than half a death, either side of 0
GROUP_EDGES = (ZERO_BELOW, 2.5, 9.5, 99.5)  # a value goes to the group of its nearest whole number
GROUPS = ("0", "1\u20132", "3\u20139", "10\u201399", "100+")
BELOW_ZERO = -1  # the group of a value at or below minus half a death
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


def is_zero(values):
    """True where a value is under half a death, either side of zero. Not finite is not zero."""
    values = np.asarray(values, dtype=float)
    return np.isfinite(values) & (np.abs(values) < ZERO_BELOW)


def nonzero_histogram(values, edges):
    """Cells per bin, of the cells that are finite and NOT zero; and how many those are."""
    values = np.asarray(values, dtype=float)
    kept = values[np.isfinite(values) & ~is_zero(values)]
    counts, _ = np.histogram(signed_log1p(kept), bins=edges)
    return counts, int(kept.size)


def zero_counts(recorded, forecast):
    """How many cells are zero in each, and the deaths the value's zero cells hold together."""
    forecast = np.asarray(forecast, dtype=float)
    value_zero = is_zero(forecast)
    return {
        "recorded_zero": int(is_zero(recorded).sum()),
        "value_zero": int(value_zero.sum()),
        "value_zero_sum": float(forecast[value_zero].sum()),
    }


def _zero_panel(ax, recorded, forecast, what):
    """How many cells are zero: the record as a grey bar, the saved values as a black outline."""
    counts = zero_counts(recorded, forecast)
    ax.bar(
        [0], [counts["recorded_zero"]], width=0.7, color=RECORDED_FILL,
        label=f"recorded: {counts['recorded_zero']:,} cells",
    )  # fmt: skip
    ax.bar(
        [0], [counts["value_zero"]], width=0.7, fill=False, edgecolor=INK, linewidth=1.9,
        label=f"{what}: {counts['value_zero']:,} cells",
    )  # fmt: skip
    ax.set_xticks([0], labels=["zero"], fontsize=9)
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(0, max(counts["recorded_zero"], counts["value_zero"], 1) * 1.45)
    ax.tick_params(axis="y", labelsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylabel("number of cells", fontsize=10, color=INK)
    ax.legend(
        loc="upper left", bbox_to_anchor=(0.04, 1.0), borderaxespad=0.0, fontsize=9,
        frameon=False, handlelength=1.2,
    )  # fmt: skip
    ax.set_title("cells that are zero", fontsize=12, color=INK)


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


def size_group(values):
    """The size group of each value: 0 is zero, then 1-2, 3-9, 10-99, 100+; BELOW_ZERO if below."""
    values = np.asarray(values, dtype=float)
    return np.where(values <= -ZERO_BELOW, BELOW_ZERO, np.digitize(values, GROUP_EDGES))


def size_table(recorded, forecast):
    """Cells counted by recorded size group (columns) and the saved value's size group (rows).

    Returns the row groups (lowest first; BELOW_ZERO only if a value is below zero), the counts
    as [row, column], the number of cells in each column, and each count as a share of its
    column. Cells whose saved value is not finite are left out; the map title counts those.
    """
    forecast = np.asarray(forecast, dtype=float)
    finite = np.isfinite(forecast)
    across, up = size_group(recorded)[finite], size_group(forecast)[finite]
    rows = ([BELOW_ZERO] if (up == BELOW_ZERO).any() else []) + list(range(len(GROUPS)))
    counts = np.array(
        [[int(((across == i) & (up == j)).sum()) for i in range(len(GROUPS))] for j in rows]
    )
    totals = np.array([int((across == i).sum()) for i in range(len(GROUPS))])
    shares = counts / np.where(totals > 0, totals, 1)
    return rows, counts, totals, shares


def _table_panel(ax, recorded, forecast, what):
    """The size table: the number is the count of cells, the shade its share of the column.

    Every cell in the right size group gives 100%, dark, in the framed squares and white in all
    the others.
    """
    rows, counts, totals, shares = size_table(recorded, forecast)
    shades = matplotlib.colormaps["Purples"]
    gap = 0.12  # sets the zero row and the zero column a little apart

    def place(group):
        return group + (gap if group > 0 else 0.0) - (gap if group < 0 else 0.0)

    for k, j in enumerate(rows):
        for i in range(len(GROUPS)):
            n, share = int(counts[k, i]), float(shares[k, i])
            ax.add_patch(
                matplotlib.patches.Rectangle(
                    (place(i) - 0.5, place(j) - 0.5), 1, 1, facecolor=shades(0.88 * share),
                    edgecolor="#c4c8cd", linewidth=0.7, zorder=1,
                )
            )  # fmt: skip
            if i == j:
                ax.add_patch(
                    matplotlib.patches.Rectangle(
                        (place(i) - 0.47, place(j) - 0.47), 0.94, 0.94, fill=False,
                        edgecolor=INK, linewidth=2.2, zorder=3,
                    )
                )  # fmt: skip
            ink = "white" if share > 0.55 else (INK if n else "#a8adb3")
            ax.text(
                place(i), place(j) + 0.1, f"{n:,}", ha="center", va="center", fontsize=13,
                color=ink, zorder=4,
            )  # fmt: skip
            if n:
                ax.text(
                    place(i), place(j) - 0.24, "<1%" if share < 0.005 else f"{share:.0%}",
                    ha="center", va="center", fontsize=9, color=ink, zorder=4,
                )  # fmt: skip
    ax.set_xlim(place(0) - 0.52, place(len(GROUPS) - 1) + 0.52)
    ax.set_ylim(place(rows[0]) - 0.52, place(len(GROUPS) - 1) + 0.52)
    ax.set_xticks(
        [place(i) for i in range(len(GROUPS))],
        labels=[f"{g}\n{t:,} cells" for g, t in zip(GROUPS, totals)], fontsize=9.5,
    )  # fmt: skip
    ax.set_yticks(
        [place(j) for j in rows],
        labels=["below 0" if j == BELOW_ZERO else GROUPS[j] for j in rows], fontsize=10,
    )  # fmt: skip
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_ylabel(f"{what} deaths in the cell", fontsize=10, color=INK)
    ax.set_xlabel("recorded deaths in the cell", fontsize=10, color=INK)
    ax.set_title(
        "where the cells of each column went (framed: right size)", fontsize=12, color=INK
    )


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
    hists = fig.add_gridspec(
        n, 2, left=0.596, right=0.775, bottom=bottom, top=top, hspace=hspace, wspace=0.42,
        width_ratios=[1.15, 2.9],
    )  # fmt: skip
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
        _zero_panel(fig.add_subplot(hists[row, 0]), recorded, forecast, what)
        hist_ax = fig.add_subplot(hists[row, 1])
        _histogram_panel(hist_ax, recorded, forecast, edges, row == n - 1, what)
        histogram_axes.append(hist_ax)
        place_ax = fig.add_subplot(places[row, 0])
        _table_panel(place_ax, recorded, forecast, what)
    tallest = max(ax.get_ylim()[1] for ax in histogram_axes)
    for ax in histogram_axes:
        ax.set_ylim(0.7, tallest * 4)
    fig.suptitle(
        f"{NAMES.get(target, target)} ({target}): recorded and {what.upper()}; "
        f"start month {month_name(first_month)} (month_id {first_month}, origin {origin})\n"
        f"{SCALE_WORDS}; zero is white, below zero blue, above zero red, outside land grey; "
        f"in the panels at the right, zero means less than half a death",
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
