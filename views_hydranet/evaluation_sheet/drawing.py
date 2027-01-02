"""The evaluation sheet as a picture. The only part that needs matplotlib.

Grey is the recorded and black is the saved value in every panel. `what` is the word for the saved
values ("body" or "forecast"); it is written into the titles, the labels and the file name.

Figures are built without pyplot, so importing this module sets no global plotting state.
"""

import logging
from pathlib import Path

import numpy as np

from views_hydranet.evaluation_sheet import measures
from views_hydranet.evaluation_sheet.saved_run import month_name

logger = logging.getLogger(__name__)

try:
    import matplotlib
    import matplotlib.patches
    import matplotlib.ticker
    from matplotlib.figure import Figure
except ImportError as error:  # matplotlib is the optional `viz` extra
    err_msg = "the evaluation sheet needs matplotlib: install views-hydranet[viz]"
    logger.error(err_msg)
    raise ImportError(err_msg) from error

NAMES = {
    "lr_sb_best": "state-based violence",
    "lr_ns_best": "non-state violence",
    "lr_os_best": "one-sided violence",
}
KINDS = ("body", "forecast")
MAP_COLOURS = "RdBu_r"  # blue below zero, white at zero, red above
SCALE_WORDS = "colour: sign(x) * log(1 + |x|), ticks in deaths"
OUTSIDE_LAND = "#b9bdc2"
NOT_FINITE = "#111111"
INK = "#1a1a1a"
RECORDED_FILL = "#9aa3ad"
FRAME = "#c4c8cd"


def map_panel(ax, grid, land, limits, rows_shown):
    """One map: zero white, above zero red, below zero blue, not finite black, no land grey.

    Every cell keeps exactly its own colour: the picture is drawn without blending neighbours, so
    a single large cell is as dark as the colour bar says. That needs at least one pixel per cell,
    which the sheet's size gives (a test reads the drawn pixels).
    """
    drawn = measures.signed_log1p(grid)
    finite = np.isfinite(drawn)
    scaled = (np.where(finite, drawn, 0.0) - limits[0]) / (limits[1] - limits[0])
    rgba = matplotlib.colormaps[MAP_COLOURS](scaled)
    rgba[land & ~finite] = matplotlib.colors.to_rgba(NOT_FINITE)
    rgba[~land] = matplotlib.colors.to_rgba(OUTSIDE_LAND)
    top, bottom = rows_shown
    ax.imshow(rgba[top:bottom], interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def zero_panel(ax, recorded, value, what):
    """How many cells are zero: the record as a grey bar, the saved values as a black outline."""
    counts = measures.zero_counts(recorded, value)
    ax.bar(
        [0], [counts["recorded"]], width=0.7, color=RECORDED_FILL,
        label=f"recorded: {counts['recorded']:,} cells",
    )  # fmt: skip
    ax.bar(
        [0], [counts["value"]], width=0.7, fill=False, edgecolor=INK, linewidth=1.9,
        label=f"{what}: {counts['value']:,} cells",
    )  # fmt: skip
    ax.set_xticks([0], labels=["zero"], fontsize=9)
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(0, max(counts["recorded"], counts["value"], 1) * 1.45)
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


def histogram_panel(ax, recorded, value, edges, show_x_label, what):
    """Cells that are not zero, by size: the record as a grey area, the saved values as a line."""
    recorded_counts, recorded_n = measures.nonzero_histogram(recorded, edges)
    value_counts, value_n = measures.nonzero_histogram(value, edges)
    ax.stairs(
        recorded_counts, edges, fill=True, color=RECORDED_FILL,
        label=f"recorded: {recorded_n:,} cells",
    )  # fmt: skip
    ax.stairs(value_counts, edges, color=INK, linewidth=1.9, label=f"{what}: {value_n:,} cells")
    ax.set_yscale("log")
    ax.set_ylim(0.7, None)
    ax.set_xlim(edges[0], edges[-1])
    positions, labels = measures.death_ticks(edges[-1])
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


def table_panel(ax, recorded, value, what):
    """The size table: the number is the count of cells, the shade its share of the column.

    Every cell in the right size group gives 100%, dark, in the framed squares and white in all
    the others.
    """
    rows, counts, totals, shares = measures.size_table(recorded, value)
    groups = range(len(measures.GROUPS))
    shades = matplotlib.colormaps["Purples"]
    gap = 0.12  # sets the zero row and the zero column a little apart

    def place(group):
        return group + (gap if group > 0 else 0.0) - (gap if group < 0 else 0.0)

    for k, j in enumerate(rows):
        for i in groups:
            n, share = int(counts[k, i]), float(shares[k, i])
            ax.add_patch(
                matplotlib.patches.Rectangle(
                    (place(i) - 0.5, place(j) - 0.5), 1, 1, facecolor=shades(0.88 * share),
                    edgecolor=FRAME, linewidth=0.7, zorder=1,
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
                    place(i), place(j) - 0.24, measures.share_text(share),
                    ha="center", va="center", fontsize=9, color=ink, zorder=4,
                )  # fmt: skip
    ax.set_xlim(place(0) - 0.52, place(groups[-1]) + 0.52)
    ax.set_ylim(place(rows[0]) - 0.52, place(groups[-1]) + 0.52)
    ax.set_xticks(
        [place(i) for i in groups],
        labels=[f"{g}\n{t:,} cells" for g, t in zip(measures.GROUPS, totals)], fontsize=9.5,
    )  # fmt: skip
    ax.set_yticks(
        [place(j) for j in rows],
        labels=["below 0" if j == measures.BELOW_ZERO else measures.GROUPS[j] for j in rows],
        fontsize=10,
    )
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_ylabel(f"{what} deaths in the cell", fontsize=10, color=INK)
    ax.set_xlabel("recorded deaths in the cell", fontsize=10, color=INK)
    ax.set_title(
        "where the cells of each column went (framed: right size)", fontsize=12, color=INK
    )


def sheet_title(saved, origin, what):
    """The two lines over the sheet: what it shows, and how to read the colours."""
    first = saved.first_month_id
    return (
        f"{NAMES.get(saved.target, saved.target)} ({saved.target}): recorded and {what.upper()}"
        f" ({'one sample' if saved.samples == 1 else f'mean of {saved.samples} samples'}); "
        f"start month {month_name(first)} (month_id {first}, origin {origin})\n"
        f"{SCALE_WORDS}; zero is white, below zero blue, above zero red, outside land grey; "
        f"in the panels at the right, zero means less than half a death"
    )


def build_sheet(saved, origin, what):
    """The whole sheet of one violence type and start month as a figure; one row per month."""
    if what not in KINDS:
        err_msg = f"what must be one of {KINDS}, not {what!r}"
        logger.error(err_msg)
        raise ValueError(err_msg)
    if not saved.months:
        err_msg = f"{saved.target}: no forecast month to draw"
        logger.error(err_msg)
        raise ValueError(err_msg)
    every = [v for month in saved.months for v in (month.recorded, month.value)]
    limits = measures.colour_limits(every)
    any_below_zero = any(np.any(np.asarray(v, dtype=float) < 0) for v in every)
    edges = measures.histogram_edges(limits, any_below_zero)
    image_rows = np.concatenate([measures.cell_to_rowcol(m.cells)[0] for m in saved.months])
    rows_shown = (
        max(int(image_rows.min()) - 3, 0),
        min(int(image_rows.max()) + 4, measures.HEIGHT),
    )
    ratio = (rows_shown[1] - rows_shown[0]) / measures.WIDTH
    n = len(saved.months)
    map_width, width = 9.3, 34.0
    height = n * (map_width * ratio + 0.9) + 2.7
    top, bottom = 1 - 1.25 / height, 1.0 / height
    hspace = 0.8 / (map_width * ratio)
    fig = Figure(figsize=(width, height))
    maps = fig.add_gridspec(
        n, 2, left=0.008, right=0.008 + 2 * map_width / width + 0.006, bottom=bottom, top=top,
        wspace=0.02, hspace=hspace,
    )  # fmt: skip
    counts = fig.add_gridspec(
        n, 2, left=0.596, right=0.775, bottom=bottom, top=top, hspace=hspace, wspace=0.42,
        width_ratios=[1.15, 2.9],
    )  # fmt: skip
    tables = fig.add_gridspec(n, 1, left=0.815, right=0.993, bottom=bottom, top=top, hspace=hspace)
    histogram_axes = []
    for row, month in enumerate(saved.months):
        land = np.zeros((measures.HEIGHT, measures.WIDTH), dtype=bool)
        land[measures.cell_to_rowcol(month.cells)] = True
        for col, (kind, values) in enumerate((("recorded", month.recorded), (what, month.value))):
            ax = fig.add_subplot(maps[row, col])
            map_panel(ax, measures.to_grid(month.cells, values), land, limits, rows_shown)
            ax.set_title(
                f"{kind}, forecast month {month.forecast_month} ({month_name(month.month_id)})\n"
                f"{measures.summary_text(values)}",
                fontsize=12,
                color=INK,
            )
        zero_panel(fig.add_subplot(counts[row, 0]), month.recorded, month.value, what)
        histogram_ax = fig.add_subplot(counts[row, 1])
        histogram_panel(histogram_ax, month.recorded, month.value, edges, row == n - 1, what)
        histogram_axes.append(histogram_ax)
        table_panel(fig.add_subplot(tables[row, 0]), month.recorded, month.value, what)
    tallest = max(ax.get_ylim()[1] for ax in histogram_axes)
    for ax in histogram_axes:
        ax.set_ylim(0.7, tallest * 4)
    fig.suptitle(sheet_title(saved, origin, what), fontsize=15, color=INK, y=1 - 0.2 / height)
    mappable = matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(*limits), MAP_COLOURS)
    bar = fig.colorbar(
        mappable, cax=fig.add_axes((0.14, 0.42 / height, 0.28, 0.16 / height)),
        orientation="horizontal",
    )  # fmt: skip
    positions, labels = measures.death_ticks(limits[1])
    bar.set_ticks(positions, labels=labels)
    bar.set_label("deaths per cell and month", color=INK)
    return fig


def save_sheet(saved, origin, what, out_dir):
    """Draw one sheet and write it as `sheet_<what>_origin<i>_<target>.png`. Returns the path."""
    fig = build_sheet(saved, origin, what)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"sheet_{what}_origin{origin}_{saved.target}.png"
    fig.savefig(path, dpi=130)
    return path
