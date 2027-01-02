"""The numbers the evaluation sheet shows, computed from plain arrays.

No files are read and nothing is drawn here. `recorded` is always the recorded deaths per cell and
`value` the saved value for the same cells, in the same order.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

HEIGHT, WIDTH = 360, 720  # PRIO-GRID: half-degree cells, rows south to north
ZERO_BELOW = 0.5  # a value counts as zero when it is under half a death, either side of zero
GROUP_EDGES = (ZERO_BELOW, 2.5, 9.5, 99.5)  # a value goes to the group of its nearest whole number
GROUPS = ("0", "1\u20132", "3\u20139", "10\u201399", "100+")
BELOW_ZERO = -1  # the group of a value at or below minus half a death


def signed_log1p(x):
    """sign(x) * log(1 + |x|): the scale the maps and the histogram are drawn on."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def colour_limits(arrays):
    """One (lowest, highest) in drawn units for all arrays given, symmetric around zero."""
    drawn = np.concatenate([np.ravel(signed_log1p(a)) for a in arrays])
    drawn = drawn[np.isfinite(drawn)]
    top = float(np.abs(drawn).max()) if drawn.size else 0.0
    top = top if top > 0 else float(np.log1p(1.0))
    return -top, top


def death_ticks(top):
    """Tick positions in drawn units and their labels in deaths, up to `top` (drawn units)."""
    smallest = 1 if top < np.log1p(100) else 10
    deaths = []
    value = smallest
    while np.log1p(value) <= top * (1 + 1e-9):
        deaths.append(value)
        value *= 10
    ticks = [-d for d in reversed(deaths)] + [0] + deaths
    return signed_log1p(ticks), [f"{t:,}" for t in ticks]


def cell_to_rowcol(cell_ids):
    """PRIO-GRID id -> (image row, image column), north up.

    id = (row - 1) * 720 + col, with row 1 the southernmost and col 1 the westernmost. An id
    outside the grid is an error.
    """
    ids = np.asarray(cell_ids, dtype=np.int64)
    if ids.size and (ids.min() < 1 or ids.max() > HEIGHT * WIDTH):
        err_msg = f"unknown priogrid id: outside 1..{HEIGHT * WIDTH}"
        logger.error(err_msg)
        raise ValueError(err_msg)
    south_row, col = np.divmod(ids - 1, WIDTH)
    return HEIGHT - 1 - south_row, col


def to_grid(cell_ids, values):
    """A 360 x 720 array with each value at its cell; cells that are not given stay NaN."""
    grid = np.full((HEIGHT, WIDTH), np.nan)
    grid[cell_to_rowcol(cell_ids)] = values
    return grid


def is_zero(values):
    """True where a value is under half a death, either side of zero. Not finite is not zero."""
    values = np.asarray(values, dtype=float)
    return np.isfinite(values) & (np.abs(values) < ZERO_BELOW)


def zero_counts(recorded, value):
    """How many cells are zero in the record, and how many in the saved values."""
    return {"recorded": int(is_zero(recorded).sum()), "value": int(is_zero(value).sum())}


def histogram_edges(limits, any_below_zero, bins=40):
    """Shared bin edges in drawn units. They start at zero unless a value is below zero."""
    low = limits[0] if any_below_zero else 0.0
    return np.linspace(low, limits[1], bins + 1)


def nonzero_histogram(values, edges):
    """Cells per bin, of the cells that are finite and not zero; and how many those are."""
    values = np.asarray(values, dtype=float)
    kept = values[np.isfinite(values) & ~is_zero(values)]
    counts, _ = np.histogram(signed_log1p(kept), bins=edges)
    return counts, int(kept.size)


def size_group(values):
    """The size group of each value: 0 is zero, then 1-2, 3-9, 10-99, 100+; BELOW_ZERO if below."""
    values = np.asarray(values, dtype=float)
    return np.where(values <= -ZERO_BELOW, BELOW_ZERO, np.digitize(values, GROUP_EDGES))


def size_table(recorded, value):
    """Cells counted by recorded size group (columns) and the saved value's size group (rows).

    Returns the row groups (lowest first; BELOW_ZERO only if a value is below zero), the counts
    as [row, column], the number of cells in each column, and each count as a share of its
    column. Cells whose saved value is not finite are left out.
    """
    value = np.asarray(value, dtype=float)
    finite = np.isfinite(value)
    across, up = size_group(recorded)[finite], size_group(value)[finite]
    rows = ([BELOW_ZERO] if (up == BELOW_ZERO).any() else []) + list(range(len(GROUPS)))
    counts = np.array(
        [[int(((across == i) & (up == j)).sum()) for i in range(len(GROUPS))] for j in rows]
    )
    totals = np.array([int((across == i).sum()) for i in range(len(GROUPS))])
    shares = counts / np.where(totals > 0, totals, 1)
    return rows, counts, totals, shares


def share_text(share):
    """A share as a whole per cent, never rounded up to 100% or down to 0% when it is not."""
    if 0 < share < 0.01:
        return "<1%"
    if 0.99 < share < 1:
        return ">99%"
    return f"{share:.0%}"


def number(value):
    """A number as text: three figures when small, whole with thousands separators otherwise."""
    if value != 0 and abs(value) < 10:
        return f"{value:.3g}"
    return f"{value:,.0f}"


def summary_text(values):
    """Sum, largest and smallest of the finite values, and how many values are not finite."""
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
