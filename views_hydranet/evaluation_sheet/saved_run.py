"""What enters the evaluation sheet: the files a run saved, and the recorded deaths.

A run saves, per start month `i` and violence type, the folder
`<predictions folder>/origin_<i>/<target>/` with `identifiers.npz` (`time` = month_id, `unit` =
priogrid id, one entry per row) and `y_pred.npy` (rows = cells x forecast months, columns =
samples). The recorded deaths are a parquet file with a month_id, a priogrid id and one column per
target.

Nothing is guessed. The reading stops with an error when a folder is missing, rows do not
match, a month is missing between the first and the last, a cell is saved twice in a month, or a
cell does not have exactly one recorded value that is a finite number of deaths, zero or more.

One thing the files cannot show: if a run did not save its first forecast month, the second month
is taken for the first.

Arrays only: the parquet file is read with pyarrow into numpy arrays. No pandas, no geopandas.
"""

import logging
from pathlib import Path
from typing import NamedTuple

import numpy as np

from views_hydranet.utils.grid_naming import grid_id_col

logger = logging.getLogger(__name__)

TARGETS = ("lr_sb_best", "lr_ns_best", "lr_os_best")
FORECAST_MONTHS = (1, 12, 24, 36)


class MonthValues(NamedTuple):
    """One forecast month of one violence type: the same cells on both sides."""

    forecast_month: int  # 1 = the first month forecast
    month_id: int
    cells: np.ndarray  # priogrid ids
    recorded: np.ndarray  # recorded deaths per cell
    value: np.ndarray  # saved value per cell, the mean over the samples


class SavedValues(NamedTuple):
    """Everything the sheet of one violence type and start month is drawn from."""

    target: str
    first_month_id: int
    samples: int  # how many samples the mean is taken over; 1 for a point forecast
    months: list  # of MonthValues, in the order of FORECAST_MONTHS


def month_name(month_id):
    """VIEWS month_id as year-month; month_id 1 is 1980-01."""
    years, month = divmod(int(month_id) - 1, 12)
    return f"{1980 + years}-{month + 1:02d}"


def values_for_month(time, unit, y_pred, month_id):
    """Cells and saved value of one month: the mean over the samples (the columns of y_pred)."""
    keep = np.flatnonzero(time == month_id)
    values = np.asarray(y_pred[keep], dtype=float)
    return unit[keep], values.reshape(len(keep), -1).mean(axis=1)


def read_recorded(path, target, month_ids):
    """The recorded deaths of one target in these months, as three arrays of equal length.

    Returns {"month_id", "cell", "deaths"}: one entry per cell and month in the file.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as error:  # pyarrow comes with the `viz` extra
        err_msg = "reading the recorded deaths needs pyarrow: install views-hydranet[viz]"
        logger.error(err_msg)
        raise ImportError(err_msg) from error

    names = pq.read_schema(path).names
    if target not in names or "month_id" not in names:
        err_msg = f"the recorded file {path} has no column {target}, or no month_id"
        logger.error(err_msg)
        raise ValueError(err_msg)
    grid = grid_id_col(names)
    table = pq.read_table(
        path,
        columns=["month_id", grid, target],
        filters=[("month_id", "in", [int(m) for m in month_ids])],
    )
    return {
        "month_id": table.column("month_id").to_numpy(),
        "cell": table.column(grid).to_numpy(),
        "deaths": table.column(target).to_numpy().astype(float),
    }


def recorded_for(recorded, month_id, cells):
    """Recorded deaths of one month for exactly these cells, in their order.

    An error if a cell has no recorded value, a missing one, or more than one, or if a recorded
    value is below zero or not finite.
    """
    at_month = recorded["month_id"] == month_id
    known, deaths = recorded["cell"][at_month], recorded["deaths"][at_month]
    if np.unique(known).size != known.size:
        err_msg = f"month_id {month_id}: a cell has more than one recorded value"
        logger.error(err_msg)
        raise ValueError(err_msg)
    cells = np.asarray(cells)
    values = np.full(cells.size, np.nan)
    if known.size:
        order = np.argsort(known)
        known, deaths = known[order], deaths[order]
        place = np.minimum(np.searchsorted(known, cells), known.size - 1)
        values = np.where(known[place] == cells, deaths[place], np.nan)
    missing = int(np.isnan(values).sum())
    if missing:
        err_msg = f"no recorded value for {missing} of {cells.size} cells in month_id {month_id}"
        logger.error(err_msg)
        raise ValueError(err_msg)
    impossible = int((~np.isfinite(values) | (values < 0)).sum())
    if impossible:
        err_msg = (
            f"{impossible} recorded values in month_id {month_id} are below zero or not finite"
        )
        logger.error(err_msg)
        raise ValueError(err_msg)
    return values


def read_saved_values(predictions, recorded, origin, target, forecast_months=FORECAST_MONTHS):
    """Read one violence type of one start month, with the recorded deaths for the same cells."""
    folder = Path(predictions) / f"origin_{origin}" / target
    if not folder.is_dir():
        err_msg = f"no saved values for {target}: {folder} does not exist"
        logger.error(err_msg)
        raise FileNotFoundError(err_msg)
    identifiers = np.load(folder / "identifiers.npz")
    time, unit = identifiers["time"], identifiers["unit"]
    y_pred = np.load(folder / "y_pred.npy", mmap_mode="r")
    if len(y_pred) != len(time):
        err_msg = f"{target}: {len(y_pred)} rows of values for {len(time)} identifiers"
        logger.error(err_msg)
        raise ValueError(err_msg)
    samples = int(np.prod(y_pred.shape[1:]))
    if time.size == 0 or samples == 0:
        err_msg = f"{target}: nothing saved ({time.size} rows, {samples} samples per row)"
        logger.error(err_msg)
        raise ValueError(err_msg)
    first, saved_months = int(time.min()), np.unique(time)
    if saved_months.size != int(time.max()) - first + 1:
        err_msg = f"{target}: a month is missing between month_id {first} and {int(time.max())}"
        logger.error(err_msg)
        raise ValueError(err_msg)
    present = [h for h in forecast_months if first + h - 1 <= int(time.max())]
    deaths = read_recorded(recorded, target, [first + h - 1 for h in present])
    months = []
    for forecast_month in present:
        month_id = first + forecast_month - 1
        cells, value = values_for_month(time, unit, y_pred, month_id)
        if np.unique(cells).size != cells.size:
            err_msg = f"{target}: a cell is saved more than once in month_id {month_id}"
            logger.error(err_msg)
            raise ValueError(err_msg)
        months.append(
            MonthValues(
                forecast_month, month_id, cells, recorded_for(deaths, month_id, cells), value
            )
        )
    return SavedValues(target, first, samples, months)
