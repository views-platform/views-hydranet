"""Read a run's saved forecasts for all 36 forecast months and compare them with the record.

    python read_36.py <predictions folder> <recorded parquet> <out dir>

Writes `rows.csv` (one row per violence type, forecast month, start month, source and statistic;
nothing is pooled) and `SUMMARY.md` (median and range over the start months). README.md says what
each statistic means. The saved values are read as deaths: no logarithm is undone here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TARGETS = ("lr_sb_best", "lr_ns_best", "lr_os_best")
SOURCES = ("forecast", "copy_last_month", "zero")
N_MONTHS = 36
# Deaths in the last known month: lower edge included, upper edge not.
CLASSES = {"100_999": (100, 1000), "1000_plus": (1000, np.inf)}
NO_CELLS = "no cells"
NO_DEATHS = "recorded sum is zero"


# ---------------------------------------------------------------- statistics, over arrays


def typical_share(estimate: np.ndarray, recorded: np.ndarray) -> float:
    """exp(mean(log(1+estimate) - log(1+recorded))); an estimate below zero counts as zero."""
    return float(np.exp(np.mean(np.log1p(np.maximum(estimate, 0)) - np.log1p(recorded))))


def class_statistics(estimate, recorded, last_known) -> list[tuple]:
    """(statistic, value, note) for the two classes, set by the last known month."""
    rows = []
    for name, (low, high) in CLASSES.items():
        members = (last_known >= low) & (last_known < high)
        rows.append((f"cells_{name}", int(members.sum()), ""))
        if not members.any():
            for s in ("typical_share", "below_zero", "summed_share"):
                rows.append((f"{s}_{name}", None, NO_CELLS))
            continue
        e, r = estimate[members], recorded[members]
        rows.append((f"typical_share_{name}", typical_share(e, r), ""))
        rows.append((f"below_zero_{name}", int((e < 0).sum()), ""))
        if r.sum() > 0:
            rows.append((f"summed_share_{name}", float(e.sum() / r.sum()), ""))
        else:
            rows.append((f"summed_share_{name}", None, NO_DEATHS))
    return rows


def all_cell_statistics(estimate, recorded, raw_range) -> list[tuple]:
    """(statistic, value, note) over every cell; `raw_range` is over the single passes."""
    below = estimate < 0
    return [
        ("smallest_estimate", float(estimate.min()), ""),
        ("largest_estimate", float(estimate.max()), ""),
        ("smallest_raw_value", float(raw_range[0]), ""),
        ("largest_raw_value", float(raw_range[1]), ""),
        ("sum_estimates", float(estimate.sum()), ""),
        ("sum_negative_part", float(estimate[below].sum()), ""),
        ("estimates_below_zero", int(below.sum()), ""),
        ("recorded_sum", float(recorded.sum()), ""),
        ("recorded_largest", float(recorded.max()), ""),
    ]


def brier_statistics(chance, recorded) -> list[tuple]:
    """Brier score of the saved chance, and of the month's own share of cells with deaths."""
    event = (recorded > 0).astype(float)
    return [
        ("brier_chance_of_deaths", float(np.mean((chance - event) ** 2)), ""),
        ("brier_base_rate", float(np.mean((event.mean() - event) ** 2)), ""),
    ]


# ---------------------------------------------------------------- reading


def read_saved(folder: Path) -> tuple:
    """(months, cells, mean, smallest, largest) of one saved target.

    `y_pred.npy` is (rows, passes); `identifiers.npz` gives the month (`time`) and the cell
    (`unit`) of each row. The last three results are months x cells, over the passes, ordered by
    identifier.
    """
    with np.load(folder / "identifiers.npz") as ids:
        time, unit = ids["time"].astype(np.int64), ids["unit"].astype(np.int64)
    y = np.load(folder / "y_pred.npy", mmap_mode="r")
    if y.ndim != 2 or len(y) != len(time) or len(y) != len(unit) or y.shape[1] < 1:
        raise ValueError(f"{folder}: y_pred {y.shape} does not fit {len(time)} identifiers")
    months, cells = np.unique(time), np.unique(unit)
    if len(months) != N_MONTHS or months[-1] - months[0] != N_MONTHS - 1:
        raise ValueError(f"{folder}: expected {N_MONTHS} consecutive months, found {months}")
    order = np.lexsort((unit, time))
    shape = (N_MONTHS, len(cells))
    if (
        len(y) != N_MONTHS * len(cells)
        or (time[order].reshape(shape) != months[:, None]).any()
        or (unit[order].reshape(shape) != cells).any()
    ):
        raise ValueError(f"{folder}: a cell does not appear exactly once per month")
    low, high = y.min(axis=1), y.max(axis=1)
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise ValueError(f"{folder}: some saved values are not finite")
    mean = y.mean(axis=1, dtype=np.float64)
    return months, cells, *(a[order].reshape(shape) for a in (mean, low, high))


def read_recorded(parquet: Path, first: int, last: int) -> pd.DataFrame:
    """Recorded deaths of the months first..last, indexed by (month_id, priogrid_id)."""
    keys = ["month_id", "priogrid_id"]
    table = pq.read_table(
        parquet,
        columns=[*keys, *TARGETS],
        filters=[("month_id", ">=", first), ("month_id", "<=", last)],
    )
    frame = table.to_pandas(ignore_metadata=True).set_index(keys)
    if frame.index.has_duplicates:
        raise ValueError(f"{parquet}: a (month, cell) pair is recorded twice")
    return frame


def recorded_at(record: pd.Series, months: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Months x cells of recorded deaths, found by identifier. A missing one raises."""
    wanted = pd.MultiIndex.from_product([months, cells])
    values = record.reindex(wanted).to_numpy(dtype=np.float64)
    missing = np.isnan(values)
    if missing.any():
        raise ValueError(
            f"{record.name}: {int(missing.sum())} forecast cell-months have no recorded value; "
            f"the first is (month, cell) {wanted[missing.argmax()]}"
        )
    if (values < 0).any():
        raise ValueError(f"{record.name}: recorded deaths below zero")
    return values.reshape(len(months), len(cells))


def chance_folder(origin: Path, target: str) -> Path:
    return origin / target.replace("lr_", "by_", 1)


def read_run(predictions: Path, parquet: Path) -> pd.DataFrame:
    """All rows of one run. One start month and one violence type are in memory at a time."""
    origins = sorted(predictions.glob("origin_*"), key=lambda p: int(p.name.split("_")[1]))
    if not origins:
        raise ValueError(f"{predictions}: no origin_<i> folders")
    saved = {chance_folder(o, t).is_dir() for o in origins for t in TARGETS}
    if len(saved) > 1:
        raise ValueError(f"{predictions}: the chance of deaths is saved for some folders only")
    (has_chance,) = saved

    rows, seen, record = [], {}, None
    for origin in origins:
        for target in TARGETS:
            months, cells, estimate, low, high = read_saved(origin / target)
            start = int(months[0])
            if target == TARGETS[0]:
                if start in seen:
                    raise ValueError(f"{origin} and {seen[start]} have the same start month")
                seen[start] = origin
                record = read_recorded(parquet, start - 1, int(months[-1]))
            elif seen.get(start) != origin:
                raise ValueError(f"{origin}: the violence types have different start months")
            deaths = recorded_at(record[target], np.arange(start - 1, start + N_MONTHS), cells)
            last_known, recorded = deaths[0], deaths[1:]
            chance = None
            if has_chance:
                c_months, c_cells, chance, c_low, c_high = read_saved(
                    chance_folder(origin, target)
                )
                if not (np.array_equal(c_months, months) and np.array_equal(c_cells, cells)):
                    raise ValueError(f"{origin}/{target}: the chance is for other cells or months")
                if c_low.min() < 0 or c_high.max() > 1:
                    raise ValueError(f"{origin}/{target}: a chance is not a number from 0 to 1")
            for m in range(N_MONTHS):
                for source in SOURCES:
                    if source == "forecast":
                        x, raw = estimate[m], (low[m].min(), high[m].max())
                    else:
                        x = last_known if source == "copy_last_month" else np.zeros(len(cells))
                        raw = (x.min(), x.max())
                    statistics = class_statistics(x, recorded[m], last_known)
                    statistics += all_cell_statistics(x, recorded[m], raw)
                    if source == "forecast" and chance is not None:
                        statistics += brier_statistics(chance[m], recorded[m])
                    rows += [(target, m + 1, start, source, *s) for s in statistics]
        print(f"read {origin.name}: first forecast month {start}, {len(cells)} cells", flush=True)
    columns = "violence_type forecast_month start_month source statistic value note".split()
    frame = pd.DataFrame(rows, columns=columns)
    # Whole numbers and empty values in one column: float, with an empty field for "no value".
    frame["value"] = frame["value"].astype(float)
    return frame


# ---------------------------------------------------------------- summary


def _number(x: float) -> str:
    return f"{x:,.0f}" if 1000 <= abs(x) < 1e12 else f"{x:.3g}"


def _percent(x: float) -> str:
    return _number(100 * x) + "%"


def _cell(rows: pd.DataFrame, show) -> str:
    """Median [smallest, largest] over start months, with how many of them had a number."""
    values = rows["value"].dropna()
    notes = ", ".join(sorted(set(rows["note"]) - {""}))
    if values.empty:
        return notes
    text = f"{show(values.median())} [{show(values.min())}, {show(values.max())}]"
    if len(values) < len(rows):
        text += f" ({len(values)} of {len(rows)} start months; others: {notes})"
    return text


def _table(rows: pd.DataFrame, columns: list[tuple]) -> list[str]:
    """One line per forecast month. A column is (heading, source, statistic, number format)."""
    lines = [
        "| forecast month | " + " | ".join(c[0] for c in columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    groups = dict(list(rows.groupby(["source", "statistic", "forecast_month"])))
    for m in range(1, N_MONTHS + 1):
        cells = [_cell(groups[source, stat, m], show) for _, source, stat, show in columns]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return lines


def summary(rows: pd.DataFrame) -> str:
    starts = sorted(int(s) for s in rows["start_month"].unique())
    has_chance = (rows["statistic"] == "brier_chance_of_deaths").any()
    lines = [
        "# Forecasts against the record, for all 36 forecast months",
        "",
        f"Each entry is the median over the {len(starts)} start months and, in brackets, the "
        f"smallest and the largest. Start months (first forecast month): {starts}. "
        "The single values are in `rows.csv`.",
        "",
        "In the typical share an estimate below zero counts as zero deaths; the number of such "
        "estimates is beside it. All other statistics use the estimates as they are.",
        "",
    ]
    if not has_chance:
        lines += ["The chance of deaths was not saved, so there is no Brier score.", ""]
    for target in TARGETS:
        sub = rows[rows["violence_type"] == target]
        lines += [f"## {target}", ""]

        def by_source(statistic, show, extra=(), sub=sub):
            columns = [(s, s, statistic, show) for s in SOURCES]
            return [f"### {statistic}", "", *_table(sub, columns + list(extra)), ""]

        for name in CLASSES:
            below = ("forecast: below zero", "forecast", f"below_zero_{name}", _number)
            lines += by_source(f"typical_share_{name}", _percent, [below])
            lines += by_source(f"summed_share_{name}", _percent)
        for statistic in (
            "smallest_estimate",
            "largest_estimate",
            "smallest_raw_value",
            "largest_raw_value",
            "sum_estimates",
            "sum_negative_part",
            "estimates_below_zero",
        ):
            lines += by_source(statistic, _number)
        same = [*(f"cells_{name}" for name in CLASSES), "recorded_sum", "recorded_largest"]
        lines += ["### recorded deaths and number of cells (the same for every source)", ""]
        lines += [*_table(sub, [(s, "forecast", s, _number) for s in same]), ""]
        if has_chance:
            brier = ("brier_chance_of_deaths", "brier_base_rate")
            lines += ["### Brier score of the chance of deaths", ""]
            lines += [*_table(sub, [(s, "forecast", s, _number) for s in brier]), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("predictions", type=Path, help="folder that holds origin_<i>/")
    parser.add_argument("recorded", type=Path, help="parquet with the recorded deaths")
    parser.add_argument("out", type=Path, help="folder for rows.csv and SUMMARY.md")
    args = parser.parse_args(argv)
    rows = read_run(args.predictions, args.recorded)
    args.out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out / "rows.csv", index=False)
    (args.out / "SUMMARY.md").write_text(summary(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
