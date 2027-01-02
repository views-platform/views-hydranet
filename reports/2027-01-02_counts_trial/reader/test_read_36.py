"""Tests of read_36.py, written before it. Small made-up arrays in the real folder layout."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_36  # noqa: E402

TYPES = ("lr_sb_best", "lr_ns_best", "lr_os_best")
STARTS = (505, 506, 507)
N_MONTHS = 36
# Not sorted and with gaps: a position can never stand in for an identifier.
CELLS = np.array([900, 17, 430, 62356, 88, 301])
# Last-month class of each cell: 100-999, 1000+, 100-999, 1000+, few deaths, none.
LEVELS = np.array([200.0, 1500.0, 600.0, 9000.0, 7.0, 0.0])
HIGH = [0, 2]
VERY_HIGH = [1, 3]


def recorded_value(target: str, month: int) -> np.ndarray:
    """Deaths in CELLS. Different for every type and month; no cell leaves its class."""
    return LEVELS + (LEVELS > 0) * (10 * TYPES.index(target) + (month - 500))


def recorded_constant(target: str, month: int) -> np.ndarray:
    return LEVELS.copy()


class Run:
    """A made-up run. `estimates[start, target]` is months x cells; edit it, then write()."""

    def __init__(self, tmp_path: Path, recorded=recorded_value, passes: int = 4):
        self.tmp, self.passes = tmp_path, passes
        self.record = {
            (m, t): recorded(t, m).astype(float)
            for m in range(min(STARTS) - 3, max(STARTS) + N_MONTHS)
            for t in TYPES
        }
        self.estimates = {
            (s, t): np.stack([self.record[m, t] for m in range(s, s + N_MONTHS)])
            for s in STARTS
            for t in TYPES
        }
        self.chance: dict = {}
        self.order = np.arange(len(CELLS) * N_MONTHS)  # row order in the forecast files
        self.shuffle_values_only = False
        self.drop_record: tuple | None = None

    def write(self):
        folder = self.tmp / "predictions_validation_20270102_000000"
        # The package writes cell by cell, the months of one cell after each other.
        unit = np.repeat(CELLS, N_MONTHS)
        for i, start in enumerate(STARTS):
            time = np.tile(np.arange(start, start + N_MONTHS), len(CELLS))
            for t in TYPES:
                self._save(folder / f"origin_{i}" / t, time, unit, self.estimates[start, t], 1.0)
                if self.chance:
                    name = "by_" + t[3:]
                    chance = self.chance[start, t]
                    self._save(folder / f"origin_{i}" / name, time, unit, chance, 0.01)
        frame = pd.DataFrame(
            [
                {"month_id": m, "priogrid_id": c, **{t: self.record[m, t][j] for t in TYPES}}
                for m in sorted({m for m, _ in self.record})
                for j, c in enumerate(CELLS)
            ]
        )
        if self.drop_record:
            m, c = self.drop_record
            frame = frame[~((frame["month_id"] == m) & (frame["priogrid_id"] == c))]
        parquet = self.tmp / "recorded.parquet"
        frame.sort_values(["month_id", "priogrid_id"]).set_index(
            ["month_id", "priogrid_id"]
        ).to_parquet(parquet)
        return folder, parquet

    def _save(self, path: Path, time, unit, months_by_cells, spread):
        path.mkdir(parents=True)
        # The passes differ from each other; only their mean is the estimate.
        offsets = np.linspace(-spread, spread, self.passes) if self.passes > 1 else np.zeros(1)
        y = (months_by_cells.T.reshape(-1, 1) + offsets).astype(np.float32)
        ids = slice(None) if self.shuffle_values_only else self.order
        np.save(path / "y_pred.npy", y[self.order])
        np.savez(
            path / "identifiers.npz",
            time=time[ids].astype(np.int32),
            unit=unit[ids].astype(np.int32),
        )

    def read(self) -> pd.DataFrame:
        folder, parquet = self.write()
        out = self.tmp / "out"
        assert read_36.main([str(folder), str(parquet), str(out)]) == 0
        self.summary = (out / "SUMMARY.md").read_text()
        return pd.read_csv(out / "rows.csv", keep_default_na=False, na_values=[""])


def pick(rows, statistic, source="forecast", **where):
    got = rows[(rows["statistic"] == statistic) & (rows["source"] == source)]
    for column, value in where.items():
        got = got[got[column] == value]
    assert len(got) > 0, (statistic, source, where)
    return got


SHARES = [f"{s}_{c}" for s in ("typical_share", "summed_share") for c in ("100_999", "1000_plus")]


def test_one_row_per_type_month_start_source_statistic(tmp_path):
    rows = Run(tmp_path).read()
    key = ["violence_type", "forecast_month", "start_month", "source", "statistic"]
    assert not rows.duplicated(key).any()
    assert set(rows["source"]) == {"forecast", "copy_last_month", "zero"}
    assert set(rows["forecast_month"]) == set(range(1, 37))
    assert set(rows["start_month"]) == set(STARTS)
    for (_, _), g in rows.groupby(["source", "statistic"]):
        assert len(g) == len(TYPES) * N_MONTHS * len(STARTS)


def test_perfect_forecast_is_100_percent_everywhere(tmp_path):
    rows = Run(tmp_path).read()
    for s in SHARES:
        np.testing.assert_allclose(pick(rows, s)["value"].astype(float), 1.0, rtol=1e-6)
    assert (pick(rows, "cells_100_999")["value"] == 2).all()
    assert (pick(rows, "cells_1000_plus")["value"] == 2).all()


def test_a_tenth_of_recorded_gives_10_percent_summed_share(tmp_path):
    run = Run(tmp_path)
    run.estimates = {k: v / 10 for k, v in run.estimates.items()}
    rows = run.read()
    for s in SHARES[2:]:
        np.testing.assert_allclose(pick(rows, s)["value"].astype(float), 0.1, rtol=1e-6)


def test_every_statistic_against_numbers_worked_out_here(tmp_path):
    run = Run(tmp_path)
    estimate = np.array([50.0, 700.0, 1200.0, 3000.0, -4.0, -6.0])
    run.estimates[506, "lr_ns_best"][4] = estimate  # forecast month 5, calendar month 510
    rows = run.read()
    rec = recorded_value("lr_ns_best", 510)
    last = recorded_value("lr_ns_best", 505)
    at = dict(violence_type="lr_ns_best", forecast_month=5, start_month=506)

    def value(statistic, source="forecast"):
        (v,) = pick(rows, statistic, source, **at)["value"]
        return float(v)

    for name, members in (("100_999", HIGH), ("1000_plus", VERY_HIGH)):
        for source, x in (("forecast", estimate), ("copy_last_month", last), ("zero", 0 * last)):
            typical = math.exp(
                sum(math.log(1 + x[j]) - math.log(1 + rec[j]) for j in members) / len(members)
            )
            assert value(f"typical_share_{name}", source) == pytest.approx(typical, rel=1e-6)
            summed = sum(x[j] for j in members) / sum(rec[j] for j in members)
            assert value(f"summed_share_{name}", source) == pytest.approx(summed, rel=1e-6)
    assert value("smallest_estimate") == pytest.approx(-6)
    assert value("largest_estimate") == pytest.approx(3000)
    assert value("smallest_raw_value") == pytest.approx(-7)  # the passes lie 1 to each side
    assert value("largest_raw_value") == pytest.approx(3001)
    assert value("sum_estimates") == pytest.approx(estimate.sum())
    assert value("sum_negative_part") == pytest.approx(-10)
    assert value("estimates_below_zero") == 2
    assert value("recorded_sum") == pytest.approx(rec.sum())
    assert value("recorded_largest") == pytest.approx(rec.max())
    assert value("sum_estimates", "copy_last_month") == pytest.approx(last.sum())
    assert value("largest_estimate", "zero") == 0


@pytest.mark.parametrize(
    "where",
    [
        {"violence_type": "lr_ns_best"},
        {"forecast_month": 17},
        {"start_month": 506},
        {"violence_type": "lr_os_best", "forecast_month": 36, "start_month": 507},
        {"violence_type": "lr_sb_best", "forecast_month": 1, "start_month": 505},
    ],
)
def test_an_error_shows_only_where_it_was_placed(tmp_path, where):
    run = Run(tmp_path)
    for (start, t), v in run.estimates.items():
        if where.get("violence_type", t) == t and where.get("start_month", start) == start:
            month = where.get("forecast_month")
            v[slice(None) if month is None else month - 1] *= 0.5
    rows = run.read()
    for s in SHARES:
        got = pick(rows, s)
        placed = np.ones(len(got), dtype=bool)
        for column, value in where.items():
            placed &= (got[column] == value).to_numpy()
        value = got["value"].astype(float).to_numpy()
        assert placed.any()
        np.testing.assert_allclose(value[placed], 0.5, rtol=0.01)
        np.testing.assert_allclose(value[~placed], 1.0, rtol=1e-6)


def test_copy_last_month_is_100_percent_on_a_constant_series(tmp_path):
    rows = Run(tmp_path, recorded=recorded_constant).read()
    for s in SHARES:
        np.testing.assert_allclose(
            pick(rows, s, "copy_last_month")["value"].astype(float), 1.0, rtol=1e-12
        )


def test_copy_uses_the_month_before_the_start_for_all_36_months(tmp_path):
    rows = Run(tmp_path).read()
    for start in STARTS:
        got = pick(rows, "sum_estimates", "copy_last_month", start_month=start)
        for t, g in got.groupby("violence_type"):
            np.testing.assert_allclose(
                g["value"].astype(float), recorded_value(t, start - 1).sum()
            )


def test_a_negative_estimate_is_counted_lowers_the_sum_and_is_not_hidden(tmp_path):
    run = Run(tmp_path)
    run.estimates[505, "lr_sb_best"][2, VERY_HIGH[0]] = -500.0
    rows = run.read()
    at = dict(violence_type="lr_sb_best", forecast_month=3, start_month=505)
    rec = recorded_value("lr_sb_best", 507)

    def value(statistic):
        return float(pick(rows, statistic, **at)["value"].iloc[0])

    a, b = VERY_HIGH
    assert value("below_zero_1000_plus") == 1
    assert value("below_zero_100_999") == 0
    assert value("estimates_below_zero") == 1
    assert value("sum_negative_part") == pytest.approx(-500)
    assert value("smallest_estimate") == pytest.approx(-500)
    assert value("summed_share_1000_plus") == pytest.approx((rec[b] - 500) / (rec[a] + rec[b]))
    # In the typical share the estimate counts as zero deaths.
    assert value("typical_share_1000_plus") == pytest.approx(math.exp(-math.log1p(rec[a]) / 2))
    assert pick(rows, "estimates_below_zero")["value"].astype(float).sum() == 1


def test_one_negative_pass_shows_in_the_raw_minimum_only(tmp_path):
    rows = Run(tmp_path).read()  # the cell without deaths: passes from -1 to 1, mean 0
    np.testing.assert_allclose(pick(rows, "smallest_raw_value")["value"].astype(float), -1)
    np.testing.assert_allclose(
        pick(rows, "smallest_estimate")["value"].astype(float), 0, atol=1e-6
    )


@pytest.mark.parametrize("month", [504, 520], ids=["last known month", "forecast month"])
def test_a_forecast_cell_without_a_recorded_value_raises(tmp_path, month):
    run = Run(tmp_path)
    run.drop_record = (month, 301)
    with pytest.raises(ValueError, match="no recorded value"):
        run.read()


def test_an_empty_recorded_value_raises(tmp_path):
    run = Run(tmp_path)
    run.record[520, "lr_os_best"][3] = np.nan
    with pytest.raises(ValueError, match="no recorded value"):
        run.read()


def test_recorded_deaths_below_zero_raise(tmp_path):
    run = Run(tmp_path)
    run.record[520, "lr_os_best"][3] = -1
    with pytest.raises(ValueError, match="below zero"):
        run.read()


def test_shuffling_rows_with_their_identifiers_changes_nothing(tmp_path):
    runs = []
    for name in ("plain", "shuffled"):
        (tmp_path / name).mkdir()
        run = Run(tmp_path / name)
        for (_, _), v in run.estimates.items():
            v *= np.array([0.5, 0.7, 1.3, 0.2, -1.0, 1.0])
        run.chance = {k: np.clip(v / 9999, 0.1, 0.9) for k, v in run.estimates.items()}
        if name == "shuffled":
            np.random.default_rng(0).shuffle(run.order)
        runs.append(run.read())
    pd.testing.assert_frame_equal(*runs, rtol=1e-12)


def test_shuffling_values_without_their_identifiers_is_seen(tmp_path):
    run = Run(tmp_path)
    np.random.default_rng(0).shuffle(run.order)
    run.shuffle_values_only = True
    rows = run.read()
    for s in SHARES:
        off = ~np.isclose(pick(rows, s)["value"].astype(float), 1.0, rtol=1e-3)
        assert off.mean() > 0.9


def test_an_empty_class_says_no_cells(tmp_path):
    def small(target, month):
        return np.minimum(recorded_value(target, month), 99.0)

    run = Run(tmp_path, recorded=small)
    rows = run.read()
    for source in ("forecast", "copy_last_month", "zero"):
        for s in SHARES + ["below_zero_100_999", "below_zero_1000_plus"]:
            got = pick(rows, s, source)
            assert got["value"].isna().all()
            assert (got["note"] == "no cells").all()
    assert (pick(rows, "cells_1000_plus")["value"].astype(float) == 0).all()
    assert "no cells" in run.summary


def test_class_is_set_by_the_last_known_month_and_its_edges(tmp_path):
    last = np.array([99.0, 100.0, 999.0, 1000.0, 5.0, 0.0])

    def recorded(target, month):
        return last if month < STARTS[0] else np.full(6, 5000.0)

    rows = Run(tmp_path, recorded=recorded).read()
    first = dict(start_month=STARTS[0])
    assert (pick(rows, "cells_100_999", **first)["value"] == 2).all()
    assert (pick(rows, "cells_1000_plus", **first)["value"] == 1).all()
    # One month later all six had 5,000 in the last known month.
    assert (pick(rows, "cells_1000_plus", start_month=STARTS[1])["value"] == 6).all()
    # The comparison is with the forecast month: 1,000 copied against 5,000 recorded.
    got = pick(rows, "summed_share_1000_plus", "copy_last_month", **first)
    np.testing.assert_allclose(got["value"].astype(float), 0.2)


def test_no_recorded_deaths_in_a_class_gives_a_note_not_a_share(tmp_path):
    def recorded(target, month):
        return LEVELS if month < STARTS[0] else np.zeros(6)

    rows = Run(tmp_path, recorded=recorded).read()
    got = pick(rows, "summed_share_1000_plus", start_month=STARTS[0])
    assert got["value"].isna().all()
    assert (got["note"] == "recorded sum is zero").all()


def test_brier_scores(tmp_path):
    def recorded(target, month):  # one recorded death is an event
        return np.array([200.0, 1500.0, 600.0, 9000.0, 1.0, 0.0])

    run = Run(tmp_path, recorded=recorded)
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.3])
    run.chance = {k: np.tile(p, (N_MONTHS, 1)) for k in run.estimates}
    rows = run.read()
    y = np.array([1, 1, 1, 1, 1, 0])
    np.testing.assert_allclose(
        pick(rows, "brier_chance_of_deaths")["value"].astype(float),
        np.mean((p - y) ** 2),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        pick(rows, "brier_base_rate")["value"].astype(float), 5 / 6 * 1 / 6, rtol=1e-12
    )


def test_no_saved_chance_gives_no_brier_rows_and_says_so(tmp_path):
    run = Run(tmp_path)
    rows = run.read()
    assert not rows["statistic"].str.startswith("brier").any()
    assert "chance of deaths was not saved" in run.summary


def test_chance_saved_for_some_start_months_only_raises(tmp_path):
    run = Run(tmp_path)
    run.chance = {k: np.full_like(v, 0.5) for k, v in run.estimates.items()}
    folder, parquet = run.write()
    for f in (folder / "origin_1" / "by_ns_best").iterdir():
        f.unlink()
    (folder / "origin_1" / "by_ns_best").rmdir()
    with pytest.raises(ValueError, match="chance of deaths"):
        read_36.main([str(folder), str(parquet), str(tmp_path / "out")])


def test_a_chance_outside_0_to_1_raises(tmp_path):
    run = Run(tmp_path)
    run.chance = {k: np.full_like(v, 3.0) for k, v in run.estimates.items()}
    with pytest.raises(ValueError, match="from 0 to 1"):
        run.read()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_an_estimate_that_is_not_a_finite_number_raises(tmp_path, bad):
    run = Run(tmp_path)
    run.estimates[507, "lr_os_best"][30, 5] = bad
    with pytest.raises(ValueError, match="not finite"):
        run.read()


def _resave_identifiers(folder, change):
    path = folder / "origin_2" / "lr_sb_best" / "identifiers.npz"
    ids = dict(np.load(path))
    change(ids)
    np.savez(path, **ids)


def test_a_repeated_cell_month_raises(tmp_path):
    folder, parquet = Run(tmp_path).write()
    _resave_identifiers(folder, lambda ids: ids["unit"].__setitem__(0, CELLS[1]))
    with pytest.raises(ValueError, match="once per month"):
        read_36.main([str(folder), str(parquet), str(tmp_path / "out")])


def test_a_forecast_without_36_consecutive_months_raises(tmp_path):
    folder, parquet = Run(tmp_path).write()

    def last_month_moved(ids):
        ids["time"][ids["time"] == ids["time"].max()] += 1

    _resave_identifiers(folder, last_month_moved)
    with pytest.raises(ValueError, match="36 consecutive months"):
        read_36.main([str(folder), str(parquet), str(tmp_path / "out")])


def test_one_pass_is_read_too(tmp_path):
    rows = Run(tmp_path, passes=1).read()
    np.testing.assert_allclose(pick(rows, SHARES[3])["value"].astype(float), 1.0, rtol=1e-6)


def test_summary_shows_median_and_range_over_start_months(tmp_path):
    run = Run(tmp_path, recorded=recorded_constant)
    for start, factor in zip(STARTS, (0.2, 0.9, 0.4)):
        run.estimates[start, "lr_ns_best"][6] = LEVELS * factor
    run.read()
    section = run.summary.split("## lr_ns_best")[1].split("\n## ")[0]
    table = section.split("### summed_share_1000_plus")[1].split("###")[0]
    (line,) = [x for x in table.splitlines() if x.startswith("| 7 |")]
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells[1:4] == ["40% [20%, 90%]", "100% [100%, 100%]", "0% [0%, 0%]"]
    assert len([x for x in table.splitlines() if x[:3] in {f"| {d}" for d in range(1, 10)}]) == 36


# --- added after the independent guard audit of 2 January 2027 (6 of 20 mutations had survived) ---


def _first(rows, statistic, **where):
    return pick(rows, statistic, **where)["value"].iloc[0]


def test_the_point_estimate_is_the_mean_over_passes_not_the_median(tmp_path):
    folder, parquet = Run(tmp_path).write()
    path = folder / "origin_0" / "lr_sb_best" / "y_pred.npy"
    y = np.load(path)
    y[:, -1] += 40
    np.save(path, y)
    read_36.main([str(folder), str(parquet), str(tmp_path / "out")])
    rows = pd.read_csv(tmp_path / "out" / "rows.csv")
    got = _first(
        rows, "sum_estimates", violence_type="lr_sb_best", start_month=505, forecast_month=1
    )
    assert got == pytest.approx(recorded_value("lr_sb_best", 505).sum() + 60)


def test_the_smallest_raw_value_is_of_its_own_forecast_month(tmp_path):
    run = Run(tmp_path)
    run.estimates[505, "lr_sb_best"][4, 4] = -100
    rows = run.read()
    got = _first(
        rows, "smallest_raw_value", violence_type="lr_sb_best", start_month=505, forecast_month=6
    )
    assert got == pytest.approx(-1)


def test_the_typical_share_is_a_mean_of_logs_not_a_median(tmp_path):
    levels = np.array([200.0, 300.0, 600.0, 9000.0, 7.0, 0.0])
    run = Run(tmp_path, recorded=lambda t, m: levels)
    run.estimates[505, "lr_sb_best"][0, 2] = 60
    rows = run.read()
    got = _first(
        rows, "typical_share_100_999", violence_type="lr_sb_best", start_month=505,
        forecast_month=1,
    )  # fmt: skip
    assert got == pytest.approx((61 / 601) ** (1 / 3), rel=1e-6)


def test_a_recorded_cell_that_is_not_forecast_does_not_shift_the_match(tmp_path):
    folder, parquet = Run(tmp_path).write()
    frame = pd.read_parquet(parquet).reset_index()
    extra = frame[frame.priogrid_id == CELLS[0]].assign(
        priogrid_id=5, **{t: 12345.0 for t in TYPES}
    )
    both = pd.concat([frame, extra]).sort_values(["month_id", "priogrid_id"])
    both.set_index(["month_id", "priogrid_id"]).to_parquet(parquet)
    read_36.main([str(folder), str(parquet), str(tmp_path / "out")])
    rows = pd.read_csv(tmp_path / "out" / "rows.csv")
    for share in SHARES:
        np.testing.assert_allclose(pick(rows, share)["value"], 1.0, rtol=1e-6)


def test_the_brier_score_uses_the_chance_of_its_own_type_and_month(tmp_path):
    run = Run(tmp_path)

    def level(target, month):
        return 0.2 + 0.25 * TYPES.index(target) + 0.002 * month

    run.chance = {
        (start, target): np.stack([np.full(6, level(target, m)) for m in range(36)])
        for start, target in run.estimates
    }
    rows = run.read()
    event = (LEVELS > 0).astype(float)
    for target in TYPES:
        for month in (1, 36):
            got = _first(
                rows, "brier_chance_of_deaths", violence_type=target, forecast_month=month,
                start_month=505,
            )  # fmt: skip
            assert got == pytest.approx(np.mean((level(target, month - 1) - event) ** 2), rel=1e-5)


def test_the_base_rate_is_of_its_own_forecast_month(tmp_path):
    run = Run(tmp_path)
    run.record[520, "lr_sb_best"] = np.zeros(6)
    run.chance = {key: np.full_like(value, 0.5) for key, value in run.estimates.items()}
    rows = run.read()
    got = _first(
        rows, "brier_base_rate", violence_type="lr_sb_best", start_month=505, forecast_month=16
    )
    assert got == pytest.approx(0, abs=1e-12)
