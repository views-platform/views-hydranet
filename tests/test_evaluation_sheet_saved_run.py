"""Reading a saved run for the evaluation sheet (`views_hydranet.evaluation_sheet.saved_run`)."""

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from views_hydranet.evaluation_sheet import saved_run

CELLS = np.array([1000, 1001, 1720, 1721])


def write_recorded(path, month_ids, cells, deaths, target="lr_sb_best", grid="priogrid_id"):
    pq.write_table(
        pa.table({"month_id": month_ids, grid: cells, target: deaths, "other": deaths}), path
    )
    return path


def write_run(folder, first_month, n_months, values_of, target="lr_sb_best", origin=0):
    """values_of(month index, cell index) -> the samples of that row."""
    time = np.repeat(np.arange(first_month, first_month + n_months), CELLS.size)
    unit = np.tile(CELLS, n_months)
    y_pred = np.array(
        [values_of(m, c) for m in range(n_months) for c in range(CELLS.size)], dtype=np.float32
    )
    where = folder / f"origin_{origin}" / target
    where.mkdir(parents=True)
    np.savez(where / "identifiers.npz", time=time, unit=unit)
    np.save(where / "y_pred.npy", y_pred)
    return folder


def recorded_all_months(path, first_month, n_months, deaths_of):
    months = np.repeat(np.arange(first_month, first_month + n_months), CELLS.size)
    cells = np.tile(CELLS, n_months)
    deaths = np.array([deaths_of(m, c) for m in range(n_months) for c in range(CELLS.size)])
    return write_recorded(path, months, cells, deaths.astype(float))


def test_month_names_start_in_january_1980():
    assert [saved_run.month_name(m) for m in (1, 12, 13, 505)] == [
        "1980-01",
        "1980-12",
        "1981-01",
        "2022-01",
    ]


def test_the_value_is_the_mean_over_the_samples_of_the_month_asked_for():
    time = np.array([505, 505, 506, 506])
    unit = np.array([7, 8, 7, 8])
    y_pred = np.array([[1.0, 3.0], [0.0, 0.0], [10.0, 30.0], [-4.0, 0.0]])
    cells, value = saved_run.values_for_month(time, unit, y_pred, 506)
    assert cells.tolist() == [7, 8] and value.tolist() == [20.0, -2.0]


@pytest.mark.parametrize("shape", [(4,), (4, 1), (4, 2, 3)])
def test_a_point_forecast_and_samples_in_several_axes_are_both_read(shape):
    time, unit = np.array([9, 9, 10, 10]), np.array([1, 2, 1, 2])
    y_pred = np.arange(np.prod(shape), dtype=float).reshape(shape)
    _, value = saved_run.values_for_month(time, unit, y_pred, 10)
    assert value.tolist() == y_pred[2:].reshape(2, -1).mean(axis=1).tolist()


def test_recorded_values_are_matched_by_cell_id_and_not_by_position():
    recorded = {
        "month_id": np.array([5, 5, 5, 6]),
        "cell": np.array([30, 10, 20, 10]),
        "deaths": np.array([3.0, 1.0, 2.0, 99.0]),
    }
    assert saved_run.recorded_for(recorded, 5, np.array([10, 30, 20])).tolist() == [1.0, 3.0, 2.0]


@pytest.mark.parametrize(
    "cells, deaths, asked, message",
    [
        ([10, 20], [1.0, 2.0], [10, 25], "no recorded value for 1 of 2 cells"),
        ([10, 20], [1.0, 2.0], [10, 99], "no recorded value for 1 of 2 cells"),
        ([10, 20], [1.0, np.nan], [10, 20], "no recorded value for 1 of 2 cells"),
        ([10, 10], [1.0, 2.0], [10], "more than one recorded value"),
        ([], [], [10], "no recorded value for 1 of 1 cells"),
        ([10, 20], [1.0, -4.0], [10, 20], "1 recorded values in month_id 5 are below zero or not"),
        (
            [10, 20],
            [np.inf, 2.0],
            [10, 20],
            "1 recorded values in month_id 5 are below zero or not",
        ),
    ],
    ids=[
        "cell between",
        "cell beyond",
        "stored as missing",
        "cell twice",
        "month not in file",
        "below zero",
        "not finite",
    ],
)
def test_a_cell_without_exactly_one_recorded_value_is_an_error(cells, deaths, asked, message):
    recorded = {
        "month_id": np.full(len(cells), 5),
        "cell": np.array(cells, dtype=np.int64),
        "deaths": np.array(deaths, dtype=float),
    }
    with pytest.raises(ValueError, match=message):
        saved_run.recorded_for(recorded, 5, np.array(asked))


@pytest.mark.parametrize("grid", ["priogrid_id", "priogrid_gid"])
def test_the_recorded_file_is_read_for_the_months_asked_and_under_either_grid_name(tmp_path, grid):
    path = write_recorded(
        tmp_path / "recorded.parquet",
        np.array([4, 5, 5, 6]),
        np.array([10, 10, 20, 10]),
        np.array([7.0, 1.0, 2.0, 9.0]),
        grid=grid,
    )
    recorded = saved_run.read_recorded(path, "lr_sb_best", [5, 6])
    assert recorded["month_id"].tolist() == [5, 5, 6]
    assert recorded["cell"].tolist() == [10, 20, 10] and recorded["deaths"].tolist() == [1, 2, 9]


def test_a_saved_run_is_read_with_the_recorded_deaths_of_the_same_cells(tmp_path):
    run = write_run(tmp_path / "run", 505, 36, lambda m, c: [m + c, m + c + 2.0])
    recorded = recorded_all_months(tmp_path / "r.parquet", 505, 36, lambda m, c: 100 * m + c)
    saved = saved_run.read_saved_values(run, recorded, 0, "lr_sb_best")
    assert (saved.target, saved.first_month_id, saved.samples) == ("lr_sb_best", 505, 2)
    assert [(m.forecast_month, m.month_id) for m in saved.months] == [
        (1, 505),
        (12, 516),
        (24, 528),
        (36, 540),
    ]
    twelfth = saved.months[1]
    assert twelfth.cells.tolist() == CELLS.tolist()
    assert twelfth.value.tolist() == [12.0, 13.0, 14.0, 15.0]
    assert twelfth.recorded.tolist() == [1100.0, 1101.0, 1102.0, 1103.0]


def test_the_start_month_asked_for_is_the_one_read(tmp_path):
    write_run(tmp_path / "run", 505, 1, lambda m, c: [1.0])
    run = write_run(tmp_path / "run", 506, 1, lambda m, c: [2.0], origin=1)
    recorded = recorded_all_months(tmp_path / "r.parquet", 505, 2, lambda m, c: 0)
    saved = saved_run.read_saved_values(run, recorded, 1, "lr_sb_best")
    assert saved.first_month_id == 506 and saved.months[0].value.tolist() == [2.0] * 4
    assert saved.samples == 1


def test_a_missing_folder_and_rows_that_do_not_match_are_errors(tmp_path):
    run = write_run(tmp_path / "run", 505, 1, lambda m, c: [1.0])
    recorded = recorded_all_months(tmp_path / "r.parquet", 505, 1, lambda m, c: 0)
    with pytest.raises(FileNotFoundError, match="no saved values for lr_ns_best"):
        saved_run.read_saved_values(run, recorded, 0, "lr_ns_best")
    np.save(run / "origin_0" / "lr_sb_best" / "y_pred.npy", np.zeros((3, 2)))
    with pytest.raises(ValueError, match="3 rows of values for 4 identifiers"):
        saved_run.read_saved_values(run, recorded, 0, "lr_sb_best")


def test_a_forecast_cell_with_no_recorded_value_stops_the_reading(tmp_path):
    run = write_run(tmp_path / "run", 505, 1, lambda m, c: [1.0])
    recorded = write_recorded(
        tmp_path / "r.parquet", np.full(3, 505), CELLS[:3], np.array([0.0, 1.0, 2.0])
    )
    with pytest.raises(ValueError, match="no recorded value for 1 of 4 cells in month_id 505"):
        saved_run.read_saved_values(run, recorded, 0, "lr_sb_best")


def test_no_part_of_the_sheet_imports_pandas_or_geopandas():
    folder = Path(saved_run.__file__).parent
    imported = set()
    for source in sorted(folder.glob("*.py")):
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
    assert len(list(folder.glob("*.py"))) == 5
    assert imported == {"argparse", "logging", "pathlib", "typing", "numpy", "pyarrow"} | {
        "matplotlib",
        "views_hydranet",
    }


def test_the_sheets_are_drawn_where_pandas_and_geopandas_cannot_be_imported(tmp_path):
    """Draws real sheets in a fresh interpreter in which importing pandas or geopandas fails.

    pyarrow, which reads the parquet file, loads pandas by itself when pandas is installed. So
    "pandas was not loaded" cannot be asked; "the sheet is drawn without it" can.
    """
    run = tmp_path / "run"
    for target in saved_run.TARGETS:
        write_run(run, 505, 1, lambda m, c: [float(c), 3.0], target=target)
    pq.write_table(
        pa.table(
            {"month_id": np.full(CELLS.size, 505), "priogrid_id": CELLS}
            | {t: np.array([0.0, 1.0, 5.0, 50.0]) for t in saved_run.TARGETS}
        ),
        tmp_path / "r.parquet",
    )
    script = (
        "import sys\n"
        "class Blocked:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('pandas', 'geopandas'):\n"
        "            raise ImportError(name + ' is blocked in this test')\n"
        "sys.meta_path.insert(0, Blocked())\n"
        "import views_hydranet.evaluation_sheet\n"
        "import views_hydranet.evaluation_sheet.measures\n"
        "import views_hydranet.evaluation_sheet.saved_run\n"
        "assert 'matplotlib' not in sys.modules, 'matplotlib imported before drawing'\n"
        "from views_hydranet.evaluation_sheet.__main__ import main\n"
        f"written = main([r'{run}', r'{tmp_path / 'r.parquet'}', r'{tmp_path / 'out'}',"
        " '--what', 'body'])\n"
        "assert len(written) == 3 and all(p.stat().st_size > 10000 for p in written)\n"
        "loaded = [m for m in ('pandas', 'geopandas', 'matplotlib.pyplot', 'torch')"
        " if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


def test_a_run_shorter_than_36_months_gives_the_forecast_months_it_has(tmp_path):
    run = write_run(tmp_path / "run", 505, 13, lambda m, c: [1.0])
    recorded = recorded_all_months(tmp_path / "r.parquet", 505, 13, lambda m, c: 0)
    saved = saved_run.read_saved_values(run, recorded, 0, "lr_sb_best")
    assert [m.forecast_month for m in saved.months] == [1, 12]


def rewrite(run, time=None, unit=None, y_pred=None):
    where = run / "origin_0" / "lr_sb_best"
    old = np.load(where / "identifiers.npz")
    time = old["time"] if time is None else time
    unit = old["unit"] if unit is None else unit
    np.savez(where / "identifiers.npz", time=time, unit=unit)
    if y_pred is not None:
        np.save(where / "y_pred.npy", y_pred)


def test_a_month_missing_in_the_middle_is_an_error(tmp_path):
    run = write_run(tmp_path / "run", 505, 3, lambda m, c: [1.0])
    recorded = recorded_all_months(tmp_path / "r.parquet", 505, 4, lambda m, c: 0)
    rewrite(run, time=np.repeat([505, 506, 508], CELLS.size))
    with pytest.raises(ValueError, match="a month is missing between month_id 505 and 508"):
        saved_run.read_saved_values(run, recorded, 0, "lr_sb_best")


def test_a_cell_saved_twice_in_a_month_is_an_error(tmp_path):
    run = write_run(tmp_path / "run", 505, 1, lambda m, c: [1.0])
    recorded = recorded_all_months(tmp_path / "r.parquet", 505, 1, lambda m, c: 0)
    rewrite(run, unit=np.array([1000, 1000, 1720, 1721]))
    with pytest.raises(ValueError, match="a cell is saved more than once in month_id 505"):
        saved_run.read_saved_values(run, recorded, 0, "lr_sb_best")


@pytest.mark.parametrize("rows, samples", [(0, 2), (4, 0)], ids=["no rows", "no samples"])
def test_a_run_that_saved_nothing_is_an_error(tmp_path, rows, samples):
    run = write_run(tmp_path / "run", 505, 1, lambda m, c: [1.0])
    recorded = recorded_all_months(tmp_path / "r.parquet", 505, 1, lambda m, c: 0)
    rewrite(
        run,
        time=np.full(rows, 505),
        unit=CELLS[:rows],
        y_pred=np.zeros((rows, samples), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="nothing saved"):
        saved_run.read_saved_values(run, recorded, 0, "lr_sb_best")


def test_a_recorded_file_without_the_target_is_an_error(tmp_path):
    recorded = recorded_all_months(tmp_path / "r.parquet", 505, 1, lambda m, c: 0)
    with pytest.raises(ValueError, match="has no column lr_os_best"):
        saved_run.read_recorded(recorded, "lr_os_best", [505])
