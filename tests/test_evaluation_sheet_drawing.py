"""The evaluation sheet as a picture (`views_hydranet.evaluation_sheet.drawing`).

Every check reads the figure that was built: bar heights, texts, colours and labels.
"""

import io

import matplotlib.colors
import numpy as np
import pytest
from matplotlib.figure import Figure

from views_hydranet.evaluation_sheet import drawing, measures
from views_hydranet.evaluation_sheet.__main__ import main
from views_hydranet.evaluation_sheet.saved_run import TARGETS, MonthValues, SavedValues

CELLS = np.array([150000, 150001, 150720, 150721, 151440, 151441])
RECORDED = np.array([0.0, 0.0, 0.0, 0.0, 5.0, 700.0])  # four zero, two not
VALUE = np.array([0.1, 8.0, 40.0, 0.2, -3.0, 0.3])  # three zero, three not


def saved(months=((1, RECORDED, VALUE),), samples=4, target="lr_sb_best"):
    return SavedValues(
        target,
        505,
        samples,
        [MonthValues(h, 505 + h - 1, CELLS[: len(r)], r, v) for h, r, v in months],
    )


def axes_titled(fig, start):
    return [ax for ax in fig.axes if ax.get_title().startswith(start)]


def panel():
    return Figure().add_subplot()


def colour_at(ax, cell):
    """The drawn colour of one cell of a map that shows all 360 rows."""
    row, col = measures.cell_to_rowcol([cell])
    return tuple(ax.images[0].get_array()[int(row[0]), int(col[0])][:3])


# -- the map ----------------------------------------------------------------------------------


def test_the_map_is_white_at_zero_red_above_blue_below_black_not_finite_grey_off_land():
    cells = np.array([1, 2, 3, 4])
    land = np.zeros((measures.HEIGHT, measures.WIDTH), dtype=bool)
    land[measures.cell_to_rowcol(cells)] = True
    ax = panel()
    grid = measures.to_grid(cells, [0.0, 50.0, -50.0, np.nan])
    assert drawing.map_panel(ax, grid, land, (-5.0, 5.0), (0, measures.HEIGHT)) is None
    zero, above, below, bad = (colour_at(ax, c) for c in cells)
    assert min(zero) > 0.9
    assert above[0] > above[2] + 0.3 and below[2] > below[0] + 0.3
    assert bad == pytest.approx(matplotlib.colors.to_rgb(drawing.NOT_FINITE))
    assert colour_at(ax, 5) == pytest.approx(matplotlib.colors.to_rgb(drawing.OUTSIDE_LAND))


def test_the_same_number_of_deaths_has_the_same_colour_on_both_maps():
    fig = drawing.build_sheet(
        saved([(1, np.array([30.0, 0.0, 0.0]), np.array([2.0, 30.0, -900.0]))]), 0, "body"
    )
    recorded_map, value_map = axes_titled(fig, "recorded, ")[0], axes_titled(fig, "body, ")[0]
    first_row = int(measures.cell_to_rowcol(CELLS[:3])[0].min()) - 3
    rows, cols = measures.cell_to_rowcol(CELLS[:3])
    in_recorded = recorded_map.images[0].get_array()[rows[0] - first_row, cols[0]]
    in_value = value_map.images[0].get_array()[rows[1] - first_row, cols[1]]
    assert in_recorded.tolist() == in_value.tolist()
    below = value_map.images[0].get_array()[rows[2] - first_row, cols[2]]
    assert below[2] > below[0] + 0.3


def test_the_colour_scale_covers_the_saved_values_as_well_as_the_recorded():
    recorded, value = np.array([30.0, 0.0, 0.0]), np.array([2.0, 5000.0, -900.0])
    fig = drawing.build_sheet(saved([(1, recorded, value)]), 0, "body")
    value_map = axes_titled(fig, "body, ")[0]
    rows, cols = measures.cell_to_rowcol(CELLS[:3])
    first_row = int(rows.min()) - 3
    largest = value_map.images[0].get_array()[rows[1] - first_row, cols[1]]
    assert largest.tolist() == list(matplotlib.colormaps[drawing.MAP_COLOURS](1.0))
    (bar,) = [
        ax
        for ax in fig.axes
        if ax.get_xlabel() == "deaths per cell and month" and not ax.get_title()
    ]
    assert bar.get_xlim() == pytest.approx((-np.log(5001.0), np.log(5001.0)))
    assert [t.get_text() for t in bar.get_xticklabels()] == [
        "-1,000",
        "-100",
        "-10",
        "0",
        "10",
        "100",
        "1,000",
    ]


def test_a_single_large_cell_is_drawn_in_exactly_the_colour_of_its_size(tmp_path):
    """Reads the pixels of the written picture: neighbours are not blended into a cell."""
    from matplotlib.image import imread

    cells = np.array([130000, 130007, 131440 + 7, 190000])  # three far apart, one to set the rows
    recorded, value = np.zeros(4), np.array([1000.0, -1000.0, 1000.0, 0.0])
    sheet = SavedValues("lr_sb_best", 505, 1, [MonthValues(1, 505, cells, recorded, value)])
    pixels = imread(drawing.save_sheet(sheet, 0, "body", tmp_path))[:, :, :3]
    half = pixels[:, pixels.shape[1] // 4 : pixels.shape[1] // 2]  # the map of the saved values
    top = np.array(matplotlib.colormaps[drawing.MAP_COLOURS](1.0)[:3])
    bottom = np.array(matplotlib.colormaps[drawing.MAP_COLOURS](0.0)[:3])
    assert (np.abs(half - top).max(axis=2) < 0.01).sum() >= 2
    assert (np.abs(half - bottom).max(axis=2) < 0.01).sum() >= 1
    recorded_half = pixels[:, : pixels.shape[1] // 4]
    assert (np.abs(recorded_half - top).max(axis=2) < 0.01).sum() == 0


# -- the zero column --------------------------------------------------------------------------


def test_the_zero_column_has_the_record_as_the_grey_bar_and_the_value_as_the_outline():
    ax = panel()
    drawing.zero_panel(ax, RECORDED, VALUE, "body")
    grey, outline = ax.patches
    assert grey.get_fill() and grey.get_height() == 4
    assert matplotlib.colors.to_hex(grey.get_facecolor()) == drawing.RECORDED_FILL
    assert not outline.get_fill() and outline.get_height() == 3
    assert matplotlib.colors.to_hex(outline.get_edgecolor()) == drawing.INK
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "recorded: 4 cells",
        "body: 3 cells",
    ]
    assert ax.get_ylim()[0] == 0 and ax.get_ylim()[1] > 4
    assert ax.get_ylabel() == "number of cells" and ax.get_title() == "cells that are zero"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["zero"]


# -- the histogram ----------------------------------------------------------------------------


def test_the_histogram_has_the_record_as_the_grey_area_and_the_value_as_the_black_line():
    edges = measures.histogram_edges((-np.log(1001.0), np.log(1001.0)), True, bins=4)
    ax = panel()
    drawing.histogram_panel(ax, RECORDED, VALUE, edges, True, "body")
    area, line = ax.patches
    assert area.get_fill() and matplotlib.colors.to_hex(area.get_facecolor()) == "#9aa3ad"
    assert area.get_data().values.tolist() == [0, 0, 1, 1]
    assert not line.get_fill() and line.get_data().values.tolist() == [0, 1, 1, 1]
    assert matplotlib.colors.to_hex(line.get_edgecolor()) == drawing.INK
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "recorded: 2 cells",
        "body: 3 cells",
    ]
    assert ax.get_ylabel() == "number of cells" and ax.get_yscale() == "log"
    assert ax.get_xlabel() == "deaths per cell and month"
    assert "-1,000" in [t.get_text() for t in ax.get_xticklabels()]


def test_the_histogram_axis_label_is_left_out_when_not_asked_for():
    ax = panel()
    drawing.histogram_panel(ax, RECORDED, VALUE, np.linspace(0, 7, 5), False, "body")
    assert ax.get_xlabel() == ""


def test_all_histograms_of_a_sheet_share_their_bins_and_their_height():
    months = [(1, RECORDED, VALUE), (12, RECORDED * 50, VALUE * 0.0)]
    fig = drawing.build_sheet(saved(months), 0, "body")
    first, second = axes_titled(fig, "cells that are not zero")
    assert first.get_xlim() == second.get_xlim() and first.get_ylim() == second.get_ylim()
    assert (
        first.patches[0].get_data().edges.tolist() == second.patches[0].get_data().edges.tolist()
    )
    assert first.get_xlabel() == "" and second.get_xlabel() == "deaths per cell and month"


# -- the size table ---------------------------------------------------------------------------


def squares(ax):
    """{(column group, row group): face colour} of the filled squares of a size table."""

    def group(position):  # undoes the small gap after the zero row and the zero column
        return round(position + 0.5 - (0.12 if position > 0 else 0.0))

    return {
        (group(p.get_x()), group(p.get_y())): p.get_facecolor() for p in ax.patches if p.get_fill()
    }


def darkness(colour):
    return 3 - sum(colour[:3])


def test_the_table_prints_count_and_share_and_labels_its_sides():
    recorded = np.array([0.0] * 9 + [5.0, 5.0, 5.0, 5.0])
    value = np.array([0.0] * 9 + [5.0, 0.0, 0.0, 0.0])
    ax = panel()
    drawing.table_panel(ax, recorded, value, "body")
    words = [t.get_text() for t in ax.texts]
    assert sorted(w for w in words if w != "0") == ["1", "100%", "25%", "3", "75%", "9"]
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "0\n9 cells",
        "1\u20132\n0 cells",
        "3\u20139\n4 cells",
        "10\u201399\n0 cells",
        "100+\n0 cells",
    ]
    assert [t.get_text() for t in ax.get_yticklabels()] == list(measures.GROUPS)
    assert ax.get_xlabel() == "recorded deaths in the cell"
    assert ax.get_ylabel() == "body deaths in the cell"


def test_the_table_is_shaded_by_the_share_of_the_column_and_not_by_the_count():
    # column "0": 40 of 100 cells in one square; column "3-9": 3 of 4 cells in one square
    recorded = np.array([0.0] * 100 + [5.0] * 4)
    value = np.array([0.0] * 60 + [1.0] * 40 + [50.0] * 3 + [5.0])
    ax = panel()
    drawing.table_panel(ax, recorded, value, "body")
    shade = squares(ax)
    assert darkness(shade[(2, 3)]) > darkness(shade[(0, 1)]) > darkness(shade[(1, 1)])
    assert darkness(shade[(0, 0)]) > darkness(shade[(0, 1)])
    assert darkness(shade[(4, 4)]) == pytest.approx(darkness(shade[(1, 1)]))


def test_the_framed_squares_are_the_ones_where_the_value_has_the_recorded_size():
    ax = panel()
    drawing.table_panel(ax, RECORDED, np.abs(VALUE), "body")
    frames = [p for p in ax.patches if not p.get_fill()]
    centres = sorted((round(p.get_x() + 0.47, 2), round(p.get_y() + 0.47, 2)) for p in frames)
    assert centres == [(0.0, 0.0), (1.12, 1.12), (2.12, 2.12), (3.12, 3.12), (4.12, 4.12)]


def test_the_table_gets_a_row_below_zero_only_when_a_value_is_below_zero():
    ax = panel()
    drawing.table_panel(ax, RECORDED, VALUE, "body")
    assert [t.get_text() for t in ax.get_yticklabels()] == ["below 0", *measures.GROUPS]
    assert len([p for p in ax.patches if not p.get_fill()]) == 5


# -- the whole sheet --------------------------------------------------------------------------


def test_recorded_and_value_are_not_swapped_anywhere_on_the_sheet():
    fig = drawing.build_sheet(saved(), 3, "body")
    zero = axes_titled(fig, "cells that are zero")[0]
    assert [p.get_height() for p in zero.patches] == [4, 3]
    table = axes_titled(fig, "where the cells of each column went")[0]
    assert [t.get_text().split("\n")[1] for t in table.get_xticklabels()] == [
        "4 cells",
        "0 cells",
        "1 cells",
        "0 cells",
        "1 cells",
    ]
    histogram = axes_titled(fig, "cells that are not zero")[0]
    assert [t.get_text() for t in histogram.get_legend().get_texts()] == [
        "recorded: 2 cells",
        "body: 3 cells",
    ]
    recorded_map, value_map = axes_titled(fig, "recorded, ")[0], axes_titled(fig, "body, ")[0]
    assert "sum 705, largest 700, smallest 0 deaths" in recorded_map.get_title()
    assert "smallest -3 deaths" in value_map.get_title()
    assert recorded_map.get_title().startswith("recorded, forecast month 1 (2022-01)")


def test_the_title_names_what_is_drawn_the_samples_and_the_start_month():
    title = drawing.sheet_title(saved(samples=128), 3, "body")
    assert title.startswith(
        "state-based violence (lr_sb_best): recorded and BODY (mean of 128 samples); "
        "start month 2022-01 (month_id 505, origin 3)\n"
    )
    assert "zero means less than half a death" in title and "log(1 + |x|)" in title
    assert "FORECAST (one sample)" in drawing.sheet_title(saved(samples=1), 0, "forecast")
    assert drawing.sheet_title(saved(target="lr_new"), 0, "body").startswith("lr_new (lr_new)")
    assert [drawing.sheet_title(saved(target=t), 0, "body").split(" (")[0] for t in TARGETS] == [
        "state-based violence",
        "non-state violence",
        "one-sided violence",
    ]
    fig = drawing.build_sheet(saved(), 3, "body")
    assert fig.get_suptitle() == drawing.sheet_title(saved(), 3, "body")


def test_every_forecast_month_gets_its_own_row():
    months = [(h, RECORDED, VALUE) for h in (1, 12, 24, 36)]
    fig = drawing.build_sheet(saved(months), 0, "forecast")
    titles = [ax.get_title().split("\n")[0] for ax in axes_titled(fig, "forecast, ")]
    assert titles == [
        "forecast, forecast month 1 (2022-01)",
        "forecast, forecast month 12 (2022-12)",
        "forecast, forecast month 24 (2023-12)",
        "forecast, forecast month 36 (2024-12)",
    ]
    assert len(axes_titled(fig, "cells that are zero")) == 4


@pytest.mark.parametrize("what", ["gate", "kind not stated", ""])
def test_a_sheet_is_refused_unless_it_is_of_the_body_or_the_forecast(what):
    with pytest.raises(ValueError, match="what must be one of"):
        drawing.build_sheet(saved(), 0, what)


def test_a_run_with_no_forecast_month_is_an_error():
    with pytest.raises(ValueError, match="no forecast month to draw"):
        drawing.build_sheet(saved(months=()), 0, "body")


def test_body_and_forecast_sheets_are_written_to_different_files(tmp_path):
    body = drawing.save_sheet(saved(), 2, "body", tmp_path / "new folder")
    forecast = drawing.save_sheet(saved(), 2, "forecast", tmp_path / "new folder")
    assert body.name == "sheet_body_origin2_lr_sb_best.png"
    assert forecast.name == "sheet_forecast_origin2_lr_sb_best.png"
    assert body.read_bytes()[:4] == b"\x89PNG" and forecast.stat().st_size > 10000


@pytest.mark.parametrize(
    "recorded, value",
    [
        (RECORDED, np.full(6, np.nan)),
        (np.zeros(6), np.zeros(6)),
        (RECORDED, np.array([1e15, -1e15, np.inf, -np.inf, 0.0, 1.0])),
        (RECORDED * 1e9, VALUE),
        (RECORDED[:1], VALUE[:1]),
        (RECORDED, np.full(6, -0.01)),
    ],
    ids=[
        "nothing finite",
        "all zero",
        "very large and not finite",
        "very large record",
        "one cell",
        "all just below zero",
    ],
)
def test_the_sheet_is_drawn_at_the_extremes(recorded, value):
    fig = drawing.build_sheet(saved([(1, recorded, value), (36, recorded, value)]), 0, "body")
    out = io.BytesIO()
    fig.savefig(out, dpi=20)
    assert out.getvalue()[:4] == b"\x89PNG"
    table = axes_titled(fig, "where the cells of each column went")[0]
    counted = sum(int(t.get_text().split("\n")[1].split()[0]) for t in table.get_xticklabels())
    assert counted == int(np.isfinite(value).sum())
    zero = axes_titled(fig, "cells that are zero")[0]
    assert [p.get_height() for p in zero.patches] == [
        int((np.abs(recorded) < 0.5).sum()),
        int((np.abs(value) < 0.5).sum()),
    ]


# -- the command ------------------------------------------------------------------------------


def test_the_command_reads_and_names_the_start_month_asked_for(monkeypatch):
    read, drawn = [], []

    def fake_read(predictions, recorded, origin, target):
        read.append((predictions, recorded, origin, target))
        return saved(target=target)

    def fake_save(sheet, origin, what, out_dir):
        drawn.append((sheet.target, origin, what, out_dir))
        return f"{out_dir}/{sheet.target}"

    monkeypatch.setattr("views_hydranet.evaluation_sheet.__main__.read_saved_values", fake_read)
    monkeypatch.setattr(drawing, "save_sheet", fake_save)
    written = main(["run", "r.parquet", "out", "--what", "forecast", "--origin", "7"])
    assert read == [("run", "r.parquet", 7, t) for t in TARGETS]
    assert drawn == [(t, 7, "forecast", "out") for t in TARGETS]
    assert written == [f"out/{t}" for t in TARGETS]
    assert TARGETS == ("lr_sb_best", "lr_ns_best", "lr_os_best")


@pytest.mark.parametrize("extra", [[], ["--what", "gate"]], ids=["not stated", "gate"])
def test_the_command_stops_unless_body_or_forecast_is_stated(extra, capsys):
    with pytest.raises(SystemExit):
        main(["predictions", "recorded.parquet", "out", *extra])
    assert "--what" in capsys.readouterr().err
