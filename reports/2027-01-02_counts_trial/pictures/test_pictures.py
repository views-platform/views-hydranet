"""Tests for the pure functions that prepare what the counts-trial pictures draw."""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).parent))

import draw_forecast as df_  # noqa: E402
import draw_training as dt_  # noqa: E402


def test_transform_is_signed_log1p_and_keeps_negative_values():
    x = np.array([-100.0, -0.5, 0.0, 0.5, 100.0])
    got = df_.signed_log1p(x)
    np.testing.assert_allclose(got, np.sign(x) * np.log(1 + np.abs(x)))
    assert got[0] < 0 and got[1] < 0 and got[2] == 0


def test_negative_value_survives_onto_the_drawn_grid():
    grid = df_.to_grid(np.array([1]), np.array([-7.0]))
    assert df_.signed_log1p(grid)[359, 0] == pytest.approx(-np.log(8.0))


def test_label_names_the_scale_that_is_drawn():
    assert "sign(x) * log(1 + |x|)" in df_.SCALE_WORDS
    assert "deaths" in df_.SCALE_WORDS
    assert "log1p counts" not in df_.SCALE_WORDS


@pytest.mark.parametrize("scale", ["counts", "log1p"])
def test_training_row_labels_name_array_and_scale(scale):
    for key in dt_.REGRESSION_KEYS:
        label = dt_.row_label(key, scale)
        assert key in label and "sign(x) * log(1 + |x|)" in label
        assert ("stored as log1p" in label) == (scale == "log1p")
        assert "log1p counts" not in label
    assert "linear" in dt_.row_label("y_hat_cls", scale)


def test_training_values_are_converted_to_deaths_from_either_scale():
    v = np.array([-0.5, 0.0, 2.0])
    np.testing.assert_allclose(dt_.to_deaths(v, "counts"), v)
    np.testing.assert_allclose(dt_.to_deaths(v, "log1p"), np.expm1(v))


def test_recorded_and_forecast_get_the_same_limits():
    recorded, forecast = np.array([0.0, 5.0]), np.array([0.0, 500.0])
    vmin, vmax = df_.colour_limits([recorded, forecast])
    assert vmax == pytest.approx(np.log1p(500.0))
    assert vmin == -vmax


def test_limits_are_symmetric_when_a_value_is_below_zero():
    vmin, vmax = df_.colour_limits([np.array([-1000.0, 3.0, np.nan])])
    assert vmin == -vmax and vmax == pytest.approx(np.log1p(1000.0))


def test_all_zero_limits_are_not_degenerate():
    vmin, vmax = df_.colour_limits([np.zeros(4)])
    assert vmin < 0 < vmax


def test_ticks_are_labelled_in_deaths():
    positions, labels = df_.death_ticks(np.log1p(5000.0))
    assert labels == ["-1,000", "-100", "-10", "0", "10", "100", "1,000"]
    np.testing.assert_allclose(positions, df_.signed_log1p([-1000, -100, -10, 0, 10, 100, 1000]))


def test_stats_text_gives_sum_largest_smallest_and_counts_non_finite():
    text = df_.stats_text(np.array([-2.0, 0.0, 1500.0, np.nan]))
    assert "sum 1,498" in text and "largest 1,500" in text and "smallest -2" in text
    assert "1 not finite" in text


def test_cell_to_grid_places_known_ids_north_up():
    # PRIO-GRID: id = (row - 1) * 720 + col, row 1 is the southernmost, col 1 the westernmost.
    # 49182 is row 69, column 222 (checked against the row and col columns of a recorded file).
    rows, cols = df_.cell_to_rowcol(np.array([49182, 1, 259200]))
    assert rows.tolist() == [360 - 69, 359, 0]
    assert cols.tolist() == [221, 0, 719]


@pytest.mark.parametrize("bad", [0, -1, 259201])
def test_cell_to_grid_raises_on_unknown_id(bad):
    with pytest.raises(ValueError, match="priogrid"):
        df_.cell_to_rowcol(np.array([bad]))


def test_recorded_value_that_is_missing_raises_instead_of_counting_as_zero():
    import pandas as pd

    rec = pd.DataFrame({"month_id": [5], "priogrid_id": [10], "lr_sb_best": [1.0]})
    with pytest.raises(ValueError, match="recorded"):
        df_.recorded_for(rec, "lr_sb_best", 5, np.array([10, 11]))


def test_forecast_is_the_mean_over_passes_and_picks_the_month():
    units, values = df_.forecast_for(
        np.array([5, 5, 6]), np.array([10, 11, 10]), np.array([[1.0, 3.0], [-2.0, 0.0], [9, 9]]), 5
    )
    assert units.tolist() == [10, 11] and values.tolist() == [2.0, -1.0]


def _write_run(tmp_path, value):
    import pandas as pd

    units = np.array([49182, 49183], dtype=np.int32)
    months = np.arange(505, 541)
    rows = []
    for target in df_.TARGETS:
        folder = tmp_path / "pred" / "origin_0" / target
        folder.mkdir(parents=True)
        time = np.repeat(months, 2).astype(np.int32)
        np.savez(folder / "identifiers.npz", time=time, unit=np.tile(units, 36))
        np.save(folder / "y_pred.npy", np.full((72, 1), value, dtype=np.float32))
    for month in months:
        for unit in units:
            rows.append((month, unit, value, value, value))
    frame = pd.DataFrame(rows, columns=["month_id", "priogrid_id", *df_.TARGETS])
    frame.set_index(["month_id", "priogrid_id"]).to_parquet(tmp_path / "rec.parquet")
    return tmp_path / "pred", tmp_path / "rec.parquet"


def test_all_zero_forecast_still_writes_a_picture_per_violence_type(tmp_path):
    predictions, recorded = _write_run(tmp_path, 0.0)
    written = df_.draw(predictions, recorded, tmp_path / "out", origin=0)
    assert len(written) == 3 and all(p.stat().st_size > 0 for p in written)


@pytest.mark.parametrize("scale", ["counts", "log1p"])
def test_training_pictures_are_written_for_all_zero_arrays(tmp_path, scale):
    zeros = np.zeros((2, 4, 4, 3), dtype=np.float32)
    np.savez(
        tmp_path / "biopsy_x.npz",
        y_reg=zeros, y_hat_reg=zeros, y_cls=zeros, y_hat_cls=zeros, y_hat_forecast=zeros,
        time_indices=np.array([1.0, 2.0]), units=np.array("text"),
    )  # fmt: skip
    written = dt_.draw(tmp_path, tmp_path / "out", scale)
    assert len(written) == 3 and all(p.stat().st_size > 0 for p in written)


def test_training_scale_argument_is_required():
    with pytest.raises(SystemExit):
        dt_.parse_args(["in", "out"])


# --- what reaches the picture (added after the guard audit of 2 January 2027) ---


def test_a_value_below_zero_is_drawn_blue_on_the_forecast_map():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    grid = np.full((df_.HEIGHT, df_.WIDTH), -7.0)
    land = np.ones((df_.HEIGHT, df_.WIDTH), dtype=bool)
    df_._map_panel(ax, grid, land, (-3.0, 3.0), (0, df_.HEIGHT))
    red, _, blue, _ = ax.images[0].get_array()[0, 0]
    plt.close(fig)
    assert blue > red


def _training_arrays(value):
    filled = np.full((2, 4, 4, 3), value, dtype=np.float32)
    zeros = np.zeros_like(filled)
    return {
        "y_reg": filled, "y_hat_reg": filled, "y_hat_forecast": filled,
        "y_cls": zeros, "y_hat_cls": zeros, "time_indices": np.array([1.0, 2.0]),
    }  # fmt: skip


def test_a_value_below_zero_reaches_the_training_picture(tmp_path, monkeypatch):
    kept = []
    monkeypatch.setattr(dt_.plt, "close", kept.append)
    dt_.draw_one(_training_arrays(-7.0), 0, "counts", "title", tmp_path / "x.png")
    drawn = kept[0].axes[0].images[0].get_array()
    assert float(drawn.min()) == pytest.approx(-np.log(8.0))


def test_training_draw_passes_the_given_scale_on(tmp_path, monkeypatch):
    np.savez(tmp_path / "biopsy_x.npz", **_training_arrays(0.0))
    seen = []
    monkeypatch.setattr(
        dt_, "draw_one", lambda arrays, channel, scale, title, path: seen.append(scale)
    )
    dt_.draw(tmp_path, tmp_path / "out", "log1p")
    assert seen == ["log1p"] * 3


def test_recorded_and_forecast_panels_get_one_pair_of_limits(tmp_path, monkeypatch):
    seen = []
    real = df_._map_panel

    def spy(ax, grid, land, limits, extent_rows):
        seen.append(tuple(limits))
        return real(ax, grid, land, limits, extent_rows)

    monkeypatch.setattr(df_, "_map_panel", spy)
    cells = np.array([49182, 49183])
    panels = [(cells, np.array([5.0, 0.0]), np.array([500.0, 0.0]))]
    df_.draw_one("lr_sb_best", 0, [1], panels, 505, tmp_path)
    assert len(seen) == 2 and len(set(seen)) == 1
    assert seen[0][1] == pytest.approx(np.log(501.0))


def test_recorded_values_are_matched_by_cell_id_not_by_position():
    import pandas as pd

    frame = pd.DataFrame(
        {"month_id": [5, 5, 5], "priogrid_id": [11, 10, 12], "lr_sb_best": [2.0, 1.0, 3.0]}
    )
    got = df_.recorded_for(frame, "lr_sb_best", 5, np.array([10, 11]))
    assert got.tolist() == [1.0, 2.0]


def test_a_stored_missing_recorded_value_raises():
    import pandas as pd

    frame = pd.DataFrame(
        {"month_id": [5, 5], "priogrid_id": [10, 11], "lr_sb_best": [1.0, np.nan]}
    )
    with pytest.raises(ValueError):
        df_.recorded_for(frame, "lr_sb_best", 5, np.array([10, 11]))


def test_to_grid_places_several_unsorted_ids():
    grid = df_.to_grid(np.array([721, 2, 1]), np.array([3.0, 2.0, 1.0]))
    assert grid[359, 0] == 1.0 and grid[359, 1] == 2.0 and grid[358, 0] == 3.0


def test_histogram_counts_only_cells_that_are_not_zero_and_keeps_values_below_zero():
    edges = df_.histogram_edges((-np.log(1001.0), np.log(1001.0)), any_below_zero=True, bins=4)
    counts, kept = df_.nonzero_histogram(np.array([0.0, 0.0, -50.0, 3.0, 900.0, np.nan]), edges)
    assert kept == 3 and counts.sum() == 3
    assert counts[:2].sum() == 1 and counts[2:].sum() == 2


def test_histogram_starts_at_zero_when_nothing_is_below_zero():
    edges = df_.histogram_edges((-5.0, 5.0), any_below_zero=False, bins=10)
    assert edges[0] == 0.0 and edges[-1] == 5.0 and len(edges) == 11


def test_recorded_and_forecast_histograms_share_their_bins(tmp_path, monkeypatch):
    seen = []
    real = df_.nonzero_histogram

    def spy(values, edges):
        seen.append(tuple(edges))
        return real(values, edges)

    monkeypatch.setattr(df_, "nonzero_histogram", spy)
    cells = np.array([49182, 49183])
    panels = [(cells, np.array([5.0, 0.0]), np.array([500.0, -2.0]))] * 2
    df_.draw_one("lr_sb_best", 0, [1, 12], panels, 505, tmp_path)
    assert len(seen) == 4 and len(set(seen)) == 1 and seen[0][0] < 0


def test_zero_means_less_than_half_a_death_either_side():
    values = np.array([0.0, 0.49, -0.49, 0.5, -0.5, 3.0, np.nan])
    assert df_.is_zero(values).tolist() == [True, True, True, False, False, False, False]


def test_zero_counts_count_each_side_and_sum_what_the_zero_cells_hold():
    recorded = np.array([0.0, 0.0, 4.0, 0.0])
    forecast = np.array([0.25, 7.0, -0.25, 0.5])
    assert df_.zero_counts(recorded, forecast) == {
        "recorded_zero": 3, "value_zero": 2, "value_zero_sum": 0.0,
    }  # fmt: skip


def test_size_groups_at_their_edges_and_below_zero():
    values = np.array([0.0, 0.49, 0.5, 2.49, 2.5, 9.49, 9.5, 99.49, 99.5, 6012.0])
    assert df_.size_group(values).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert df_.size_group(np.array([-0.49, -0.5, -30.0])).tolist() == [0, -1, -1]


def test_size_table_counts_each_cell_once_and_shares_are_of_the_column():
    recorded = np.array([0.0, 0.0, 0.0, 1.0, 5.0, 5.0, 50.0, 50.0, 50.0, 50.0, 700.0])
    forecast = np.array([0.0, 0.1, 4.0, 0.0, 5.0, 40.0, 0.0, 2.0, 20.0, 30.0, 8.0])
    rows, counts, totals, shares = df_.size_table(recorded, forecast)
    assert rows == [0, 1, 2, 3, 4]
    assert counts.tolist() == [
        [2, 1, 0, 1, 0],
        [0, 0, 0, 1, 0],
        [1, 0, 1, 0, 1],
        [0, 0, 1, 2, 0],
        [0, 0, 0, 0, 0],
    ]
    assert totals.tolist() == [3, 1, 2, 4, 1] and counts.sum() == recorded.size
    assert shares[3, 3] == pytest.approx(0.5) and shares[0, 0] == pytest.approx(2 / 3)
    assert shares.sum(axis=0).tolist() == pytest.approx([1.0] * 5)


def test_size_table_is_all_on_the_diagonal_when_every_cell_has_the_right_size():
    recorded = np.array([0.0, 2.0, 6.0, 60.0, 900.0, 0.0])
    _, counts, totals, shares = df_.size_table(recorded, recorded * 1.1)
    assert np.diag(shares).tolist() == [1.0] * 5
    assert counts.sum() == np.trace(counts) == recorded.size


def test_size_table_gets_a_row_for_values_below_zero_and_leaves_out_what_is_not_finite():
    recorded = np.array([0.0, 3.0, 3.0, 3.0])
    rows, counts, totals, _ = df_.size_table(recorded, np.array([-2.0, 3.0, np.nan, -0.2]))
    assert rows == [-1, 0, 1, 2, 3, 4]
    assert counts[0].tolist() == [1, 0, 0, 0, 0] and counts[1].tolist() == [0, 0, 1, 0, 0]
    assert totals.tolist() == [1, 0, 2, 0, 0]
    assert df_.size_table(recorded, recorded)[0] == [0, 1, 2, 3, 4]


def test_the_table_panel_prints_count_and_share_and_shades_by_the_share():
    recorded = np.array([0.0] * 9 + [5.0, 5.0, 5.0, 5.0])
    forecast = np.array([0.0] * 9 + [5.0, 0.0, 0.0, 0.0])
    fig, ax = df_.plt.subplots()
    df_._table_panel(ax, recorded, forecast, "body")
    words = [t.get_text() for t in ax.texts]
    assert "9" in words and "100%" in words and "25%" in words and "75%" in words
    squares = {
        (round(p.get_x() + 0.5, 2), round(p.get_y() + 0.5, 2)): p.get_facecolor()
        for p in ax.patches if p.get_fill()
    }  # fmt: skip
    right, missed, empty = squares[(2.12, 2.12)], squares[(2.12, 0.0)], squares[(3.12, 3.12)]
    assert sum(missed[:3]) < sum(right[:3]) < sum(empty[:3])
    assert [t.get_text() for t in ax.get_xticklabels()][2] == "3\u20139\n4 cells"
    assert ax.get_ylabel() == "body deaths in the cell"
    assert sum(1 for p in ax.patches if not p.get_fill()) == 5
    df_.plt.close(fig)


def test_the_kind_of_picture_must_be_stated_on_the_command_line():
    with pytest.raises(SystemExit):
        df_.main(["pred", "rec", "out"])


def test_the_title_names_the_kind_that_is_drawn(tmp_path, monkeypatch):
    kept = []
    monkeypatch.setattr(df_.plt, "close", kept.append)
    cells = np.array([49182, 49183])
    panels = [(cells, np.array([5.0, 0.0]), np.array([500.0, -2.0]))]
    df_.draw_one("lr_sb_best", 0, [1], panels, 505, tmp_path, "body")
    fig = kept[0]
    assert "recorded and BODY;" in fig.get_suptitle()
    assert fig.axes[1].get_title().startswith("body, forecast month 1")
