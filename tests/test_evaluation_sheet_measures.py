"""The numbers of the evaluation sheet (`views_hydranet.evaluation_sheet.measures`)."""

import warnings

import numpy as np
import pytest

from views_hydranet.evaluation_sheet import measures


def test_the_drawn_scale_is_signed_log1p_and_keeps_values_below_zero():
    drawn = measures.signed_log1p(np.array([-99.0, 0.0, 99.0]))
    assert drawn.tolist() == pytest.approx([-np.log(100.0), 0.0, np.log(100.0)])


def test_colour_limits_are_one_symmetric_pair_for_all_arrays():
    low, high = measures.colour_limits([np.array([0.0, 9.0]), np.array([-99.0, 1.0])])
    assert (low, high) == pytest.approx((-np.log(100.0), np.log(100.0)))


def test_colour_limits_of_all_zero_or_nothing_finite_are_not_degenerate():
    assert measures.colour_limits([np.zeros(4)]) == pytest.approx((-np.log(2.0), np.log(2.0)))
    assert measures.colour_limits([np.array([np.nan, np.inf, -np.inf])])[1] > 0


def test_ticks_are_labelled_in_deaths():
    positions, labels = measures.death_ticks(np.log1p(1000.0))
    assert labels == ["-1,000", "-100", "-10", "0", "10", "100", "1,000"]
    assert positions.tolist() == pytest.approx(
        [-np.log(1001.0), -np.log(101.0), -np.log(11.0), 0.0]
        + [np.log(11.0), np.log(101.0), np.log(1001.0)]
    )
    assert measures.death_ticks(np.log1p(20.0))[1] == ["-10", "-1", "0", "1", "10"]


def test_cells_are_placed_north_up_by_their_priogrid_id():
    rows, cols = measures.cell_to_rowcol([1, 720, 721, 259200])
    assert rows.tolist() == [359, 359, 358, 0] and cols.tolist() == [0, 719, 0, 719]


@pytest.mark.parametrize("bad", [0, -5, 259201])
def test_an_id_outside_the_grid_is_an_error(bad):
    with pytest.raises(ValueError, match="unknown priogrid id"):
        measures.cell_to_rowcol([1, bad])


def test_to_grid_places_unsorted_ids_and_leaves_the_rest_empty():
    grid = measures.to_grid([721, 1, 259200], [-3.0, 5.0, 7.0])
    assert grid[358, 0] == -3.0 and grid[359, 0] == 5.0 and grid[0, 719] == 7.0
    assert np.isnan(grid).sum() == 360 * 720 - 3


def test_zero_means_under_half_a_death_either_side():
    values = np.array([0.0, 0.49, -0.49, 0.5, -0.5, 3.0, np.nan, np.inf])
    assert measures.is_zero(values).tolist() == [True, True, True] + [False] * 5


def test_zero_counts_count_each_side_on_its_own():
    recorded = np.array([0.0, 0.0, 4.0, 0.0])
    value = np.array([0.25, 7.0, -0.25, 0.5])
    assert measures.zero_counts(recorded, value) == {"recorded": 3, "value": 2}


def test_the_histogram_counts_only_cells_that_are_not_zero_and_keeps_those_below_zero():
    edges = measures.histogram_edges((-np.log(101.0), np.log(101.0)), True, bins=2)
    counts, n = measures.nonzero_histogram(np.array([0.0, 0.2, -4.0, 6.0, 30.0, np.nan]), edges)
    assert counts.tolist() == [1, 2] and n == 3


def test_the_histogram_starts_at_zero_when_nothing_is_below_zero():
    limits = (-5.0, 5.0)
    assert measures.histogram_edges(limits, False)[0] == 0.0
    assert measures.histogram_edges(limits, True)[0] == -5.0
    assert measures.histogram_edges(limits, False)[-1] == 5.0
    assert len(measures.histogram_edges(limits, False)) == 41


def test_size_groups_at_their_edges_and_below_zero():
    values = np.array([0.0, 0.49, 0.5, 2.49, 2.5, 9.49, 9.5, 99.49, 99.5, 6012.0])
    assert measures.size_group(values).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert measures.size_group(np.array([-0.49, -0.5, -30.0])).tolist() == [0, -1, -1]


def test_the_size_table_counts_each_cell_once_and_shares_are_of_the_column():
    recorded = np.array([0.0, 0.0, 0.0, 1.0, 5.0, 5.0, 50.0, 50.0, 50.0, 50.0, 700.0])
    value = np.array([0.0, 0.1, 4.0, 0.0, 5.0, 40.0, 0.0, 2.0, 20.0, 30.0, 8.0])
    rows, counts, totals, shares = measures.size_table(recorded, value)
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


def test_the_size_table_is_all_on_the_diagonal_when_every_cell_has_the_right_size():
    recorded = np.array([0.0, 2.0, 6.0, 60.0, 900.0, 0.0])
    _, counts, _, shares = measures.size_table(recorded, recorded * 1.1)
    assert np.diag(shares).tolist() == [1.0] * 5
    assert counts.sum() == np.trace(counts) == recorded.size


def test_the_size_table_gets_a_row_below_zero_and_leaves_out_what_is_not_finite():
    recorded = np.array([0.0, 3.0, 3.0, 3.0, 3.0])
    value = np.array([-2.0, 3.0, np.nan, -0.2, np.inf])
    rows, counts, totals, _ = measures.size_table(recorded, value)
    assert rows == [-1, 0, 1, 2, 3, 4]
    assert counts[0].tolist() == [1, 0, 0, 0, 0] and counts[1].tolist() == [0, 0, 1, 0, 0]
    assert totals.tolist() == [1, 0, 2, 0, 0]
    assert measures.size_table(recorded, recorded)[0] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    "value",
    [np.full(6, np.nan), np.zeros(6), np.full(6, 1e15), np.full(6, -1e15), np.array([])],
    ids=["nothing finite", "all zero", "very large", "very far below zero", "no cells"],
)
def test_the_numbers_hold_at_the_extremes(value):
    recorded = np.array([0.0, 0.0, 1.0, 5.0, 50.0, 500.0])[: value.size]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rows, counts, totals, shares = measures.size_table(recorded, value)
        limits = measures.colour_limits([recorded, value])
        edges = measures.histogram_edges(limits, bool(np.any(value < 0)))
        in_bins, kept = measures.nonzero_histogram(value, edges)
    finite = int(np.isfinite(value).sum())
    assert counts.sum() == totals.sum() == finite
    assert np.isfinite(shares).all() and shares.max(initial=0.0) <= 1.0
    assert limits[0] == -limits[1] and limits[1] > 0 and np.isfinite(limits[1])
    assert in_bins.sum() == kept == int((np.isfinite(value) & (np.abs(value) >= 0.5)).sum())


def test_summary_text_gives_sum_largest_smallest_and_counts_what_is_not_finite():
    text = measures.summary_text(np.array([1.0, -2.5, 3000.0, np.nan, np.inf]))
    assert text == "sum 2,998, largest 3,000, smallest -2.5 deaths, 2 not finite (black)"
    assert measures.summary_text(np.array([np.nan])) == "no finite value, 1 not finite (black)"


def test_a_share_is_never_rounded_to_100_or_to_0_when_it_is_not():
    shares = [0.0, 0.0004, 0.005, 0.0099, 0.01, 0.25, 0.99, 0.9951, 64469 / 64519, 1.0]
    assert [measures.share_text(s) for s in shares] == [
        "0%",
        "<1%",
        "<1%",
        "<1%",
        "1%",
        "25%",
        "99%",
        ">99%",
        ">99%",
        "100%",
    ]
