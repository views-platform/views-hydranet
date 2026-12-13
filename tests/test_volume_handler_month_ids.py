"""`VolumeHandler.month_ids()` reads the month of every time step out of the data (issue #695).

It exists so that code which must know which months a volume holds can measure them, instead of
trusting a config that says which months it should hold.
"""

import numpy as np
import pytest
import torch

from views_hydranet.utils.volume_handler import VolumeHandler

CHANNELS = ["month_id", "priogrid_gid", "lr_sb"]


def handler_for(months, height=3, width=4, as_tensor=False, channels=CHANNELS) -> VolumeHandler:
    data = np.zeros((len(months), height, width, len(channels)), dtype=np.float32)
    data[..., channels.index("month_id")] = np.asarray(months, dtype=np.float32).reshape(-1, 1, 1)
    data[..., channels.index("priogrid_gid")] = np.arange(
        1, height * width + 1, dtype=np.float32
    ).reshape(height, width)
    data[..., channels.index("lr_sb")] = np.random.default_rng(0).random(
        (len(months), height, width)
    )
    return VolumeHandler(
        data=torch.from_numpy(data) if as_tensor else data,
        axes=("T", "H", "W", "C"),
        channel_map=channels,
        time_col="month_id",
        id_col="priogrid_gid",
        spatial_cols=("row", "col"),
        identity_cols=("month_id", "priogrid_gid"),
        feature_cols=("lr_sb",),
    )


@pytest.mark.parametrize("as_tensor", [False, True], ids=["numpy", "torch"])
def test_it_returns_the_month_of_every_step(as_tensor):
    months = handler_for(range(431, 440), as_tensor=as_tensor).month_ids()
    assert isinstance(months, np.ndarray) and months.dtype.kind == "i"
    np.testing.assert_array_equal(months, np.arange(431, 440))


def test_a_slice_in_time_returns_the_months_of_the_slice():
    part = handler_for(range(431, 440)).slice_time(2, 6)
    np.testing.assert_array_equal(part.month_ids(), [433, 434, 435, 436])


def test_the_extension_into_the_future_continues_the_months():
    future = handler_for(range(431, 440)).extrapolate_time(3)
    np.testing.assert_array_equal(future.month_ids(), [440, 441, 442])


def test_the_months_are_read_and_not_assumed_to_be_consecutive():
    np.testing.assert_array_equal(handler_for([7, 9, 10, 30]).month_ids(), [7, 9, 10, 30])


def test_the_months_come_back_step_by_step_and_not_sorted_or_made_unique():
    np.testing.assert_array_equal(handler_for([9, 7, 7, 30]).month_ids(), [9, 7, 7, 30])


def test_the_time_channel_is_found_by_its_name_and_not_by_its_position():
    handler = handler_for(range(50, 55), channels=["priogrid_gid", "lr_sb", "month_id"])
    np.testing.assert_array_equal(handler.month_ids(), np.arange(50, 55))


@pytest.mark.parametrize("order", [(3, 0, 1, 2), (1, 2, 3, 0), (1, 0, 3, 2)])
def test_the_axes_can_be_in_any_order(order):
    handler = handler_for(range(50, 55), height=2, width=7)._permute(order)
    np.testing.assert_array_equal(handler.month_ids(), np.arange(50, 55))


def test_a_flipped_volume_has_the_same_months():
    handler = handler_for(range(50, 55))
    np.testing.assert_array_equal(handler.flip("H").month_ids(), np.arange(50, 55))
    np.testing.assert_array_equal(handler.flip("W").month_ids(), np.arange(50, 55))


def test_a_time_channel_that_does_not_hold_whole_months_is_refused():
    with pytest.raises(ValueError, match="not a whole month"):
        handler_for([100.0, 101.0, 101.5]).month_ids()


@pytest.mark.parametrize("as_tensor", [False, True], ids=["numpy", "torch"])
@pytest.mark.parametrize("planted", [999.0, 0.0], ids=["a_later_month", "a_cell_left_at_zero"])
def test_a_step_whose_cells_disagree_on_the_month_is_refused(as_tensor, planted):
    handler = handler_for(range(431, 440), as_tensor=as_tensor)
    handler.data[4, 1, 2, 0] = planted
    with pytest.raises(ValueError, match="more than one month"):
        handler.month_ids()
