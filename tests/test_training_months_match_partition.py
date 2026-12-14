"""Training uses exactly the months the partition's training range names, and evaluation scores
exactly the months its test range names (issue #695).

What went wrong. Training used to end at "the last month of the data, minus the forecast length".
The data runs to the end of the test set, and the test set is longer than the forecast, so
calibration models trained on the first months of their own test set and forecasting models never
saw their newest months. Eight project records said the partition had been verified. Each one
read the config. None looked at the months training actually used.

So these tests look at the months training actually uses, and at the months a forecast actually
covers. A real manager trains the real model on a small data file and then forecasts with it.
Nothing between the data file and the trained weights is replaced: only the part of the manager
that views-pipeline-core normally sets up (paths and the config) is supplied by hand.

The partition tables are made up, and differ in every length, so that a rule which is only right
for one set of numbers fails here. Each table has the format of a model's `config_partitions.py`,
and the config carries it under the run type's name, as a real run's config does.
"""

import json
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

import views_hydranet
from views_hydranet.manager.hydranet_manager import HydranetManager
from views_hydranet.train import train_model
from views_hydranet.train.train_model import train_model_artifact
from views_hydranet.utils.config_initializer import ConfigInitializer, HydraNetConfig
from views_hydranet.utils.curriculum import CurriculumLearner
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator
from views_hydranet.utils.model_artifact_fetcher import ModelArtifactFetcher
from views_hydranet.utils.volume_sampler import VolumeSampler

FEATURES = ["lr_sb", "lr_ns", "lr_os"]
OCCURRENCE = ["by_sb", "by_ns", "by_os"]


@dataclass(frozen=True)
class Table:
    """One made-up case: the run type, the partition table, the forecast length, the grid."""

    run_type: str
    partitions: dict
    n_steps: int
    height: int = 8
    width: int = 8
    file_ends_at: int | None = None  # set when the data file runs past what the run type gets

    @property
    def train(self) -> tuple[int, int]:
        return self.partitions[self.run_type]["train"]

    @property
    def test(self) -> tuple[int, int]:
        return self.partitions[self.run_type]["test"]

    @property
    def frame(self) -> tuple[int, int]:
        """First and last month of the data a run receives.

        The rule is views-pipeline-core's (`resolve_month_range`): calibration and validation get
        the first training month to the last test month; forecasting gets the training range only,
        because its test months lie in the future.
        """
        last = self.train[1] if self.run_type == "forecasting" else self.test[1]
        return self.train[0], self.file_ends_at or last


TABLES = {
    "test_longer_than_forecast": Table(
        "calibration",
        {
            "calibration": {"train": (300, 313), "test": (314, 321)},
            "validation": {"train": (300, 321), "test": (322, 329)},
            "forecasting": {"train": (300, 340), "test": (341, 344)},
        },
        n_steps=3,
    ),
    "test_as_long_as_forecast": Table(
        "calibration", {"calibration": {"train": (40, 52), "test": (53, 56)}}, n_steps=4
    ),
    "forecast_of_one_month": Table(
        "calibration", {"calibration": {"train": (210, 219), "test": (220, 224)}}, n_steps=1
    ),
    "test_many_times_the_forecast": Table(
        "calibration", {"calibration": {"train": (77, 85), "test": (86, 105)}}, n_steps=2
    ),
    "gap_before_the_test_set": Table(
        "calibration", {"calibration": {"train": (500, 509), "test": (513, 518)}}, n_steps=3
    ),
    # Its data file also runs past the last test month, as a stale or wrongly fetched file would.
    "validation_beside_calibration": Table(
        "validation",
        {
            "calibration": {"train": (300, 313), "test": (314, 321)},
            "validation": {"train": (300, 321), "test": (322, 329)},
        },
        n_steps=3,
        file_ends_at=333,
    ),
    "forecasting": Table(
        "forecasting",
        {
            "calibration": {"train": (150, 158), "test": (159, 164)},
            "forecasting": {"train": (150, 167), "test": (168, 171)},
        },
        n_steps=3,
    ),
    # A forecasting data file normally ends at the last training month. This one does not, as a
    # stale or wrongly fetched file would not: the cut must hold for forecasting too. Its test
    # range does not start right after training, so "the last training month" and "the month
    # before the first test month" are different months.
    "forecasting_file_with_later_months": Table(
        "forecasting",
        {
            "calibration": {"train": (150, 158), "test": (159, 164)},
            "forecasting": {"train": (150, 167), "test": (170, 173)},
        },
        n_steps=3,
        file_ends_at=173,
    ),
    # The same for calibration: a file that runs past the last test month.
    "calibration_file_with_later_months": Table(
        "calibration",
        {"calibration": {"train": (60, 70), "test": (71, 77)}},
        n_steps=2,
        file_ends_at=80,
    ),
    # The grid is wider than the window, so WHERE a window is placed can differ between runs.
    "wide_grid": Table(
        "calibration",
        {"calibration": {"train": (9, 20), "test": (21, 27)}},
        n_steps=5,
        width=16,
    ),
}
WITH_LATER_MONTHS = [name for name, t in TABLES.items() if t.frame[1] > t.train[1]]
EVALUATED = [name for name, t in TABLES.items() if t.run_type != "forecasting"]
FORECAST = [name for name, t in TABLES.items() if t.run_type == "forecasting"]


def make_config(table: Table) -> dict:
    return {
        "run_type": table.run_type,
        **table.partitions,
        "steps": list(range(1, table.n_steps + 1)),
        "time_steps": table.n_steps,
        "features": FEATURES,
        "regression_targets": FEATURES,
        "classification_targets": OCCURRENCE,
        "height": table.height,
        "width": table.width,
        "index_names": ["month_id", "priogrid_gid"],
        "identity_cols": ["priogrid_gid", "month_id"],
        "time_col": "month_id",
        "id_col": "priogrid_gid",
        "spatial_cols": ["row", "col"],
        "row_offset": 0,
        "col_offset": 0,
        "model": "HydraBNUNet06_LSTM4",
        "window_dim": 8,
        "input_channels": len(FEATURES),
        "output_channels": 1,
        "total_hidden_channels": 8,
        "dropout_rate": 0.0,
        "weight_init": "xavier_norm",
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "scheduler": "WarmupDecay",
        "warmup_steps": 1,
        # As every model config in views-models has it. Unfrozen, the optimizer gets a second
        # parameter group that the scheduler does not know, and PyTorch 2.15 stops there (C-437).
        "freeze_multitask_balancer": True,
        "total_lessons": 2,
        "windows_per_lesson": 1,
        "clip_grad_norm": True,
        "body": "mse_softplus_point",
        "max_forecast_to_training_ratio": 1000.0,  # ADR-082: required for this body
        "loss_class": "weighted_bce",
        "loss_class_pos_weight": 1.0,
        "n_posterior_samples": 2,
        "np_seed": 7,
        "torch_seed": 7,
        "min_events": 0,
        "slope_ratio": 1.0,
        "roof_ratio": 1.0,
        "max_ratio": 0.9,
        "min_ratio": 0.1,
        "freeze_h": "none",
        "sampling_strategy": "threshold",
        "evaluation_mode": "point",
        "aggregate_method": "arithmetic_mean",
        "prediction_format": "prediction_frame",
        "transformations": {"identity": FEATURES},
        "derivations": {
            "binary": [
                {"from": feature, "to": flag, "threshold": 0}
                for feature, flag in zip(FEATURES, OCCURRENCE)
            ]
        },
        "diagnostic_visualizations": False,
        "random_flips": False,
        "sweep": False,
    }


def make_frame(table: Table, months: tuple[int, int] | None = None) -> pd.DataFrame:
    """Small random counts for every cell and month of the frame.

    `months` replaces the frame's first and last month, for a data file that does not hold the
    months it should.

    One cell is given an event in every month and feature AFTER the training range, and none
    inside it. No other cell can then have events in more months than that one, so any count that
    reads a month it should not have read comes out visibly larger.
    """
    first, last = months or table.frame
    rng = np.random.default_rng(0)
    rows = []
    for month in range(first, last + 1):
        for row in range(table.height):
            for col in range(table.width):
                counts = rng.poisson(0.4, len(FEATURES)).astype(float)
                if (row, col) == (0, 0):
                    counts[:] = 0.0 if month <= table.train[1] else 5.0
                rows.append((month, row * table.width + col + 1, row, col, *counts))
    frame = pd.DataFrame(rows, columns=["month_id", "priogrid_gid", "row", "col", *FEATURES])
    return frame.set_index(["month_id", "priogrid_gid"])


def with_changed_month(frame: pd.DataFrame, month: int) -> pd.DataFrame:
    """A copy of the frame in which one month has other values."""
    changed = frame.copy()
    in_month = changed.index.get_level_values("month_id") == month
    assert in_month.any(), f"month {month} is not in the frame"
    changed.loc[in_month, FEATURES] = changed.loc[in_month, FEATURES] + 3.0
    return changed


class _Paths:
    """The two folders the manager reads and writes, and where the newest saved model is."""

    def __init__(self, root):
        self.data_raw = root
        self.artifacts = root / "artifacts"
        self.artifacts.mkdir()

    def get_latest_model_artifact_path(self, run_type: str):
        return max(self.artifacts.glob(f"{run_type}_model_*.pt"))


class _Manager(HydranetManager):
    """The real manager. Only what views-pipeline-core sets up is supplied here by hand."""

    def __init__(self, config: dict, root) -> None:
        self._config = config
        self._model_path = _Paths(root)
        self.device = torch.device("cpu")
        self.run_timestamp = "test"

    @property
    def configs(self) -> dict:
        return self._config

    @configs.setter
    def configs(self, value: dict) -> None:
        self._config = dict(value)


@dataclass
class Run:
    """What one training run did."""

    window_months: list  # the month numbers of every window that was drawn
    curriculum_maxima: list  # the maxima of every curriculum that was set up
    weights: dict
    manager: HydranetManager
    model: torch.nn.Module


def train(table: Table, root, frame: pd.DataFrame | None = None, config: dict | None = None):
    """Write the frame to disk, train through the real manager, report what happened."""
    frame = make_frame(table) if frame is None else frame
    root.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(root / f"{table.run_type}_viewser_df.parquet")
    manager = _Manager(make_config(table) if config is None else config, root)

    window_months, learners = [], []
    draw, set_up = VolumeSampler.get_batch, CurriculumLearner.__init__

    def recording_draw(sampler, *args, **kwargs):
        batch, qualified = draw(sampler, *args, **kwargs)
        for window in batch:
            months = window.data[:, 0, 0, window.channel_map.index(window.time_col)]
            window_months.append(months.astype(int))
        return batch, qualified

    def recording_set_up(learner, *args, **kwargs):
        set_up(learner, *args, **kwargs)
        learners.append(learner)

    with (
        patch.object(VolumeSampler, "get_batch", recording_draw),
        patch.object(CurriculumLearner, "__init__", recording_set_up),
    ):
        model = manager._train_model_artifact()

    assert learners, "no curriculum was set up"
    weights = {name: value.clone() for name, value in model.state_dict().items()}
    maxima = [dict(learner.subject_maxima) for learner in learners]
    return Run(window_months, maxima, weights, manager, model)


def same_weights(one: dict, other: dict) -> bool:
    return one.keys() == other.keys() and all(torch.equal(one[k], other[k]) for k in one)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Each table is trained once and shared by the tests that only read the result."""
    done = {}

    def run_for(name: str) -> Run:
        if name not in done:
            done[name] = train(TABLES[name], tmp_path_factory.mktemp(name))
        return done[name]

    return run_for


@pytest.mark.parametrize("name", TABLES)
def test_every_training_window_holds_exactly_the_training_months(name, trained):
    first, last = TABLES[name].train
    run = trained(name)
    assert run.window_months, "no window was drawn, so nothing was checked"
    for months in run.window_months:
        np.testing.assert_array_equal(months, np.arange(first, last + 1))


def most_active_cell_in_training(table: Table) -> dict:
    """Per subject, the largest number of TRAINING months with an event in any one cell.

    The curriculum's subjects are the three counts and their three occurrence flags. A flag is
    set exactly when its count is above zero, so the two have the same number.
    """
    return most_active_cell(table, up_to=table.train[1])


def most_active_cell(table: Table, up_to: int) -> dict:
    rows = make_frame(table).reset_index()
    rows = rows[rows.month_id <= up_to]
    maxima = {}
    for feature, flag in zip(FEATURES, OCCURRENCE):
        months_with_event = (rows[feature] != 0).groupby(rows.priogrid_gid).sum()
        maxima[feature] = maxima[flag] = float(months_with_event.max())
    return maxima


@pytest.mark.parametrize("name", WITH_LATER_MONTHS)
def test_the_curriculum_counts_training_months_only(name, trained):
    table = TABLES[name]
    expected = most_active_cell_in_training(table)
    whole_file = most_active_cell(table, up_to=table.frame[1])
    assert expected != whole_file, "the data cannot tell the two counts apart"
    assert trained(name).curriculum_maxima == [expected]


def test_training_twice_on_the_same_data_gives_the_same_weights(trained, tmp_path):
    """Without this, the three tests below would mean nothing."""
    name = "test_longer_than_forecast"
    assert same_weights(trained(name).weights, train(TABLES[name], tmp_path).weights)


@pytest.mark.parametrize(
    "name",
    [
        "test_longer_than_forecast",
        "gap_before_the_test_set",
        "validation_beside_calibration",
        "forecasting_file_with_later_months",
        "wide_grid",
    ],
)
def test_months_after_the_training_range_never_change_the_weights(name, trained, tmp_path):
    table = TABLES[name]
    frame = make_frame(table)
    for month in range(table.train[1] + 1, table.frame[1] + 1):
        frame = with_changed_month(frame, month)
    assert same_weights(trained(name).weights, train(table, tmp_path, frame).weights)


@pytest.mark.parametrize("name", ["test_longer_than_forecast", "forecasting"])
@pytest.mark.parametrize("which", ["first", "last"])
def test_the_first_and_the_last_training_month_change_the_weights(name, which, trained, tmp_path):
    """For forecasting, the last training month is the newest month of the data."""
    table = TABLES[name]
    month = table.train[0] if which == "first" else table.train[1]
    frame = with_changed_month(make_frame(table), month)
    assert not same_weights(trained(name).weights, train(table, tmp_path, frame).weights)


def test_months_after_the_training_range_never_change_the_loss_normalisation(tmp_path):
    """With `loss_normalization: "initial"` (the setting of the models in use), a pass before
    training measures the size of each loss on windows of its own, from a sampler and a curriculum
    of its own. The result is divided into the loss, so it reaches the weights."""
    table = TABLES["test_longer_than_forecast"]
    config = {
        **make_config(table),
        "loss_normalization": "initial",
        "loss_normalization_lessons": 1,
    }
    frame = make_frame(table)
    changed = frame
    for month in range(table.train[1] + 1, table.frame[1] + 1):
        changed = with_changed_month(changed, month)
    one = train(table, tmp_path / "one", frame, dict(config))
    other = train(table, tmp_path / "other", changed, dict(config))

    assert len(one.curriculum_maxima) > 1, "the pass before training did not run"
    assert all(m == most_active_cell_in_training(table) for m in one.curriculum_maxima)
    for months in one.window_months:
        np.testing.assert_array_equal(months, np.arange(table.train[0], table.train[1] + 1))
    assert same_weights(one.weights, other.weights)


@pytest.mark.parametrize("name", ["test_longer_than_forecast", "wide_grid"])
def test_training_on_a_frame_cut_by_hand_gives_the_same_weights(name, trained, tmp_path):
    """The months after the training range can be removed from the data without any effect."""
    table = TABLES[name]
    frame = make_frame(table)
    cut = frame[frame.index.get_level_values("month_id") <= table.train[1]]
    assert same_weights(trained(name).weights, train(table, tmp_path, cut).weights)


@pytest.mark.parametrize(
    "name", ["test_longer_than_forecast", "validation_beside_calibration", "forecasting"]
)
def test_training_stops_when_the_config_has_no_partition_for_the_run_type(name, tmp_path):
    """The entries of the other run types stay in the config. None of them may be used instead."""
    table = TABLES[name]
    config = make_config(table)
    del config[table.run_type]
    assert any(other in config for other in ("calibration", "validation", "forecasting"))
    with pytest.raises(ValueError, match="partition table"):
        train(table, tmp_path, config=config)


@pytest.mark.parametrize("entry", [None, {}, {"test": (314, 321)}], ids=["none", "empty", "test"])
def test_training_stops_when_the_entry_has_no_training_range(entry, tmp_path):
    table = TABLES["test_longer_than_forecast"]
    config = make_config(table)
    config[table.run_type] = entry
    with pytest.raises(ValueError, match="partition table"):
        train(table, tmp_path, config=config)


@pytest.mark.parametrize(
    "broken_range",
    [
        None,
        (300,),
        (300, 313, 321),
        "300-313",
        "31",
        ("first", "last"),
        (300.0, 313.0),
        (300, "313"),
        (313, 300),
        (True, True),
    ],
    ids=[
        "none",
        "one_month",
        "three_months",
        "text",
        "two_characters",
        "words",
        "decimals",
        "number_and_text",
        "last_before_first",
        "true_and_true",
    ],
)
def test_training_stops_when_the_training_range_is_not_two_months(broken_range, tmp_path):
    """A range that cannot be read as (first month, last month) is refused, never interpreted."""
    table = TABLES["test_longer_than_forecast"]
    config = make_config(table)
    config[table.run_type] = {"train": broken_range, "test": table.test}
    with pytest.raises(ValueError, match="partition table"):
        train(table, tmp_path, config=config)


# ── The check before training, and the record of what was trained ───────────────────────────────


def saved_record(root) -> dict:
    """The record written beside the one saved model."""
    records = list((root / "artifacts").glob("*.pt.config.json"))
    assert len(records) == 1, f"expected one saved model, found {len(records)}"
    return json.loads(records[0].read_text())


FAULTS = [
    "starts_one_month_late",
    "starts_early",
    "ends_one_month_early",
    "ends_a_forecast_length_early",
    "one_month_short_at_both_ends",
    "the_right_number_of_months_one_month_too_early",
]


def faulty_months(table: Table, fault: str) -> tuple[int, int]:
    """First and last month of a data file that does not hold the training months."""
    first, last = table.train
    return {
        "starts_one_month_late": (first + 1, table.frame[1]),
        "starts_early": (first - 5, table.frame[1]),
        "ends_one_month_early": (first, last - 1),
        # What the rule before #695 produced: the data's last month minus the forecast length.
        "ends_a_forecast_length_early": (first, last - table.n_steps),
        "one_month_short_at_both_ends": (first + 1, last - 1),
        "the_right_number_of_months_one_month_too_early": (first - 1, last - 1),
    }[fault]


@pytest.mark.parametrize(
    "name", ["test_longer_than_forecast", "validation_beside_calibration", "forecasting"]
)
@pytest.mark.parametrize("fault", FAULTS)
def test_training_stops_when_the_data_does_not_hold_the_training_months(name, fault, tmp_path):
    """A data file can start at another month, or end before the training range does. Training
    on whatever is there is how a model ends up trained on other months than its record says."""
    table = TABLES[name]
    with (
        patch("views_hydranet.manager.hydranet_manager.train_model_artifact") as training,
        pytest.raises(ValueError, match="does not hold the training months"),
    ):
        train(table, tmp_path, make_frame(table, faulty_months(table, fault)))
    training.assert_not_called()


def test_a_sweep_stops_too_when_the_data_does_not_hold_the_training_months(tmp_path):
    table = TABLES["test_longer_than_forecast"]
    frame = make_frame(table, faulty_months(table, "ends_one_month_early"))
    with pytest.raises(ValueError, match="does not hold the training months"):
        train(table, tmp_path, frame, config={**make_config(table), "sweep": True})


def test_the_check_compares_every_month_and_not_only_the_first_and_the_last(tmp_path):
    """A volume built from a data file always numbers its months without a gap, so through a
    real run this cannot differ. The check itself must still not rely on that."""
    manager = _Manager(make_config(TABLES["test_longer_than_forecast"]), tmp_path)
    volume = SimpleNamespace(month_ids=lambda: np.array([300, 301, 303, 304]))
    with pytest.raises(ValueError, match="does not hold the training months"):
        manager._require_training_months(volume, 300, 304)


@pytest.mark.parametrize("name", TABLES)
def test_the_trained_model_carries_the_months_it_was_trained_on(name, trained):
    run = trained(name)
    drawn = np.concatenate(run.window_months)
    assert run.model.train_months == (int(drawn.min()), int(drawn.max()))
    assert run.model.train_months == TABLES[name].train


def without_months(frame: pd.DataFrame, months: list) -> pd.DataFrame:
    return frame[~frame.index.get_level_values("month_id").isin(months)]


def test_training_stops_when_a_month_is_missing_inside_the_data(tmp_path):
    """The first and the last month are right, so the months the volume reports look right too:
    a volume numbers its steps from first to last and fills a missing month with zeros."""
    table = TABLES["test_longer_than_forecast"]
    gone = [table.train[0] + 3, table.train[0] + 4]
    with (
        patch("views_hydranet.manager.hydranet_manager.train_model_artifact") as training,
        pytest.raises(ValueError, match="has no rows for 2 month") as stopped,
    ):
        train(table, tmp_path, without_months(make_frame(table), gone))
    assert str(gone) in str(stopped.value)
    training.assert_not_called()


def test_evaluation_stops_when_a_month_is_missing_inside_the_data(tmp_path):
    table = TABLES["test_longer_than_forecast"]
    run = train(table, tmp_path)
    gappy = without_months(make_frame(table), [table.test[0] + 1])
    gappy.to_parquet(tmp_path / f"{table.run_type}_viewser_df.parquet")
    with pytest.raises(ValueError, match="has no rows for 1 month"):
        evaluate(run)


def test_a_run_stops_when_the_data_holds_no_month_it_may_use(tmp_path):
    table = TABLES["test_longer_than_forecast"]
    later = (table.train[1] + 1, table.frame[1])
    with pytest.raises(ValueError, match="holds no month at or before"):
        train(table, tmp_path, make_frame(table, later))


def installed_as(monkeypatch, where, number="9.9.9"):
    """Make the package look installed at `where`, with version `number`."""
    found = SimpleNamespace(version=number, locate_file=lambda name: where)
    monkeypatch.setattr(train_model, "distribution", lambda name: found)


RUNNING_FROM = views_hydranet.__path__[0]


@pytest.mark.parametrize("name", ["test_longer_than_forecast", "forecasting"])
def test_the_saved_model_records_its_training_months_and_the_package_version(
    name, tmp_path, monkeypatch
):
    installed_as(monkeypatch, RUNNING_FROM)
    table = TABLES[name]
    train(table, tmp_path)
    record = saved_record(tmp_path)
    assert record["train_months"] == list(table.train)
    assert record["package_version"] == "9.9.9"


def test_the_record_names_no_version_when_the_code_did_not_run_from_the_installed_package(
    tmp_path, monkeypatch
):
    """Run from a checkout, the installed package can be any older version. Its number in the
    record would name code that did not train the model."""
    installed_as(monkeypatch, tmp_path / "site-packages" / "views_hydranet")
    assert train_model.package_version() == (
        "source tree, not the installed package (installed: 9.9.9)"
    )

    def not_installed(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(train_model, "distribution", not_installed)
    assert train_model.package_version().startswith("source tree, not an installed package")


def test_the_record_is_measured_on_the_data_and_not_copied_from_the_config(tmp_path, caplog):
    """The config says the training range. Here the data handed to training holds other months,
    which the manager would refuse, so the training function is called directly. The record must
    say what the data held."""
    table = TABLES["test_longer_than_forecast"]
    first, last = table.train
    held = (first + 3, last - 2)
    tmp_path.joinpath("data").mkdir()
    make_frame(table, held).to_parquet(tmp_path / "data" / f"{table.run_type}_viewser_df.parquet")
    manager = _Manager(make_config(table), tmp_path / "data")
    manager.configs = ConfigInitializer(manager.configs).get_config()
    handler, _, _ = manager._run_data_pipeline(MagicMock(), partition_bound=held[1])

    with caplog.at_level("INFO", logger="views_hydranet.train.training_engine"):
        model, _ = train_model_artifact(
            manager._model_path, manager.configs, manager.device, handler
        )

    assert model.train_months == held
    assert saved_record(tmp_path / "data")["train_months"] == list(held)
    assert f"months {held[0]} to {held[1]} ({held[1] - held[0] + 1} months)" in caplog.text


def test_a_pass_that_only_recomputes_batch_statistics_leaves_no_record(tmp_path):
    """`bn_recal_from` loads weights that were trained elsewhere and trains nothing. The months
    of the data it runs over are not the months those weights were trained on, and neither is
    the config's training range. A missing record is refused later; a wrong one is believed."""
    table = TABLES["test_longer_than_forecast"]
    run = train(table, tmp_path)
    saved = next((tmp_path / "artifacts").glob("*.pt"))
    handler, _, _ = run.manager._run_data_pipeline(MagicMock(), partition_bound=table.train[1])
    (tmp_path / "second").mkdir()

    model, _ = train_model_artifact(
        _Paths(tmp_path / "second"),
        {**run.manager.configs, "bn_recal_from": str(saved)},
        run.manager.device,
        handler,
    )

    assert not hasattr(model, "train_months")
    assert saved_record(tmp_path / "second")["train_months"] is None


def test_a_model_trained_in_a_sweep_carries_its_training_months_without_being_saved(tmp_path):
    table = TABLES["test_longer_than_forecast"]
    run = train(table, tmp_path, config={**make_config(table), "sweep": True})
    assert run.model.train_months == table.train
    assert not list((tmp_path / "artifacts").glob("*.pt"))


def test_a_saved_model_with_the_new_record_loads_with_the_same_weights(tmp_path):
    table = TABLES["test_longer_than_forecast"]
    run = train(table, tmp_path)
    saved = next((tmp_path / "artifacts").glob("*.pt"))
    fetcher = ModelArtifactFetcher(
        tmp_path / "artifacts", saved, run.manager.configs, lambda _: None, torch.device("cpu")
    )
    loaded, _ = fetcher.fetch_model_artifact()
    assert same_weights(run.weights, dict(loaded.state_dict()))
    assert loaded.train_months == table.train


def test_training_says_which_months_it_trains_on(tmp_path, caplog):
    """Anything that builds its own data and calls the training loop sees what it trained on."""
    table = TABLES["test_longer_than_forecast"]
    first, last = table.train
    with caplog.at_level("INFO", logger="views_hydranet.train.training_engine"):
        train(table, tmp_path)
    assert f"months {first} to {last} ({last - first + 1} months)" in caplog.text


# ── The months that are scored ──────────────────────────────────────────────────────────────────


def months_of(frames_by_target: dict) -> list:
    """The months one forecast covers, read from the forecast itself. Every target must agree."""
    per_target = [np.unique(np.asarray(f.identifiers["time"])) for f in frames_by_target.values()]
    assert per_target, "the forecast holds no target"
    for months in per_target[1:]:
        np.testing.assert_array_equal(months, per_target[0])
    return per_target[0].astype(int).tolist()


def evaluate(run: Run) -> list:
    """Evaluate the trained model the way a real run does. One list of months per origin.

    A real run takes the streaming path: the saved model is read from disk, and each origin's
    forecast is handed over as soon as it is made. Only the writing of the run record is replaced.
    """
    handed_over = []

    def take(index: int, frames_by_target: dict) -> None:
        handed_over.append((index, months_of(frames_by_target)))

    with patch.object(run.manager, "_write_emission_manifest"):
        run.manager._evaluate_model_artifact_streaming("standard", None, take)
    assert [index for index, _ in handed_over] == list(range(len(handed_over)))
    return [months for _, months in handed_over]


def evaluate_in_memory(run: Run) -> list:
    """The path a sweep takes: the model is passed in, all forecasts come back together."""
    by_target = run.manager._evaluate_sweep("standard", run.model)
    n_origins = {len(frames) for frames in by_target.values()}
    assert len(n_origins) == 1, f"the targets disagree on the number of origins: {n_origins}"
    return [
        months_of({target: frames[i] for target, frames in by_target.items()})
        for i in range(n_origins.pop())
    ]


def forecast(run: Run) -> list:
    """Forecast through the real manager, with the saved model read from disk. The months the
    forecast covers."""
    return months_of(run.manager._forecast_model_artifact())


def every_forecast_that_fits_in_the_test_set(table: Table) -> list:
    """Rolling-origin evaluation: one forecast for every run of `n_steps` months inside the test
    set. The first starts at the first test month, the last ends at the last test month."""
    first, last = table.test
    starts = range(first, last - table.n_steps + 2)
    return [list(range(start, start + table.n_steps)) for start in starts]


@pytest.mark.parametrize("name", EVALUATED)
def test_evaluation_scores_exactly_the_test_months(name, trained):
    table = TABLES[name]
    scored = evaluate(trained(name))
    assert scored == every_forecast_that_fits_in_the_test_set(table)
    assert scored[0][0] == table.test[0] and scored[-1][-1] == table.test[1]
    assert all(month > table.train[1] for months in scored for month in months)


@pytest.mark.parametrize("name", ["test_longer_than_forecast", "validation_beside_calibration"])
def test_a_sweep_scores_the_same_months_as_a_normal_run(name, trained):
    scored = evaluate_in_memory(trained(name))
    assert scored == every_forecast_that_fits_in_the_test_set(TABLES[name])


@pytest.mark.parametrize("name", FORECAST)
def test_the_forecast_covers_the_months_right_after_the_training_range(name, trained):
    table = TABLES[name]
    last_trained = table.train[1]
    expected = list(range(last_trained + 1, last_trained + table.n_steps + 1))
    assert forecast(trained(name)) == expected


@pytest.mark.parametrize(
    "name", ["test_longer_than_forecast", "validation_beside_calibration", "forecasting"]
)
def test_scoring_stops_when_the_config_has_no_partition_for_the_run_type(name, tmp_path):
    """Evaluation and forecasting used to run on without it: one origin, no month cut."""
    table = TABLES[name]
    run = train(table, tmp_path)
    del run.manager._config[table.run_type]
    assert any(other in run.manager._config for other in ("calibration", "validation"))
    with pytest.raises(ValueError, match="partition table"):
        forecast(run) if table.run_type == "forecasting" else evaluate(run)


def test_evaluation_stops_when_the_entry_has_no_test_range(tmp_path):
    table = TABLES["test_longer_than_forecast"]
    run = train(table, tmp_path)
    run.manager._config[table.run_type] = {"train": table.train}
    with pytest.raises(ValueError, match="partition table"):
        evaluate(run)


def test_a_forecast_stops_when_the_entry_has_no_training_range(tmp_path):
    table = TABLES["forecasting_file_with_later_months"]
    run = train(table, tmp_path)
    run.manager._config[table.run_type] = {"test": table.test}
    with pytest.raises(ValueError, match="partition table"):
        forecast(run)


def test_the_data_cannot_be_loaded_without_saying_where_it_ends(tmp_path):
    """Loading "everything in the file" was the default, and the forecast path relied on it."""
    table = TABLES["test_longer_than_forecast"]
    make_frame(table).to_parquet(tmp_path / f"{table.run_type}_viewser_df.parquet")
    manager = _Manager(make_config(table), tmp_path)
    with pytest.raises(TypeError, match="partition_bound"):
        manager._run_data_pipeline(MagicMock())


def test_a_forecast_is_refused_on_a_run_that_is_not_a_forecasting_run(trained):
    """It would start after the calibration training range, over months that are test data."""
    with pytest.raises(ValueError, match="run type must be 'forecasting'"):
        forecast(trained("test_longer_than_forecast"))


@pytest.mark.parametrize("name", ["test_longer_than_forecast", "forecasting"])
def test_the_partition_table_survives_the_config_check(name):
    """The package's config schema must name the three entries, not merely let them through."""
    table = TABLES[name]
    checked = ConfigInitializer(make_config(table)).get_config()
    for run_type, entry in table.partitions.items():
        assert checked[run_type] == entry
    assert {"calibration", "validation", "forecasting"} <= set(HydraNetConfig.model_fields)


# ── A model is scored only on months it was not trained on ──────────────────────────────────────

DROPPED = object()
_CAL, _FC = TABLES["test_longer_than_forecast"], TABLES["forecasting"]
# A record that reaches one month into the months an evaluation scores, and one that stops one
# month before the newest month a forecast starts from.
INTO_THE_TEST_RANGE = [_CAL.train[0], _CAL.test[0]]
ONE_MONTH_OLD = [_FC.train[0], _FC.train[1] - 1]


def rewrite_record(root, train_months) -> None:
    """Change what the saved model's record says about its training months."""
    (path,) = (root / "artifacts").glob("*.pt.config.json")
    record = json.loads(path.read_text())
    if train_months is DROPPED:
        del record["train_months"]
    else:
        record["train_months"] = train_months
    path.write_text(json.dumps(record))


def score(run: Run) -> list:
    """Forecast on a forecasting run, evaluate on the others."""
    return forecast(run) if run.manager.configs["run_type"] == "forecasting" else evaluate(run)


@pytest.mark.parametrize("name", ["test_longer_than_forecast", "forecasting"])
@pytest.mark.parametrize("record", [DROPPED, None], ids=["no_key", "null"])
def test_a_saved_model_without_a_record_of_its_training_months_is_refused(name, record, tmp_path):
    """Every model saved before #695 was fixed is in this group. Nothing says which months it
    was trained on, and the months it was trained on were the wrong ones."""
    run = train(TABLES[name], tmp_path)
    rewrite_record(tmp_path, record)
    with pytest.raises(ValueError, match="no usable record of the months it was trained on"):
        score(run)


@pytest.mark.parametrize(
    "record",
    ["300-313", [300], [300, 313, 321], [300.5, 313.0], [313, 300], ["300", "313"], [True, True]],
    ids=[
        "text",
        "one_month",
        "three_months",
        "decimals",
        "last_before_first",
        "words",
        "true_and_true",
    ],
)
def test_a_record_that_is_not_a_first_and_a_last_month_is_refused(record, tmp_path):
    run = train(TABLES["test_longer_than_forecast"], tmp_path)
    rewrite_record(tmp_path, record)
    with pytest.raises(ValueError, match="no usable record of the months it was trained on"):
        evaluate(run)


def test_a_model_handed_over_in_memory_without_a_record_is_refused(tmp_path):
    """The path a sweep takes has no file to read the record from; the model carries it."""
    run = train(TABLES["test_longer_than_forecast"], tmp_path)
    del run.model.train_months
    with pytest.raises(ValueError, match="no usable record of the months it was trained on"):
        evaluate_in_memory(run)


def test_a_model_trained_on_months_that_would_be_scored_is_refused(tmp_path):
    """A validation model's training range covers the calibration test months. Scored on them,
    it is scored on data it has seen, which is what #695 was."""
    table = TABLES["validation_beside_calibration"]
    run = train(table, tmp_path)
    calibration = Table("calibration", table.partitions, table.n_steps)
    make_frame(calibration).to_parquet(tmp_path / "calibration_viewser_df.parquet")
    run.manager._config["run_type"] = "calibration"
    assert table.train[1] >= calibration.test[0]
    with pytest.raises(ValueError, match="was trained on months this run would score"):
        evaluate_in_memory(run)


@pytest.mark.parametrize(
    "name",
    ["test_longer_than_forecast", "gap_before_the_test_set", "validation_beside_calibration"],
)
def test_the_last_training_month_must_be_before_the_first_scored_month(name, tmp_path):
    table = TABLES[name]
    run = train(table, tmp_path)
    first_trained, first_scored, last_scored = table.train[0], table.test[0], table.test[1]

    rewrite_record(tmp_path, [first_trained, first_scored - 1])
    assert evaluate(run) == every_forecast_that_fits_in_the_test_set(table)

    refused = [
        [first_trained, first_scored],
        [first_trained, first_scored + 1],
        [first_trained, last_scored],
        # Trained only on months AFTER the test range: it has seen what came after every month
        # it would be scored on.
        [last_scored + 1, last_scored + 6],
    ]
    for record in refused:
        rewrite_record(tmp_path, record)
        with pytest.raises(ValueError, match="was trained on months this run would score"):
            evaluate(run)


@pytest.mark.parametrize(
    "name, record, message",
    [
        ("test_longer_than_forecast", DROPPED, "no usable record"),
        (
            "test_longer_than_forecast",
            INTO_THE_TEST_RANGE,
            "was trained on months this run would score",
        ),
        ("forecasting", DROPPED, "no usable record"),
        ("forecasting", ONE_MONTH_OLD, "was not trained up to the last month of the data"),
    ],
    ids=["evaluation_no_record", "evaluation_overlap", "forecast_no_record", "forecast_stale"],
)
def test_a_refused_model_makes_no_forecast_first(name, record, message, tmp_path):
    """A real run writes each origin's forecast to disk as soon as it is made. A refusal that
    came afterwards would leave the forecasts of a refused model behind."""
    run = train(TABLES[name], tmp_path)
    rewrite_record(tmp_path, record)
    with (
        patch.object(InferenceOrchestrator, "generate_prediction_frames") as together,
        patch.object(InferenceOrchestrator, "generate_prediction_frames_streaming") as one_by_one,
        pytest.raises(ValueError, match=message),
    ):
        score(run)
    assert not together.called and not one_by_one.called, "a forecast was made before the refusal"


def test_a_sweep_refuses_a_model_trained_on_months_it_would_score(tmp_path):
    table = TABLES["test_longer_than_forecast"]
    run = train(table, tmp_path, config={**make_config(table), "sweep": True})
    run.model.train_months = (table.train[0], table.test[0])
    with pytest.raises(ValueError, match="was trained on months this run would score"):
        evaluate_in_memory(run)


def test_a_model_saved_whole_without_any_record_file_is_refused(tmp_path):
    """The oldest way a model was saved: the whole object in one file, nothing beside it."""
    run = train(TABLES["test_longer_than_forecast"], tmp_path)
    (saved,) = (tmp_path / "artifacts").glob("*.pt")
    for beside in (tmp_path / "artifacts").glob("*.pt.*"):
        beside.unlink()
    del run.model.train_months
    torch.save(run.model, saved)
    with pytest.raises(ValueError, match="no usable record of the months it was trained on"):
        evaluate(run)


def test_a_model_asked_for_by_name_is_checked_like_the_newest_one(tmp_path):
    run = train(TABLES["test_longer_than_forecast"], tmp_path)
    (saved,) = (tmp_path / "artifacts").glob("*.pt")
    rewrite_record(tmp_path, DROPPED)
    with (
        patch.object(run.manager, "_write_emission_manifest"),
        pytest.raises(ValueError, match="no usable record of the months it was trained on"),
    ):
        run.manager._evaluate_model_artifact_streaming("standard", saved.name, lambda i, f: None)


@pytest.mark.parametrize(
    "record, message",
    [
        (DROPPED, "no usable record"),
        (INTO_THE_TEST_RANGE, "was trained on months this run would score"),
    ],
    ids=["no_record", "overlap"],
)
def test_the_path_that_returns_all_forecasts_together_refuses_too(record, message, tmp_path):
    """No real run takes this path today. It goes through the same check, and must keep to."""
    run = train(TABLES["test_longer_than_forecast"], tmp_path)
    rewrite_record(tmp_path, record)
    with pytest.raises(ValueError, match=message):
        run.manager._evaluate_model_artifact("standard")


def test_a_forecast_needs_a_model_trained_up_to_the_last_month_of_the_data(tmp_path):
    table = TABLES["forecasting"]
    run = train(table, tmp_path)
    first, last = table.train
    assert forecast(run) == list(range(last + 1, last + table.n_steps + 1))

    for last_trained in (last - 1, last + 1):
        rewrite_record(tmp_path, [first, last_trained])
        with pytest.raises(ValueError, match="was not trained up to the last month of the data"):
            forecast(run)


def test_last_months_forecasting_model_is_refused_once_a_new_month_is_in_the_data(tmp_path):
    """Every monthly forecast needs a model trained that month (decided 2026-12-12)."""
    table = TABLES["forecasting"]
    run = train(table, tmp_path)
    first, last = table.train
    make_frame(table, (first, last + 1)).to_parquet(tmp_path / "forecasting_viewser_df.parquet")
    run.manager._config["forecasting"] = {
        "train": (first, last + 1),
        "test": (last + 2, last + 1 + table.n_steps),
    }
    with pytest.raises(ValueError, match="was not trained up to the last month of the data"):
        forecast(run)


# ── The data must reach the month the partition names ──────────────────────────────────────────


@pytest.mark.parametrize("short_by", [1, 2])
def test_evaluation_stops_when_the_data_ends_before_the_last_test_month(short_by, tmp_path):
    """Origins are counted back from the end of the data. With a file that ends early they all
    move earlier, and the first forecasts would cover training months."""
    table = TABLES["test_longer_than_forecast"]
    run = train(table, tmp_path)
    short = make_frame(table, (table.train[0], table.test[1] - short_by))
    short.to_parquet(tmp_path / f"{table.run_type}_viewser_df.parquet")
    with pytest.raises(ValueError, match="does not reach the last test month"):
        evaluate(run)


def test_a_forecast_stops_when_the_data_ends_before_the_last_training_month(tmp_path):
    table = TABLES["forecasting"]
    run = train(table, tmp_path)
    short = make_frame(table, (table.train[0], table.train[1] - 1))
    short.to_parquet(tmp_path / f"{table.run_type}_viewser_df.parquet")
    with pytest.raises(ValueError, match="does not reach the last training month"):
        forecast(run)


def test_a_forecast_stops_when_data_and_model_both_end_before_the_last_training_month(tmp_path):
    """The model and the data agree with each other, so the model is not stale. Only the
    partition table says the run should reach one month further."""
    table = TABLES["forecasting"]
    run = train(table, tmp_path)
    first, last = table.train
    make_frame(table, (first, last - 1)).to_parquet(tmp_path / "forecasting_viewser_df.parquet")
    rewrite_record(tmp_path, [first, last - 1])
    with pytest.raises(ValueError, match="does not reach the last training month"):
        forecast(run)


def test_evaluation_stops_on_short_data_even_when_no_training_month_would_be_scored(tmp_path):
    """With a gap between training and test, origins that move one month earlier still score
    only unseen months. The months scored are still not the test range."""
    table = TABLES["gap_before_the_test_set"]
    run = train(table, tmp_path)
    short = make_frame(table, (table.train[0], table.test[1] - 1))
    short.to_parquet(tmp_path / f"{table.run_type}_viewser_df.parquet")
    with pytest.raises(ValueError, match="does not reach the last test month"):
        evaluate(run)


def test_evaluation_stops_when_the_test_range_is_shorter_than_the_forecast(tmp_path):
    """No forecast fits in the test range. The run used to finish with nothing scored. The
    table alone shows it, so the run stops before it loads the data."""
    table = Table("calibration", {"calibration": {"train": (40, 52), "test": (53, 55)}}, n_steps=4)
    run = train(table, tmp_path)
    with (
        patch.object(run.manager, "_run_data_pipeline") as loading,
        pytest.raises(ValueError, match="shorter than the forecast"),
    ):
        evaluate(run)
    loading.assert_not_called()


def test_the_refusal_of_a_model_without_a_record_names_both_ways_to_get_one(tmp_path):
    """A model from a `bn_recal_from` pass has no record either, and "train it again" with the
    same config would give the same refusal."""
    run = train(TABLES["test_longer_than_forecast"], tmp_path)
    rewrite_record(tmp_path, None)
    with pytest.raises(ValueError) as refused:
        evaluate(run)
    assert "views-hydranet#695" in str(refused.value)
    assert "bn_recal_from" in str(refused.value)


def test_evaluation_stops_when_the_data_is_too_short_for_every_origin(tmp_path):
    """The first origin is the month before the first test month. A file that starts at the
    first test month cannot give it, and used to give one origin fewer without saying so."""
    table = TABLES["test_longer_than_forecast"]
    run = train(table, tmp_path)
    make_frame(table, table.test).to_parquet(tmp_path / f"{table.run_type}_viewser_df.parquet")
    with pytest.raises(ValueError, match="origins"):
        evaluate(run)
