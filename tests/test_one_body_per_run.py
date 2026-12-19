"""Story #783 (epic #780; issues #724, #732): one body per run, and the feedback mode on record.

Before this story the network was built from the body in the saved model's record, while the
forecast decided "convert back to counts or not" and "apply the size limit of ADR-082 or not"
from the body in the run's config. Nothing compared the two. The mean-squared-error body and the
ranking bodies have the same head shape, so a saved ranking model loaded under a count config
without an error, and its scores were delivered as deaths.

🟥 Red by the ADR-005 taxonomy. The rig is the one of `test_training_months_match_partition.py`:
a small model trained and scored through the real manager.
"""

from __future__ import annotations

import json
import logging

import pytest
import torch

from tests.test_training_months_match_partition import (
    FEATURES,
    FORECAST,
    TABLES,
    _Paths,
    evaluate,
    evaluate_in_memory,
    forecast,
    make_config,
    train,
)
from views_hydranet.utils.config_initializer import HydraNetConfig

EVALUATED = "test_longer_than_forecast"
COUNT_BODY = "mse_softplus_point"
RANKING_BODY = "listwise_softplus_point"  # the same one-channel head as COUNT_BODY
ANOTHER_BODY = "another body than"
NO_RECORD = "does not record the body"


def _rewrite_recorded_body(root, body) -> None:
    """Change what the saved model's record says about its body. `None` removes the entry."""
    (path,) = (root / "artifacts").glob("*.pt.config.json")
    record = json.loads(path.read_text())
    if body is None:
        del record["body"]
    else:
        record["body"] = body
    path.write_text(json.dumps(record))


@pytest.fixture
def run_and_root(tmp_path):
    return train(TABLES[EVALUATED], tmp_path), tmp_path


# --- The record is made and read ---------------------------------------------------------------


def test_training_puts_the_body_on_the_model_and_in_the_record(run_and_root):
    run, root = run_and_root
    assert run.model.body == COUNT_BODY
    (path,) = (root / "artifacts").glob("*.pt.config.json")
    assert json.loads(path.read_text())["body"] == COUNT_BODY


def test_a_model_with_the_body_of_its_config_is_scored(run_and_root):
    run, _ = run_and_root
    assert evaluate(run), "the saved model was not scored under its own config"
    assert evaluate_in_memory(run), "the model in memory was not scored under its own config"


# --- A model with another body is refused, on every path ----------------------------------------


def test_a_saved_model_with_another_body_is_refused(run_and_root, caplog):
    """The record says a ranking body, the config says a count body. Same head shape, so the
    weights load. Before this story the scores were converted to counts and delivered."""
    run, root = run_and_root
    _rewrite_recorded_body(root, RANKING_BODY)
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError, match=ANOTHER_BODY) as err:
        evaluate(run)
    assert RANKING_BODY in str(err.value) and COUNT_BODY in str(err.value)
    assert any(ANOTHER_BODY in r.message for r in caplog.records if r.levelname == "ERROR")


def test_a_model_in_memory_with_another_body_is_refused(run_and_root):
    run, _ = run_and_root
    run.model.body = RANKING_BODY
    with pytest.raises(ValueError, match=ANOTHER_BODY):
        evaluate_in_memory(run)


def test_a_forecast_with_a_model_of_another_body_is_refused(tmp_path):
    run = train(TABLES[FORECAST[0]], tmp_path)
    assert forecast(run), "the forecast of the rig does not run at all"
    _rewrite_recorded_body(tmp_path, RANKING_BODY)
    with pytest.raises(ValueError, match=ANOTHER_BODY):
        forecast(run)


def test_two_distribution_bodies_of_the_same_width_are_told_apart(tmp_path):
    """NB and zero-truncated NB both have two outputs per target."""
    table = TABLES[EVALUATED]
    config = dict(
        make_config(table),
        body="nll_softplus_nb",
        forecast_composition="soft_gate",
        n_head_samples=1,
        transformations={"log1p": FEATURES},
    )
    run = train(table, tmp_path, config=config)
    _rewrite_recorded_body(tmp_path, "nll_softplus_truncated_nb")
    with pytest.raises(ValueError, match=ANOTHER_BODY):
        evaluate(run)


# --- A model whose record states no body is refused, never guessed ------------------------------


def test_a_saved_model_whose_record_states_no_body_is_refused(run_and_root):
    """Such a record is from before 2026-11-20. Its head is rebuilt from a guess (both point
    bodies build the same head), and a guess is not compared with the config."""
    run, root = run_and_root
    (path,) = (root / "artifacts").glob("*.pt.config.json")
    record = json.loads(path.read_text())
    del record["body"]
    record.update(output_distribution="standard", reg_activation="softplus")  # the old spelling
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=NO_RECORD):
        evaluate(run)


@pytest.mark.parametrize("value", [None, 7, "", object()])
def test_a_model_in_memory_without_a_usable_record_is_refused(run_and_root, value):
    run, _ = run_and_root
    run.model.body = value
    with pytest.raises(ValueError, match=NO_RECORD):
        evaluate_in_memory(run)


# --- The feedback mode -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body", ["nll_softplus_nb", "nll_softplus_truncated_nb", "nll_softplus_mixture_nb"]
)
def test_the_config_refuses_mean_feedback_for_a_distribution_body(valid_config_dict, body):
    cfg = dict(
        valid_config_dict, body=body, forecast_composition="soft_gate", rollout_feedback="mean"
    )
    with pytest.raises(ValueError, match="rollout_feedback") as err:
        HydraNetConfig(**cfg)
    assert "sample" in str(err.value)


@pytest.mark.parametrize("feedback", [None, "sample"])
def test_the_config_accepts_a_draw_as_feedback_for_a_distribution_body(
    valid_config_dict, feedback
):
    cfg = dict(
        valid_config_dict,
        body="nll_softplus_nb",
        forecast_composition="soft_gate",
        rollout_feedback=feedback,
    )
    assert HydraNetConfig(**cfg).rollout_feedback == feedback


@pytest.mark.parametrize("feedback", [None, "mean"])
def test_the_config_accepts_mean_feedback_for_a_point_body(valid_config_dict, feedback):
    cfg = dict(valid_config_dict, body=COUNT_BODY, rollout_feedback=feedback)
    assert HydraNetConfig(**cfg).rollout_feedback == feedback


def _inference(distribution: str, feedback):
    from views_hydranet.architectures.HydraBNrecurrentUnet_06_LSTM4 import HydraBNUNet06_LSTM4
    from views_hydranet.utils.hydranet_inference import HydraNetInference

    torch.manual_seed(0)
    model = HydraBNUNet06_LSTM4(3, 16, 1, 0.0, output_distribution=distribution).float()
    config = {
        "steps": [1],
        "time_steps": 1,
        "regression_targets": ["lr_sb", "lr_ns", "lr_os"],
        "classification_targets": ["by_sb", "by_ns", "by_os"],
        "features": ["lr_sb", "lr_ns", "lr_os"],
        "static_channels": [],
        "n_posterior_samples": 1,
        "n_head_samples": 1,
        "np_seed": 42,
        "torch_seed": 1234,
        "forecast_composition": "soft_gate" if distribution != "standard" else "self_zeroed",
        "gate_threshold": None,
        "rollout_feedback": feedback,
        "max_forecast_to_training_ratio": 1000.0,
    }
    return HydraNetInference(
        model,
        config,
        device="cpu",
        largest_training_values={"lr_sb": 1e9, "lr_ns": 1e9, "lr_os": 1e9},
    )


@pytest.mark.parametrize(
    "distribution, feedback, says",
    [
        ("nb", None, ("a draw", "nb")),
        ("nb", "sample", ("a draw", "nb")),
        ("standard", None, ("the mean", "no distribution")),
    ],
)
def test_every_forecast_logs_what_it_feeds_back(caplog, distribution, feedback, says):
    """`rollout_feedback: None` is resolved from the model. The log states the result, so a
    forecast can be told apart from one made with the other mode."""
    with caplog.at_level(logging.INFO):
        _inference(distribution, feedback)
    lines = [r.message for r in caplog.records if "fed back" in r.message]
    assert len(lines) == 1, f"expected one line on the feedback, found {len(lines)}"
    assert all(word in lines[0] for word in says), lines[0]


# --- Added after the independent audit (14 planted bugs, 1 survived; 1 finding by reading) ------


def test_a_pass_that_only_recomputes_batch_statistics_puts_no_body_on_the_model(tmp_path):
    """A `bn_recal_from` pass trains nothing: it loads weights trained elsewhere. It does not know
    which body they were trained with, so it leaves the model without one, exactly as it leaves
    it without trained months. Such a model is refused at evaluation."""
    from unittest.mock import MagicMock

    from views_hydranet.train.train_model import train_model_artifact

    table = TABLES[EVALUATED]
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
    assert getattr(model, "body", None) is None
    assert getattr(model, "train_months", None) is None


def test_the_two_ranking_bodies_are_told_apart(tmp_path):
    """Same head, same kind of output; only the name of the body differs."""
    table = TABLES[EVALUATED]
    config = {k: v for k, v in make_config(table).items() if k != "max_forecast_to_training_ratio"}
    config.update(body=RANKING_BODY, loss_reg_y_max=262143.0, transformations={"log1p": FEATURES})
    run = train(table, tmp_path, config=config)
    assert evaluate(run)
    _rewrite_recorded_body(tmp_path, "listwise_loggain_softplus_point")
    with pytest.raises(ValueError, match=ANOTHER_BODY):
        evaluate(run)
