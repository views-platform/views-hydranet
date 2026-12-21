"""A failed BatchNorm recalibration stops the run, and the saved record says what happened
(story #817, #753; risk register C-378).

Until 2026-12-21 a failure of the recalibration after training restored the old statistics,
logged one error and saved the model as if nothing had happened; nothing in the saved record said
whether the step ran. Now the weights are still saved (a finished training run is not lost), the
record next to them states `bn_recalibration`, the run raises, and the loader refuses a model whose
record says the step failed.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

from views_hydranet.infrastructure.reproducibility_gate import ReproducibilityGate  # noqa: E402
from views_hydranet.train import training_engine  # noqa: E402
from views_hydranet.train.train_model import train_model_artifact  # noqa: E402
from views_hydranet.utils.model_artifact_fetcher import ModelArtifactFetcher  # noqa: E402

from .conftest import loop_config, loop_handler  # noqa: E402

CPU = torch.device("cpu")


def _cfg(**kw):
    return loop_config(run_type="calibration", **kw)


def _loop(cfg):
    ReproducibilityGate.lock_entropy(np_seed=42, torch_seed=42)
    model, criterion, optimizer, scheduler = training_engine.make(cfg, CPU)
    return training_engine.training_loop(
        cfg, model, criterion, optimizer, scheduler, loop_handler(cfg), CPU
    )


def _break_recalibration(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("planted failure")

    monkeypatch.setattr(training_engine, "_recalibrate_bn", broken)


def test_a_recalibration_that_ran_is_recorded_with_its_windows():
    record = _loop(_cfg(bn_recal_windows=4))["bn_recalibration"]
    assert record["status"] == "done"
    assert record["windows"] == 4
    lo, hi = record["intensity_ratios"]
    assert 0.0 < lo <= hi <= 1.0


def test_a_recalibration_switched_off_is_recorded_as_off():
    assert _loop(_cfg(bn_recalibrate=False))["bn_recalibration"] == {"status": "off"}


def test_a_failed_recalibration_is_recorded_with_its_error(monkeypatch):
    _break_recalibration(monkeypatch)
    record = _loop(_cfg())["bn_recalibration"]
    assert record["status"] == "failed"
    assert "planted failure" in record["error"]


def _train(tmp_path, cfg):
    return train_model_artifact(SimpleNamespace(artifacts=tmp_path), cfg, CPU, loop_handler(cfg))


def _only_artifact(tmp_path):
    (pt,) = sorted(tmp_path.glob("*.pt"))
    return pt, json.loads(pt.with_suffix(".pt.config.json").read_text())


def _load(tmp_path, cfg, pt):
    return ModelArtifactFetcher(
        path_model_artifacts=tmp_path,
        path_latest_model_artifacts=MagicMock(),
        config=cfg,
        add_config_function=lambda _: None,
        device=CPU,
    ).fetch_model_artifact(model_artifact_name=pt.stem)


def test_a_failed_recalibration_saves_the_weights_records_it_and_stops(tmp_path, monkeypatch):
    _break_recalibration(monkeypatch)
    cfg = _cfg()
    with pytest.raises(RuntimeError, match="recalibration"):
        _train(tmp_path, cfg)
    pt, record = _only_artifact(tmp_path)
    assert pt.with_suffix(".pt.sha256").exists()
    assert record["bn_recalibration"]["status"] == "failed"
    assert "planted failure" in record["bn_recalibration"]["error"]


def test_the_loader_refuses_a_model_whose_recalibration_failed(tmp_path, monkeypatch):
    _break_recalibration(monkeypatch)
    cfg = _cfg()
    with pytest.raises(RuntimeError):
        _train(tmp_path, cfg)
    monkeypatch.undo()
    pt, _ = _only_artifact(tmp_path)
    with pytest.raises(ValueError, match="recalibration"):
        _load(tmp_path, cfg, pt)


def test_the_loader_takes_a_model_recorded_before_the_field_existed(tmp_path):
    cfg = _cfg(bn_recal_windows=2)
    _train(tmp_path, cfg)
    pt, record = _only_artifact(tmp_path)
    assert record["bn_recalibration"]["status"] == "done"
    del record["bn_recalibration"]
    pt.with_suffix(".pt.config.json").write_text(json.dumps(record))
    model, _ = _load(tmp_path, cfg, pt)
    assert model is not None


def test_bn_recal_windows_is_a_declared_setting():
    from views_hydranet.utils.config_initializer import HydraNetConfig

    assert "bn_recal_windows" in HydraNetConfig.model_fields


def test_an_unset_window_count_from_the_config_class_means_ten_per_lesson():
    """A config built through HydraNetConfig carries `bn_recal_windows: None`; that must mean the
    default, not stop every run."""
    cfg = _cfg(bn_recal_windows=None)
    record = _loop(cfg)["bn_recalibration"]
    assert record["status"] == "done"
    assert record["windows"] == 10 * cfg["windows_per_lesson"]


def test_a_failed_recalibration_leaves_the_statistics_from_before_it(monkeypatch):
    """The failure here happens after the statistics were damaged; what is kept must be the
    statistics from before the recalibration started."""
    seen = {}

    def damage_then_fail(ctx, *a, **k):
        state = ctx.model.state_dict()
        seen.update({k: v.clone() for k, v in state.items() if "running_" in k})
        for key in seen:
            state[key].fill_(float("nan"))
        raise RuntimeError("planted failure after damage")

    monkeypatch.setattr(training_engine, "_recalibrate_bn", damage_then_fail)
    cfg = _cfg()
    ReproducibilityGate.lock_entropy(np_seed=42, torch_seed=42)
    model, criterion, optimizer, scheduler = training_engine.make(cfg, CPU)
    record = training_engine.training_loop(
        cfg, model, criterion, optimizer, scheduler, loop_handler(cfg), CPU
    )["bn_recalibration"]
    assert record["status"] == "failed"
    after = model.state_dict()
    assert seen
    for key, value in seen.items():
        assert torch.equal(after[key], value), f"{key} is not the statistics from before"


def test_the_loader_takes_a_model_whose_recalibration_was_switched_off(tmp_path):
    cfg = _cfg(bn_recalibrate=False)
    _train(tmp_path, cfg)
    pt, record = _only_artifact(tmp_path)
    assert record["bn_recalibration"] == {"status": "off"}
    model, _ = _load(tmp_path, cfg, pt)
    assert model is not None
