"""`dump_body_mean`: the setting that writes the exact body mean during evaluation (2026-12-06).

⚠️ EXPERIMENTAL, and it may be removed: added for one experiment (the NB arm of views-models#729).
When it goes, these tests go with it. views-hydranet#690.

Added for the NB arm of views-models#729, which scores the exact NB mean E[Y|body] averaged over
the MC-dropout passes, not a mean of draws. The writer itself (`HydraNetInference._dump_body_mean`)
and the proof that it leaves the forecast byte-identical, feedback included, are in
tests/distributions/test_body_mean_dump.py. These tests pin the setting: its default, the bodies
it is refused for, and that the manager turns it into a folder for each run.
"""

from __future__ import annotations

from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from tests._training_support_for import never_refusing

pytestmark = pytest.mark.usefixtures("no_history_to_read")  # the data is mocked (ADR-082)

torch = pytest.importorskip("torch")

from pydantic import ValidationError  # noqa: E402

from tests.conftest import mock_volume, trained_on  # noqa: E402
from tests.test_manager_memory_hygiene import _CFG, _mock_manager  # noqa: E402
from views_hydranet.manager.hydranet_manager import HydranetManager  # noqa: E402
from views_hydranet.utils.config_initializer import HydraNetConfig  # noqa: E402

NB = "nll_softplus_nb"


def _cfg(valid_config_dict, **overrides):
    cfg = {**valid_config_dict, "body": NB, "forecast_composition": "soft_gate"}
    cfg.pop("loss_reg_y_max", None)
    cfg.update(overrides)
    return cfg


def test_off_by_default(valid_config_dict):
    assert HydraNetConfig(**_cfg(valid_config_dict)).dump_body_mean is False


def test_accepted_for_a_distribution_body(valid_config_dict):
    assert HydraNetConfig(**_cfg(valid_config_dict, dump_body_mean=True)).dump_body_mean is True


@pytest.mark.parametrize("body", ["mse_softplus_point", "listwise_softplus_point"])
def test_refused_for_a_point_body(valid_config_dict, body):
    """A point body has no distribution mean to write. The forecast would refuse it after
    training; the config refuses it before."""
    cfg = _cfg(valid_config_dict, body=body, dump_body_mean=True, loss_reg_y_max=10000.0)
    with pytest.raises(ValidationError, match="dump_body_mean"):
        HydraNetConfig(**cfg)


def _orchestrator_dump_dir(tmp_path, cfg, forecast=False):
    mgr = _mock_manager(tmp_path)
    mgr._model_path.data_generated = tmp_path / "generated"
    with (
        patch.object(HydranetManager, "configs", new_callable=PropertyMock) as mock_cfg,
        patch.object(mgr, "_run_data_pipeline") as mock_pipeline,
        patch.object(mgr, "_run_preflight_check"),
        patch("views_hydranet.manager.hydranet_manager.ConfigInitializer") as mock_ci,
        patch("views_hydranet.manager.hydranet_manager.VisualDiagnostics"),
        patch("views_hydranet.manager.hydranet_manager.log_device_report"),
    ):
        mock_cfg.return_value = cfg
        mock_ci.return_value.get_config.return_value = cfg
        # The data a run of this type gets: up to the last training month for a forecast, up to
        # the last test month for an evaluation. The model was trained for the same run type.
        entry = cfg[cfg["run_type"]]
        handler = mock_volume(entry["train"][0], entry["train" if forecast else "test"][1])
        mock_pipeline.return_value = (handler, MagicMock(), MagicMock())
        model = trained_on(MagicMock(), cfg)
        ctx = mgr._setup_evaluation("calibration", model, forecast=forecast)
    return ctx.orchestrator.body_mean_dump_dir


def test_the_manager_writes_nothing_when_off(tmp_path):
    assert _orchestrator_dump_dir(tmp_path, {**_CFG, "dump_body_mean": False}) is None
    assert _orchestrator_dump_dir(tmp_path, {k: v for k, v in _CFG.items()}) is None


def test_the_manager_names_a_folder_for_this_run(tmp_path):
    cfg = {**_CFG, "dump_body_mean": True}
    got = _orchestrator_dump_dir(tmp_path, cfg)
    assert got == str(tmp_path / "generated" / f"body_mean_{cfg['run_type']}_test_ts")


def test_a_forecast_gets_its_own_folder(tmp_path):
    cfg = {**_CFG, "run_type": "forecasting", "dump_body_mean": True}
    got = _orchestrator_dump_dir(tmp_path, cfg, forecast=True)
    assert got == str(tmp_path / "generated" / "body_mean_forecasting_test_ts")


class _Built(Exception):
    """Raised by the stand-in engine, so the test stops as soon as the engine is built."""


@pytest.mark.parametrize(
    "method", ["generate_prediction_frames", "generate_prediction_frames_streaming"]
)
def test_the_orchestrator_hands_the_folder_to_the_engine_that_writes(tmp_path, method):
    """The manager sets the folder on the orchestrator; the engine built from it does the writing.
    A guard audit (2026-12-06) found that passing None at this hand-over wrote nothing while every
    other test stayed green. Both evaluation paths are pinned."""
    from views_hydranet.utils import inference_orchestrator as mod

    seen = {}

    def _engine(*args, **kwargs):
        seen.update(kwargs)
        raise _Built

    orchestrator = mod.InferenceOrchestrator(
        _CFG,
        MagicMock(),
        torch.device("cpu"),
        MagicMock(),
        largest_training_values=never_refusing(_CFG),
    )
    orchestrator.body_mean_dump_dir = str(tmp_path / "dump")
    args = [MagicMock(), MagicMock(), [0], ["lr_sb"]]
    if method.endswith("streaming"):
        args.append(MagicMock())
    with patch.object(mod, "HydraNetInference", side_effect=_engine), pytest.raises(_Built):
        getattr(orchestrator, method)(*args)
    assert seen["body_mean_dump_dir"] == str(tmp_path / "dump")
