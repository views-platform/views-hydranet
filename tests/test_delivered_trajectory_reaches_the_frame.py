"""From the forecast loop to the delivered frame (story #787; issues #723, #730).

A distribution body hands over deaths: the values it drew and fed back. The orchestrator must
deliver them as they are. Until 2026-12-19 every body's values were in the model's space and were
inverted (``expm1``) on the way out, which delivered a drawn 25 as 24.999998.

The config's ``body`` says whether a forecast is inverted; the model decides what the forecast
loop returns. If they name different bodies, nothing is forecast.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_forecast_refuses_beyond_training_support import (  # noqa: E402
    ALL_TARGETS,
    BOTH_PATHS,
    LARGEST,
    REG,
    _config,
    _history_and_scaler,
    _orchestrator,
)
from views_hydranet.architectures.HydraBNrecurrentUnet_06_LSTM4 import ModelOutput  # noqa: E402
from views_hydranet.body.vocabulary import BODY_NAMES  # noqa: E402
from views_hydranet.utils.hydranet_inference import HydraNetInference  # noqa: E402

LOG1P = {"transformations": {"log1p": list(REG)}}
COUNT_BODY = {
    "body": "nll_softplus_nb",
    "n_head_samples": 2,
    "forecast_composition": "soft_gate",
    **LOG1P,
}


class _StandIn(torch.nn.Module):
    """Hand-set outputs: the two numbers of a negative binomial per target (mean, shape) for
    "nb", one number per target for "standard"."""

    def __init__(self, family):
        super().__init__()
        self.output_distribution = family
        self.base = 1

    def init_hTtime(self, hidden_channels, H, W):
        return torch.zeros(1, 1, H, W)

    def forward(self, x, h):
        dyn = x[:, : len(REG)]
        if self.output_distribution == "standard":
            reg = torch.full_like(dyn, 3.0)
        else:
            mean = 4.0 + dyn
            reg = torch.stack([mean, torch.full_like(mean, 3.0)], dim=2).reshape(
                x.shape[0], -1, *x.shape[2:]
            )
        return ModelOutput(reg=reg, cls=1.5 - dyn, h_next=h + 1.0, reg_latent=None)


def _deliver(config, model, *, streaming, largest=LARGEST):
    """Forecast one origin through the orchestrator. Returns the frames and the cube the
    forecast loop handed over."""
    handler, scaler = _history_and_scaler(config)
    orchestrator = _orchestrator(config, model, largest)
    cubes = []
    real = HydraNetInference.generate_posterior_samples

    def spy(self, *args, **kwargs):
        cubes.append(real(self, *args, **kwargs))
        return cubes[-1]

    sunk = []
    with patch.object(HydraNetInference, "generate_posterior_samples", spy):
        if streaming:
            orchestrator.generate_prediction_frames_streaming(
                handler,
                scaler,
                origins=[0],
                all_targets=ALL_TARGETS,
                origin_sink=lambda i, d: sunk.append(d),
            )
            frames = sunk
        else:
            frames = orchestrator.generate_prediction_frames(handler, scaler, [0], ALL_TARGETS)
    assert len(frames) == 1 and len(cubes) == 1
    return frames[0], cubes[0][0]


@BOTH_PATHS
def test_a_distribution_bodys_values_reach_the_frame_as_they_were_drawn(streaming):
    frame, cube = _deliver(_config(**COUNT_BODY), _StandIn("nb"), streaming=streaming)
    assert cube.shape[-1] == 3 * 2  # passes x trajectories per pass
    for j, target in enumerate(REG):
        delivered = np.asarray(frame[target].values, dtype=np.float32)
        drawn = cube[..., j, :]
        assert delivered.size == drawn.size
        # the same numbers, whatever the frame's layout
        assert np.array_equal(np.sort(delivered.ravel()), np.sort(drawn.ravel()))
        assert np.array_equal(delivered, np.round(delivered)), "a count is not a whole number"
    assert cube.max() >= 5, "the stand-in drew almost nothing, so this shows nothing"
    assert cube.max() < 400, "expm1 of a count this size would be far larger"


@BOTH_PATHS
def test_a_point_bodys_values_are_still_inverted(streaming):
    frame, cube = _deliver(_config(**LOG1P), _StandIn("standard"), streaming=streaming)
    assert np.all(cube == np.float32(3.0))  # the model's space
    for target in REG:
        delivered = np.asarray(frame[target].values, dtype=np.float32)
        assert np.all(delivered == np.expm1(np.float32(3.0)))


def test_every_body_declares_its_forecast_units():
    for name, row in BODY_NAMES.items():
        assert isinstance(row.forecast_in_target_units, bool), name
        # a distribution body draws deaths; a point body's output is in the model's space
        assert row.forecast_in_target_units is row.has_distribution, name


def test_a_count_body_in_the_config_with_a_point_model_is_refused(caplog):
    config = _config(**{**COUNT_BODY, "n_head_samples": 1})
    with pytest.raises(ValueError, match="name different bodies"):
        _deliver(config, _StandIn("standard"), streaming=False)
    assert "name different bodies" in caplog.text


def test_a_point_body_in_the_config_with_a_count_model_is_refused():
    config = _config(**LOG1P, n_head_samples=1, forecast_composition="soft_gate")
    with pytest.raises(ValueError, match="name different bodies"):
        _deliver(config, _StandIn("nb"), streaming=False)


# --- through the real manager: train a count model, then evaluate and forecast with it ----------


@pytest.mark.parametrize("path", ["evaluation", "forecast"])
def test_a_trained_count_model_delivers_whole_numbers_of_deaths(path, tmp_path):
    """The whole route once, with nothing replaced: the manager trains a negative binomial body
    on a small table, and the evaluation (or the forecast run) delivers what the forecast loop
    drew. Every delivered value of a regression target is a whole number, and there are
    n_posterior_samples x n_head_samples values per cell and month."""
    from tests.test_training_months_match_partition import (
        FEATURES,
        TABLES,
        make_config,
        train,
    )

    name = next(
        n for n, t in TABLES.items() if (t.run_type == "forecasting") == (path == "forecast")
    )
    table = TABLES[name]
    config = dict(
        make_config(table),
        body="nll_softplus_nb",
        forecast_composition="soft_gate",
        n_head_samples=2,
        evaluation_mode="stochastic",
        transformations={"log1p": FEATURES},
    )
    run = train(table, tmp_path, config=config)
    cubes = []
    real = HydraNetInference.generate_posterior_samples

    def spy(self, *args, **kwargs):
        cubes.append(real(self, *args, **kwargs))
        return cubes[-1]

    with patch.object(HydraNetInference, "generate_posterior_samples", spy):
        if path == "forecast":
            by_target = run.manager._forecast_model_artifact()  # the saved model, from disk
        else:
            by_target = run.manager._evaluate_sweep("standard", run.model)

    assert cubes, "nothing was forecast"
    width = config["n_posterior_samples"] * config["n_head_samples"]
    for deaths, _ in cubes:
        assert deaths.shape[-1] == width
        assert np.array_equal(deaths, np.round(deaths)) and deaths.min() >= 0
    assert max(float(deaths.max()) for deaths, _ in cubes) >= 1, "only zeros were drawn"
    assert by_target is not None
