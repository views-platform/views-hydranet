"""The lognormal body in the package: config, body, training, forecast, size limit, reload (#802).

The family itself is tested in `tests/distributions/test_lognormal.py`. Here: that
`body: 'nll_softplus_lognormal'` is a body a config can name, that it needs a gate, that it trains,
that a forecast delivers the draws it fed back, that the size limit of ADR-082 stops it, and that
a saved model comes back as itself.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_delivered_trajectory import (  # noqa: E402
    _TARGETS,
    _fed_back_inputs,
    _forecaster,
    _HandSet,
    _history,
)
from tests.train.conftest import loop_config, loop_handler  # noqa: E402
from views_hydranet.utils.config_initializer import HydraNetConfig  # noqa: E402

BODY = "nll_softplus_lognormal"
CPU = torch.device("cpu")


def _config(**overrides):
    from tests.test_scheduled_sampling import TestGreenConfigAcceptance

    base = TestGreenConfigAcceptance()._base_config(
        body=BODY, forecast_composition="soft_gate", n_head_samples=1
    )
    base.update(overrides)
    return HydraNetConfig(**base)


def test_a_config_can_name_the_body_and_it_feeds_back_a_draw():
    cfg = _config()
    assert cfg.body == BODY and cfg.body_distribution == "lognormal"
    assert cfg.ss_feedback == "sample"


def test_the_body_needs_a_gate():
    with pytest.raises(ValueError, match="self_zeroed"):
        _config(forecast_composition="self_zeroed")


def test_no_nb_body_is_emitted_as_a_lognormal_and_the_nb_pair_still_is():
    with pytest.raises(ValueError, match="ADR-073"):
        _config(body="nll_softplus_nb", emit_distribution="lognormal")
    for emitted in ("nb", "truncated_nb"):
        with pytest.raises(ValueError, match="ADR-073"):
            _config(body=BODY, emit_distribution=emitted)
    assert _config(body="nll_softplus_nb", emit_distribution="truncated_nb").emit_distribution
    assert _config(body="nll_softplus_truncated_nb", emit_distribution="nb").emit_distribution


def test_the_body_is_a_distribution_body_without_its_own_zeros():
    from views_hydranet.body.bodies import DistributionBody, build_body
    from views_hydranet.distributions.family_loss import FamilyLoss
    from views_hydranet.distributions.lognormal import LognormalFamily

    body = build_body({"body": BODY}, FamilyLoss(LognormalFamily()))
    assert isinstance(body, DistributionBody)
    assert body.width == 2 and body.own_zeros is False and body.can_sample


def _lognormal_forecaster(**kwargs):
    model = _HandSet(family="lognormal", mean_at_zero=0.5)
    return _forecaster(model=model, **kwargs)


@pytest.mark.parametrize("composition", ["soft_gate", "threshold_gate"])
def test_a_forecast_delivers_the_whole_numbers_it_fed_back(composition):
    passes, per_pass, months, origin = 2, 2, 4, 2
    inference, model = _lognormal_forecaster(
        passes=passes,
        per_pass=per_pass,
        months=months,
        composition=composition,
        largest={t: 1e6 for t in _TARGETS},
    )
    deaths, _ = inference.generate_posterior_samples(_history(), origin=origin)
    assert np.isfinite(deaths).all() and np.array_equal(deaths, np.round(deaths))
    assert (deaths > 0).any() and deaths.min() >= 0
    fed = _fed_back_inputs(model, origin=origin, passes=passes, per_pass=per_pass, months=months)
    for d in range(passes):
        for k in range(per_pass):
            column = torch.from_numpy(deaths[..., d * per_pass + k])
            for month in range(1, months):
                delivered = column[month - 1].permute(2, 0, 1)
                assert torch.equal(fed[d][k][month - 1][0], torch.log1p(delivered))


def test_a_draw_above_the_size_limit_stops_the_forecast():
    inference, _ = _lognormal_forecaster(
        composition="soft_gate", largest={t: 0.001 for t in _TARGETS}
    )
    with pytest.raises(RuntimeError, match="ADR-082"):
        inference.generate_posterior_samples(_history(), origin=2)


def _loop_cfg():
    return loop_config(
        body=BODY,
        forecast_composition="soft_gate",
        rollout_feedback="sample",
        transformations={"log1p": ["lr_f1", "lr_f2", "lr_f3"]},
        features=["lr_f1", "lr_f2", "lr_f3"],
        input_channels=3,
        bn_recalibrate=False,
        run_type="calibration",
    )


def test_the_body_trains():
    from views_hydranet.infrastructure.reproducibility_gate import ReproducibilityGate
    from views_hydranet.train.training_engine import make, training_loop

    cfg = _loop_cfg()
    ReproducibilityGate.lock_entropy(np_seed=42, torch_seed=42)
    model, criterion, optimizer, scheduler = make(cfg, CPU)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    summary = training_loop(cfg, model, criterion, optimizer, scheduler, loop_handler(cfg), CPU)
    assert np.isfinite(summary["final_loss"]) and summary["final_loss"] > 0
    changed = [k for k, v in model.state_dict().items() if not torch.equal(v, before[k])]
    assert any("reg" in k for k in changed), "no weight of the regression heads moved"


def test_a_saved_model_comes_back_as_itself(tmp_path):
    from views_hydranet.train.train_model import train_model_artifact
    from views_hydranet.utils.model_artifact_fetcher import ModelArtifactFetcher

    cfg = _loop_cfg()
    model, _ = train_model_artifact(
        SimpleNamespace(artifacts=tmp_path), cfg, CPU, loop_handler(cfg)
    )
    (pt,) = sorted(tmp_path.glob("*.pt"))
    assert json.loads(pt.with_suffix(".pt.config.json").read_text())["body"] == BODY
    loaded, _ = ModelArtifactFetcher(
        path_model_artifacts=tmp_path,
        path_latest_model_artifacts=MagicMock(),
        config=cfg,
        add_config_function=lambda _: None,
        device=CPU,
    ).fetch_model_artifact(model_artifact_name=pt.stem)
    assert loaded.body == BODY
    for key, value in model.state_dict().items():
        assert torch.equal(value.cpu(), loaded.state_dict()[key].cpu()), key
