"""A ranking body's forecast is its raw score; every other body's is inverted to counts (#729).

ADR-081, amendment 2026-12-04: each body value declares ``output_estimates_target``. The forecast
inverts the target transform (log1p -> ``expm1``, ADR-039 step 4) only for a body whose output
estimates the target. A ranking body outputs a score whose order is what was trained; ``expm1`` of
it overflowed float32 to ``+inf`` in 37-44% of cells (views-models#729, smoke run 1).

What these tests pin:
* every row declares the property, and exactly the ranking bodies declare False;
* the row cannot be built without stating it;
* through the real pipeline (real VolumeHandler, real FeatureScaler): the count body's regression
  channels are ``expm1`` of the network output, the ranking bodies' are the network output to the
  bit, and the gate channels are the same for both;
* a score that the count path turns into ``+inf`` stays finite for the ranker, and the order of
  every finite cell is the same either way;
* the raw scores reach the PredictionFrame the evaluation reads;
* a config without ``body`` is refused, not defaulted.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("views_pipeline_core")

from views_hydranet.body.vocabulary import BODY_NAMES, RANKING_LOSSES, BodyName  # noqa: E402
from views_hydranet.utils.feature_scaler import FeatureScaler  # noqa: E402
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator  # noqa: E402
from views_hydranet.utils.volume_handler import VolumeHandler  # noqa: E402

REG = ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"]
CLS = ["by_sb_best", "by_ns_best", "by_os_best"]
TARGETS = REG + CLS
S = 3
RANKERS = ["listwise_softplus_point", "listwise_loggain_softplus_point"]
COUNTER = "mse_softplus_point"

CFG = {
    "run_type": "calibration",
    "steps": [1],
    "time_steps": 1,
    "regression_targets": REG,
    "classification_targets": CLS,
    "identity_cols": ["row", "col"],
    "features": REG,
    "transformations": {"log1p": REG},
    "height": 2,
    "width": 2,
    "time_col": "month_id",
    "id_col": "priogrid_gid",
    "index_names": ["month_id", "priogrid_gid"],
    "spatial_cols": ["row", "col"],
    "row_offset": 0,
    "col_offset": 0,
    "n_posterior_samples": S,
    "freeze_h": "none",
    "sampling_strategy": "threshold",
    "evaluation_mode": "stochastic",
    "aggregate_method": "arithmetic_mean",
}


# ── the declared property ────────────────────────────────────────────────────────────────────


def test_every_row_declares_it_and_only_the_ranking_bodies_say_no():
    for value, row in BODY_NAMES.items():
        assert isinstance(row.output_estimates_target, bool), value
        assert row.output_estimates_target is (row.loss_name not in RANKING_LOSSES), value
    assert sorted(v for v, r in BODY_NAMES.items() if not r.output_estimates_target) == sorted(
        RANKERS
    )


def test_a_row_cannot_be_declared_without_it():
    with pytest.raises(TypeError):
        BodyName("x_softplus_point", "standard", "mse")  # type: ignore[call-arg]


# ── through the real pipeline ────────────────────────────────────────────────────────────────


def _df(n_months: int = 6) -> pd.DataFrame:
    rows = []
    for t in range(100, 100 + n_months):
        for r in range(2):
            for c in range(2):
                rows.append(
                    {
                        "month_id": t,
                        "priogrid_gid": r * 2 + c + 1,
                        "row": float(r),
                        "col": float(c),
                        "lr_ged_sb": float(r + c),
                        "lr_ged_ns": 0.5,
                        "lr_ged_os": 0.0,
                    }
                )
    return pd.DataFrame(rows)


def _posterior() -> np.ndarray:
    """(T=1, H=2, W=2, C=6, S) float32, as the network emits. Regression scores span small values
    and values above float32's expm1 limit (~88.72); gate channels are probabilities."""
    rng = np.random.default_rng(3)
    post = np.empty((1, 2, 2, 6, S), dtype=np.float32)
    post[..., :3, :] = rng.uniform(0.0, 5.0, size=(1, 2, 2, 3, S))
    post[0, 0, 0, 0, :] = [95.0, 120.0, 300.0]  # +inf under expm1 in float32
    post[0, 1, 1, 1, :] = [60.0, 70.0, 80.0]  # finite but huge under expm1
    post[..., 3:, :] = rng.uniform(0.0, 1.0, size=(1, 2, 2, 3, S))
    return post


def _run(body: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Run step 1-5 for one origin; return each prediction channel as (H, W, S), and the input."""
    cfg = {**CFG, "body": body}
    handler = VolumeHandler.from_df(_df(), cfg)
    scaler = FeatureScaler(cfg)
    scaler._is_fitted = True
    orch = InferenceOrchestrator(cfg, MagicMock(spec=torch.nn.Module), torch.device("cpu"))
    post = _posterior()
    inference = MagicMock()
    inference.generate_posterior_samples.return_value = (post.copy(), None)
    with np.errstate(over="ignore"):
        pred, _ = orch._run_inference_pipeline(
            handler, scaler, inference, handler.shape[0] - 2, 0, 1, TARGETS
        )
    data = (
        pred.data.detach().cpu().numpy() if torch.is_tensor(pred.data) else np.asarray(pred.data)
    )
    c = pred.get_axis_idx("C")
    out = {}
    for name in TARGETS:
        idx = list(pred.channel_map).index(f"pred_{name}")
        out[name] = np.take(data, idx, axis=c)[0]
    return out, post[0]


@pytest.mark.parametrize("ranker", RANKERS)
def test_the_ranker_emits_the_raw_score_and_the_counter_emits_counts(ranker):
    counted, post = _run(COUNTER)
    ranked, _ = _run(ranker)
    for k, name in enumerate(REG):
        with np.errstate(over="ignore"):
            expected_counts = np.expm1(post[..., k, :])
        np.testing.assert_array_equal(counted[name], expected_counts)
        np.testing.assert_array_equal(ranked[name], post[..., k, :])
    for k, name in enumerate(CLS, start=3):
        np.testing.assert_array_equal(ranked[name], post[..., k, :])
        np.testing.assert_array_equal(counted[name], ranked[name])


@pytest.mark.parametrize("ranker", RANKERS)
def test_no_infinity_for_the_ranker_and_the_order_of_finite_cells_is_kept(ranker):
    counted, _ = _run(COUNTER)
    ranked, _ = _run(ranker)
    sb_counts, sb_scores = counted["lr_ged_sb"], ranked["lr_ged_sb"]
    assert np.isposinf(sb_counts).sum() == 3, "the fixture must reproduce the overflow"
    for name in REG:
        assert np.isfinite(ranked[name]).all(), name
        finite = np.isfinite(counted[name])
        a, b = counted[name][finite], ranked[name][finite]
        np.testing.assert_array_equal(np.argsort(a, kind="stable"), np.argsort(b, kind="stable"))
    # The cells that became +inf are the largest scores, so the ranker still ranks them on top.
    assert sb_scores[0, 0].min() > sb_scores[~np.isposinf(sb_counts)].max()


def test_the_raw_score_reaches_the_prediction_frame():
    cfg = {**CFG, "body": RANKERS[1]}
    handler = VolumeHandler.from_df(_df(), cfg)
    scaler = FeatureScaler(cfg)
    scaler._is_fitted = True
    orch = InferenceOrchestrator(cfg, MagicMock(spec=torch.nn.Module), torch.device("cpu"))
    post = _posterior()
    with patch("views_hydranet.utils.inference_orchestrator.HydraNetInference") as inf_cls:
        inf_cls.return_value.generate_posterior_samples.return_value = (post.copy(), None)
        frames = orch.generate_prediction_frames(
            handler, scaler, origins=[handler.shape[0] - 2], all_targets=TARGETS
        )
    values = np.asarray(frames[0]["lr_ged_sb"].values)
    assert np.isfinite(values).all()
    np.testing.assert_allclose(np.sort(values.ravel()), np.sort(post[0, ..., 0, :].ravel()))


def test_a_config_without_body_is_refused_not_defaulted():
    cfg = {k: v for k, v in CFG.items()}
    handler = VolumeHandler.from_df(_df(), cfg)
    scaler = FeatureScaler(cfg)
    scaler._is_fitted = True
    orch = InferenceOrchestrator(cfg, MagicMock(spec=torch.nn.Module), torch.device("cpu"))
    inference = MagicMock()
    inference.generate_posterior_samples.return_value = (_posterior(), None)
    with pytest.raises(ValueError, match="'body' is required"):
        orch._run_inference_pipeline(
            handler, scaler, inference, handler.shape[0] - 2, 0, 1, TARGETS
        )
