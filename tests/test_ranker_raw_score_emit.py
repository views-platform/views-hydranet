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
* a score that ``expm1`` turns into ``+inf`` stops the count body's forecast (#707) and is
  delivered unchanged by the ranker; where every count is finite, the order of the cells is the
  same either way;
* the raw scores reach the PredictionFrame the evaluation reads;
* a config without ``body`` is refused, not defaulted;
* added after the independent guard audit (2026-12-04): cell by cell on the emitted frame, against
  the volume's own cell ledger, over two origins, on both emission paths (batch and streaming), in
  point mode too; and the forecast reads the DECLARED flag, not one derived from the loss.
"""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from tests._training_support_for import never_refusing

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
    # ADR-082: needed by the count body. This dict is not validated; a validated config of a
    # ranking body must not hold it.
    "max_forecast_to_training_ratio": 1000.0,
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


def _posterior(overflow: bool = True) -> np.ndarray:
    """(T=1, H=2, W=2, C=6, S) float32, as the network emits. Regression scores span small values
    and, with ``overflow``, values above float32's expm1 limit (~88.72); gate channels are
    probabilities. Since #707 a count body's forecast is refused when a count is not finite, so
    the count body is run with ``overflow=False``: the same cell is then the largest finite one."""
    rng = np.random.default_rng(3)
    post = np.empty((1, 2, 2, 6, S), dtype=np.float32)
    post[..., :3, :] = rng.uniform(0.0, 5.0, size=(1, 2, 2, 3, S))
    # +inf under expm1 in float32, or the largest finite values of the fixture
    post[0, 0, 0, 0, :] = [95.0, 120.0, 300.0] if overflow else [81.0, 83.0, 85.0]
    post[0, 1, 1, 1, :] = [60.0, 70.0, 80.0]  # finite but huge under expm1
    post[0, 1, 0, 2, :] = [-1.5, -0.2, -3.0]  # negative: "raw" must mean unchanged, not clipped
    post[..., 3:, :] = rng.uniform(0.0, 1.0, size=(1, 2, 2, 3, S))
    return post


def _run(body: str, overflow: bool = True) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Run step 1-5 for one origin; return each prediction channel as (H, W, S), and the input."""
    cfg = {**CFG, "body": body}
    handler = VolumeHandler.from_df(_df(), cfg)
    scaler = FeatureScaler(cfg)
    scaler._is_fitted = True
    orch = InferenceOrchestrator(
        cfg,
        MagicMock(spec=torch.nn.Module),
        torch.device("cpu"),
        largest_training_values=never_refusing(cfg),
    )
    post = _posterior(overflow)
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
    counted, post_finite = _run(COUNTER, overflow=False)
    ranked, post = _run(ranker)
    for k, name in enumerate(REG):
        expected_counts = np.expm1(post_finite[..., k, :])
        assert np.isfinite(expected_counts).all(), "the count body's fixture must not overflow"
        np.testing.assert_array_equal(counted[name], expected_counts)
        np.testing.assert_array_equal(ranked[name], post[..., k, :])
    for k, name in enumerate(CLS, start=3):
        np.testing.assert_array_equal(ranked[name], post[..., k, :])
        np.testing.assert_array_equal(counted[name], post_finite[..., k, :])


@pytest.mark.parametrize("ranker", RANKERS)
def test_no_infinity_for_the_ranker_and_the_order_of_finite_cells_is_kept(ranker):
    # The scores that overflow under expm1: the count body's forecast is refused (#707) ...
    with pytest.raises(RuntimeError, match="after the inversion"):
        _run(COUNTER)
    # ... and the ranker delivers them, finite, and still on top.
    ranked, post = _run(ranker)
    with np.errstate(over="ignore"):
        would_overflow = np.isposinf(np.expm1(post[..., 0, :]))
    assert would_overflow.sum() == 3, "the fixture must reproduce the overflow"
    for name in REG:
        assert np.isfinite(ranked[name]).all(), name
    sb_scores = ranked["lr_ged_sb"]
    assert sb_scores[0, 0].min() > sb_scores[~would_overflow].max()
    # Where every count is finite, counts and scores order the cells the same way.
    counted, _ = _run(COUNTER, overflow=False)
    ranked_finite, _ = _run(ranker, overflow=False)
    for name in REG:
        assert np.isfinite(counted[name]).all(), name
        a, b = counted[name].ravel(), ranked_finite[name].ravel()
        np.testing.assert_array_equal(np.argsort(a, kind="stable"), np.argsort(b, kind="stable"))


def test_the_raw_score_reaches_the_prediction_frame():
    cfg = {**CFG, "body": RANKERS[1]}
    handler = VolumeHandler.from_df(_df(), cfg)
    scaler = FeatureScaler(cfg)
    scaler._is_fitted = True
    orch = InferenceOrchestrator(
        cfg,
        MagicMock(spec=torch.nn.Module),
        torch.device("cpu"),
        largest_training_values=never_refusing(cfg),
    )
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
    """Since ADR-082 the body is read when the orchestrator is built, so the refusal comes
    there, before any forecast is made."""
    cfg = {k: v for k, v in CFG.items()}
    with pytest.raises(ValueError, match="'body' is required"):
        InferenceOrchestrator(
            cfg, MagicMock(spec=torch.nn.Module), torch.device("cpu"), largest_training_values=None
        )


# ── added after the independent guard audit (2026-12-04) ─────────────────────────────────────
# Survivors closed: a later origin re-inverted (M11), scores routed to the wrong cell (M26, M30),
# the streaming path (M29), point mode (M27, M28), a consumer deriving the flag (M08, M09), and a
# clip at zero (M13, via the negative scores in the fixture).

ORIGIN_OFFSETS = (3, 2)  # two origins, counted back from the end of the 6-month frame


def _setup(body: str, **overrides):
    cfg = {**CFG, "body": body, **overrides}
    handler = VolumeHandler.from_df(_df(), cfg)
    scaler = FeatureScaler(cfg)
    scaler._is_fitted = True
    orch = InferenceOrchestrator(
        cfg,
        MagicMock(spec=torch.nn.Module),
        torch.device("cpu"),
        largest_training_values=never_refusing(cfg),
    )
    origins = [handler.shape[0] - k for k in ORIGIN_OFFSETS]
    return handler, scaler, orch, origins


def _posteriors(overflow: bool) -> list[np.ndarray]:
    """One posterior per origin, different from each other so a mix-up between origins shows."""
    first = _posterior(overflow)
    second = first.copy()
    second[..., :3, :] = second[..., :3, :][:, ::-1, ::-1] + 0.25  # other cells, other values
    return [first, second]


def _unit_grid(handler, origin: int) -> np.ndarray:
    """The cell id at each (h, w) of the forecast window, read from the volume's own ledger, so the
    test does not assume how the grid is oriented."""
    window = handler.slice_time(origin + 1, origin + 2)
    data = window.data.detach().cpu().numpy() if torch.is_tensor(window.data) else window.data
    ids = np.take(
        np.asarray(data),
        list(window.channel_map).index("priogrid_gid"),
        axis=window.get_axis_idx("C"),
    )
    return np.asarray(ids)[0].astype(int)


def _frames(body: str, streaming: bool, **overrides):
    handler, scaler, orch, origins = _setup(body, **overrides)
    # A count body is refused when a count is not finite (#707), so only a ranking body, whose
    # scores are not inverted, is given the scores that overflow under expm1.
    posts = _posteriors(overflow=not BODY_NAMES[body].output_estimates_target)
    with (
        patch("views_hydranet.utils.inference_orchestrator.HydraNetInference") as inf_cls,
        np.errstate(over="ignore"),
    ):
        inf_cls.return_value.generate_posterior_samples.side_effect = [
            (p.copy(), None) for p in posts
        ]
        if streaming:
            got: dict[int, dict] = {}
            orch.generate_prediction_frames_streaming(
                handler,
                scaler,
                origins=origins,
                all_targets=TARGETS,
                origin_sink=lambda i, d: got.__setitem__(i, d),
            )
            frames = [got[i] for i in range(len(origins))]
        else:
            frames = orch.generate_prediction_frames(
                handler, scaler, origins=origins, all_targets=TARGETS
            )
    return handler, origins, posts, frames


def _expected_by_unit(handler, origin, post, k, transform, point):
    grid = _unit_grid(handler, origin)
    vals = post[0, ..., k, :]
    with np.errstate(over="ignore"):
        vals = transform(vals)
    if point:
        vals = vals.mean(axis=-1, keepdims=True)
    return {
        int(grid[h, w]): vals[h, w] for h in range(grid.shape[0]) for w in range(grid.shape[1])
    }


def _check(body, streaming, point):
    overrides = {"evaluation_mode": "point"} if point else {}
    handler, origins, posts, frames = _frames(body, streaming, **overrides)
    raw = not BODY_NAMES[body].output_estimates_target
    for o, (origin, post, frame) in enumerate(zip(origins, posts, frames)):
        for k, name in enumerate(TARGETS):
            transform = (lambda x: x) if (raw or k >= 3) else np.expm1
            want = _expected_by_unit(handler, origin, post, k, transform, point)
            pf = frame[name]
            values = np.asarray(pf.values)
            units = np.asarray(pf.identifiers["unit"]).astype(int)
            assert sorted(units.tolist()) == sorted(want), (o, name)
            for row, unit in enumerate(units):
                np.testing.assert_allclose(
                    values[row], want[unit], rtol=1e-6, err_msg=f"origin {o}, {name}, unit {unit}"
                )
            if raw and k < 3:
                assert np.isfinite(values).all(), (o, name)


@pytest.mark.parametrize("point", [False, True], ids=["stochastic", "point"])
@pytest.mark.parametrize("streaming", [False, True], ids=["batch", "streaming"])
@pytest.mark.parametrize("body", [COUNTER, *RANKERS])
def test_cell_by_cell_on_the_emitted_frame_over_two_origins(body, streaming, point):
    _check(body, streaming, point)


def test_the_forecast_reads_the_declared_flag_not_the_loss(monkeypatch):
    """Declare the count body as not estimating its target: its forecast must then be raw. A
    consumer that derived the flag from the loss name would still invert it."""
    row = BODY_NAMES[COUNTER]
    monkeypatch.setitem(BODY_NAMES, COUNTER, replace(row, output_estimates_target=False))
    out, post = _run(COUNTER)
    for k, name in enumerate(REG):
        np.testing.assert_array_equal(out[name], post[..., k, :])
