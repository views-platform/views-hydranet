"""The hurdle experiment's evaluation: one row per (origin, step, type), nothing pooled (#841).

Pure functions over arrays; no file paths. The runner (`run_eval.py`, #842) reads a run's files and
calls `score_origin` once per origin and type. Pooling over origins, steps or types is never done
here; a report may add a median over origins only beside the per-origin rows.

Reused by import, not copied (one shared function for both arms):
- `average_precision`, `brier` from the frozen ruler
  `reports/2026-07-17_lodestar_eval_dossier/tools/lodestar_score.py`;
- `randomized_pit`, `pit_noncalibration` from `scripts/proper_score_audit.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(_REPO / "scripts"),
    str(_REPO / "reports/2026-07-17_lodestar_eval_dossier/tools"),
]

from lodestar_score import average_precision, brier  # noqa: E402
from proper_score_audit import pit_noncalibration, randomized_pit  # noqa: E402

#: Cell groups by recorded deaths in the 12 months up to the origin's last known month.
TOP, NEXT = 10, 90
#: Bins of the last known month's recorded deaths: (name, low, high), inclusive.
LAST_MONTH_BINS = (("0", 0, 0), ("1_3", 1, 3), ("4_100", 4, 100), ("gt100", 101, np.inf))
EXCEEDANCE = (10, 100, 1000)


def match_cells(forecast_ids: np.ndarray, truth_ids: np.ndarray) -> np.ndarray:
    """Index into `truth_ids` for each forecast cell, in forecast order. Raises on a missing cell.

    The forecast covers 64,742 land_gaul cells and the truth file 64,818 land cells; a forecast
    cell without a recorded value is an error, never a zero.
    """
    order = np.argsort(truth_ids)
    pos = np.searchsorted(truth_ids, forecast_ids, sorter=order)
    pos = np.clip(pos, 0, len(truth_ids) - 1)
    idx = order[pos]
    missing = truth_ids[idx] != forecast_ids
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} forecast cells have no recorded value, e.g. "
            f"{forecast_ids[missing][:5].tolist()}"
        )
    return idx


def fair_crps(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fair (unbiased) ensemble CRPS per cell: E|X-y| - sum_ij |Xi-Xj| / (2 m (m-1)).

    `draws` is (cells, m), `y` is (cells,). The pairwise sum uses the sorted-draws identity
    sum_ij |Xi-Xj| = 2 sum_i (2i - m - 1) X_(i).
    """
    m = draws.shape[1]
    term1 = np.abs(draws - y[:, None]).mean(axis=1)
    xs = np.sort(draws, axis=1)
    weights = 2.0 * np.arange(1, m + 1) - m - 1
    pair_sum = 2.0 * (xs * weights).sum(axis=1)
    return term1 - pair_sum / (2.0 * m * (m - 1))


def _groups(history: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks: 10 largest, next 90, other active, quiet (by 12-month recorded sum)."""
    total = history.sum(axis=0)
    active = np.flatnonzero(total > 0)
    ranked = active[np.argsort(-total[active], kind="stable")]
    n = history.shape[1]
    masks = {}
    for name, sel in (
        ("top10", ranked[:TOP]),
        ("next90", ranked[TOP : TOP + NEXT]),
        ("other_active", ranked[TOP + NEXT :]),
    ):
        m = np.zeros(n, dtype=bool)
        m[sel] = True
        masks[name] = m
    masks["quiet"] = total == 0
    return masks


def _ratio(forecast: float, recorded: float) -> float:
    return float(forecast / recorded) if recorded > 0 else float("nan")


def score_origin(
    draws: np.ndarray,
    truth: np.ndarray,
    history: np.ndarray,
    *,
    origin: int,
    target: str,
    gated_body_mean: np.ndarray | None = None,
    gate_prob: np.ndarray | None = None,
    seed: int = 0,
) -> list[dict]:
    """Score one origin and one type: one row per forecast step.

    Args:
        draws: delivered draws, (steps, cells, S).
        truth: recorded deaths, (steps, cells), the same cells in the same order.
        history: recorded deaths in the 12 months up to and including the last known month,
            (12, cells); its last row is the last known month.
        gated_body_mean: gate x body mean from the body-mean dump, (steps, cells), optional.
        gate_prob: the gate's P(y > 0), (steps, cells), optional.
        seed: for the randomised PIT; fixed so a rerun gives the same numbers.
    """
    steps, n, _ = draws.shape
    if truth.shape != (steps, n) or history.shape[1] != n:
        raise ValueError(
            f"shapes disagree: draws {draws.shape}, truth {truth.shape}, history {history.shape}"
        )
    groups = _groups(history)
    last = history[-1]
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(steps):
        d, y = draws[t], truth[t]
        mean = d.mean(axis=1)
        event = y > 0
        totals = d.sum(axis=0)
        r: dict = {"origin": origin, "target": target, "step": t + 1}
        r["world_recorded"] = float(y.sum())
        r["world_forecast"] = float(mean.sum())
        r["world_ratio"] = _ratio(r["world_forecast"], r["world_recorded"])
        r["world_forecast_q05"] = float(np.quantile(totals, 0.05))
        r["world_forecast_q95"] = float(np.quantile(totals, 0.95))
        for g, m in groups.items():
            rec, fc = float(y[m].sum()), float(mean[m].sum())
            r[f"level_{g}_recorded"], r[f"level_{g}_forecast"] = rec, fc
            r[f"level_{g}_ratio"] = _ratio(fc, rec)
            r[f"level_{g}_cells"] = int(m.sum())
            if gated_body_mean is not None:
                r[f"level_{g}_body_mean_ratio"] = _ratio(float(gated_body_mean[t][m].sum()), rec)
        for b, lo, hi in LAST_MONTH_BINS:
            m = (last >= lo) & (last <= hi)
            rec, fc = float(y[m].sum()), float(mean[m].sum())
            r[f"lastmonth_{b}_recorded"], r[f"lastmonth_{b}_forecast"] = rec, fc
            r[f"lastmonth_{b}_ratio"] = _ratio(fc, rec)
            r[f"lastmonth_{b}_cells"] = int(m.sum())
        for k in EXCEEDANCE:
            r[f"exceed_{k}_recorded"] = int((y > k).sum())
            r[f"exceed_{k}_forecast"] = float((d > k).mean(axis=1).sum())
        pits = randomized_pit(y, d, rng)
        r["pit_noncalibration"] = pit_noncalibration(pits)[1]
        r["pit_noncalibration_events"] = (
            pit_noncalibration(pits[event])[1] if event.any() else float("nan")
        )
        crps = fair_crps(d, y)
        r["crps_all"] = float(crps.mean())
        r["crps_events"] = float(crps[event].mean()) if event.any() else float("nan")
        r["n_event_cells"] = int(event.sum())
        p_draw = (d > 0).mean(axis=1)
        r["ap_draws"] = average_precision(event.astype(int), p_draw)
        r["brier_draws"] = brier(event.astype(float), p_draw)
        if gated_body_mean is not None:
            r["world_body_mean"] = float(gated_body_mean[t].sum())
            r["world_body_mean_ratio"] = _ratio(r["world_body_mean"], r["world_recorded"])
        if gate_prob is not None:
            r["ap_gate"] = average_precision(event.astype(int), gate_prob[t])
            r["brier_gate"] = brier(event.astype(float), gate_prob[t])
        rows.append(r)
    return rows
