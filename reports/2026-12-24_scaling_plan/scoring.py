"""The scores of PLAN.md section 6, for one type, one forecast month and one origin.

Pure functions over arrays; no file is read here. `draws` is (cells, S), `y` the recorded deaths.
Section numbers in brackets refer to reports/2026-09-30_evaluation_learning_report.md.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import isotonic_regression

PERCENTILES = (50, 80, 95)
TOP_CELLS = 100


def levels(y_fit: np.ndarray) -> dict[str, float]:
    """Any deaths, and percentiles of the non-zero cell-months of the FIT period [9e X2]."""
    events = np.asarray(y_fit)[np.asarray(y_fit) > 0]
    return {"any": 1.0, **{f"p{p}": float(np.percentile(events, p)) for p in PERCENTILES}}


def ap_star(positive: np.ndarray, score: np.ndarray) -> float:
    """Average precision, exact under ties, rescaled so that 0 is a random order and 1 perfect."""
    positive, score = np.asarray(positive, bool), np.asarray(score, float)
    size, n = len(positive), int(positive.sum())
    if n == 0 or n == size:
        return float("nan")
    _, group = np.unique(-score, return_inverse=True)
    members, hits = np.bincount(group), np.bincount(group, weights=positive)
    before, found = np.cumsum(members) - members, np.cumsum(hits) - hits
    total = 0.0
    for t, p, a, c in zip(members[hits > 0], hits[hits > 0], before[hits > 0], found[hits > 0]):
        j = np.arange(1, t + 1)
        rate = (p - 1) / (t - 1) if t > 1 else 0.0
        total += (p / t) * ((c + 1 + (j - 1) * rate) / (a + j)).sum()
    harmonic = (1 / np.arange(1, size + 1)).sum()
    chance = (n - 1) / (size - 1) + harmonic * (size - n) / (size * (size - 1))
    return float((total / n - chance) / (1 - chance))


def threshold_crps(draws: np.ndarray, y: np.ndarray, level: float) -> np.ndarray:
    """CRPS per cell that counts only the scale from `level` up (Gneiting & Ranjan 2011, eq. 14),
    in its fair form for a finite number of draws. Proper; it is not a selection of cells."""
    x, y = np.sort(np.maximum(draws, level), axis=1), np.maximum(y, level)
    m = x.shape[1]
    spread = ((2 * np.arange(1, m + 1) - m - 1) * x).sum(axis=1) / (m * (m - 1))
    return np.abs(x - y[:, None]).mean(axis=1) - spread


def concentration(per_cell: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """How few cells carry a score [9b L1]: the share of the 100 cells with most recorded deaths,
    and the effective number of cells."""
    top = np.argsort(-y, kind="stable")[:TOP_CELLS]
    total = per_cell.sum()
    return float(per_cell[top].sum() / total), float(total**2 / (per_cell**2).sum())


def _parts(p: np.ndarray, event: np.ndarray) -> tuple[float, float]:
    order = np.lexsort((event, p))
    ps, es = p[order], event[order].astype(float)
    distinct, group = np.unique(ps, return_inverse=True)
    n = np.bincount(group)
    refit = isotonic_regression(np.bincount(group, weights=es) / n, sample_weight=n)[group]
    score, best = ((ps - es) ** 2).mean(), ((refit - es) ** 2).mean()
    base = es.mean() * (1 - es.mean())
    return score - best, base - best


def reliability(
    p: np.ndarray, event: np.ndarray, rng: np.random.Generator, repeats: int = 200
) -> dict[str, float]:
    """The Brier score of the stated chances, split in MCB - DSC + UNC [9c N11].

    `mcb_floor`: the 99.5th percentile of MCB when the stated chances are exactly right [9c N4].
    MCB below it means no miscalibration is detected; it never means there is none.
    """
    p, event = np.asarray(p, float), np.asarray(event, bool)
    mcb, dsc = _parts(p, event)
    null = [_parts(p, rng.random(len(p)) < p)[0] for _ in range(repeats)]
    unc = event.mean() * (1 - event.mean())
    return {
        "brier": float(((p - event) ** 2).mean()),
        "mcb": float(mcb),
        "dsc": float(dsc),
        "unc": float(unc),
        "mcb_floor": float(np.quantile(null, 0.995)),
        "stated": float(p.sum()),
        "recorded": int(event.sum()),
    }


def resolution(
    y: np.ndarray, score: np.ndarray, target: float = 0.7
) -> tuple[np.ndarray, np.ndarray, float]:
    """How much larger one event must be than another before the forecast orders them rightly
    [9c N7]. All pairs of cells with deaths; a tie in the score counts one half.

    Returns the size ratios, the share ordered rightly at each (made non-decreasing), and the
    smallest ratio at which that share reaches `target` (infinite if it never does).
    """
    keep = y > 0
    y, score = y[keep], score[keep]
    i, j = np.triu_indices(len(y), 1)
    differ = y[i] != y[j]
    i, j = i[differ], j[differ]
    big, small = np.where(y[i] > y[j], i, j), np.where(y[i] > y[j], j, i)
    right = np.where(score[big] == score[small], 0.5, score[big] > score[small])
    ratio, group = np.unique(np.round(y[big] / y[small], 9), return_inverse=True)
    n = np.bincount(group)
    share = isotonic_regression(np.bincount(group, weights=right) / n, sample_weight=n)
    reached = np.flatnonzero(share >= target)
    return ratio, share, float(ratio[reached[0]]) if len(reached) else float("inf")


def firing_and_size(draws: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Does it fire as often as reality, and at the right size [2.4]?"""
    event = y > 0
    return {
        "activation_ratio": float((draws > 0).mean(axis=1).sum() / event.sum()),
        "size_ratio": float(np.median(draws[event].mean(axis=1) / y[event])),
    }
