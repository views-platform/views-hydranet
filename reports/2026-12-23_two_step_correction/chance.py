"""Step 1 of the two-step correction: which past pairs a fit may use, and the chance of any deaths.

Plan: PLAN.md sections 2 and 5. Pure functions over arrays; no file is read here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

MIN_EVENT_CELLS = 100  # PLAN.md section 4


class TooFewPairs(ValueError):
    """Fewer cells with deaths than a fit needs; the arm is listed as not scored."""


def known_origins(origins: np.ndarray, *, step: int, month: int, trained_to: int) -> np.ndarray:
    """The origins whose step-`step` outcome is known by `month`.

    Origins are given by their last known month. One that lies before `trained_to`, the last month
    the model was trained on, is left out: its first forecast months were training data.
    """
    origins = np.asarray(origins)
    return origins[(origins + step <= month) & (origins >= trained_to)]


def check_pairs(outcome_months: np.ndarray, *, month: int, trained_to: int) -> None:
    """Stop if a pair leaks: its outcome is later than `month`, or the model was trained on it."""
    if (np.asarray(outcome_months) > month).any():
        raise ValueError(f"a pair has an outcome after the forecast month {month}")
    if (np.asarray(outcome_months) <= trained_to).any():
        raise ValueError(f"a pair is from a month the model was trained on (<= {trained_to})")


def _logit(gate: np.ndarray) -> np.ndarray:
    g = np.asarray(gate, dtype=np.float64)
    if not ((g > 0) & (g < 1)).all():
        raise ValueError("every gate value must lie strictly between 0 and 1")
    return np.log(g) - np.log1p(-g)


@dataclass(frozen=True)
class Chance:
    """P(any deaths) = sigmoid(a + b * logit(gate))."""

    a: float
    b: float

    def __call__(self, gate: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.a + self.b * _logit(gate))))


def fit_chance(gate: np.ndarray, event: np.ndarray) -> Chance:
    """Platt scaling by maximum likelihood. `event` is recorded deaths > 0, one per gate value."""
    event = np.asarray(event, dtype=bool)
    if event.sum() < MIN_EVENT_CELLS:
        raise TooFewPairs(f"{int(event.sum())} cells with deaths, {MIN_EVENT_CELLS} needed")
    x = np.column_stack([np.ones(event.size), _logit(gate)])
    n_event = event.sum()

    def loss(w):
        z = x @ w
        p = 1.0 / (1.0 + np.exp(-z))
        value = np.logaddexp(0.0, z).sum() - z[event].sum()
        return value / n_event, x.T @ (p - event) / n_event

    fit = minimize(loss, [0.0, 1.0], jac=True, method="BFGS", options={"gtol": 1e-7})
    if np.abs(fit.jac).max() > 1e-4 or not np.isfinite(fit.x).all():
        raise RuntimeError(f"the chance fit did not converge: {fit.message}")
    if fit.x[1] <= 0:
        raise RuntimeError(f"the chance fit reverses the order of cells: b = {fit.x[1]:.3f}")
    return Chance(float(fit.x[0]), float(fit.x[1]))
