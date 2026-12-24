"""Step 2 of the two-step correction: the size of a non-zero draw.

Plan: PLAN.md section 3. Pure functions over arrays; no file is read here.

`draws` is (cells, S), zeros included. A cell's "own" sizes are its non-zero draws. Every fit takes
cells that had deaths (`y` > 0) and have at least one own size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from chance import MIN_EVENT_CELLS, TooFewPairs
from scipy.optimize import minimize


def _own(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's own sizes in rising order at the front, 0 after them; and their number."""
    n = (draws > 0).sum(axis=1)
    ordered = np.sort(np.where(draws > 0, draws, np.inf), axis=1)
    return np.where(np.isfinite(ordered), ordered, 0.0), n


def _checked(draws: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    own, n = _own(draws)
    if not (y > 0).all():
        raise ValueError("a fit cell has no recorded deaths")
    if not (n > 0).all():
        raise ValueError("a fit cell has no non-zero draw")
    return own, n


def _enough(n_cells: int) -> None:
    if n_cells < MIN_EVENT_CELLS:
        raise TooFewPairs(f"{n_cells} cells for the size fit, {MIN_EVENT_CELLS} needed")


def _pick_own(own: np.ndarray, n: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One of the cell's own sizes at random in every slot; 0 for a cell with none."""
    index = (rng.random(own.shape) * n[:, None]).astype(int)
    return np.take_along_axis(own, np.minimum(index, np.maximum(n - 1, 0)[:, None]), axis=1)


def fair_crps_of_sizes(own: np.ndarray, n: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fair CRPS per cell from the first `n` (rising) values of each row. Needs n >= 2."""
    rank = np.arange(1, own.shape[1] + 1)
    used = rank <= n[:, None]
    error = np.where(used, np.abs(own - y[:, None]), 0.0).sum(axis=1) / n
    spread = np.where(used, (2 * rank - n[:, None] - 1) * own, 0.0).sum(axis=1)
    return error - spread / (n * (n - 1))


@dataclass(frozen=True)
class Regression:
    """Method a: exp(a + b log x), b > 0, by minimum fair CRPS (Gneiting et al. 2005)."""

    a: float
    b: float
    cells_left_out: int  # fit cells with one own size, where the fair CRPS is undefined

    def map(self, x: np.ndarray) -> np.ndarray:
        return np.exp(self.a + self.b * np.log(x))

    def sizes(self, draws: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return _mapped(self.map, _pick_own(*_own(draws), rng))

    @classmethod
    def fit(cls, draws: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> Regression:
        own, n = _checked(draws, y)
        two = n >= 2
        _enough(int(two.sum()))
        own, n, y = own[two], n[two], y[two]
        logs = np.log(np.where(own > 0, own, 1.0))

        def loss(w):
            with np.errstate(over="ignore", invalid="ignore"):
                value = fair_crps_of_sizes(np.exp(w[0] + np.exp(w[1]) * logs), n, y).mean()
            return value if np.isfinite(value) else np.inf

        best = minimize(
            loss, [0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7}
        )
        if not best.success:
            raise RuntimeError(f"the regression did not converge: {best.message}")
        return cls(float(best.x[0]), float(np.exp(best.x[1])), int((~two).sum()))


def _mid_levels(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct values and, for each, the share below it plus half the share at it."""
    distinct, index = np.unique(values, return_inverse=True)
    share = np.bincount(index, weights=weights) / weights.sum()
    return distinct, np.cumsum(share) - share / 2


@dataclass(frozen=True)
class QuantileMap:
    """Method b: the recorded size at the draw's rank (Bremnes 2007). Straight lines in log size.

    Outside the sizes in the fit, the ratio at the nearest one is kept.
    """

    log_from: tuple[float, ...]
    log_to: tuple[float, ...]

    def map(self, x: np.ndarray) -> np.ndarray:
        knots, shift = np.array(self.log_from), np.array(self.log_to) - np.array(self.log_from)
        logs = np.log(x)
        inside = np.interp(logs, knots, self.log_to)
        outside = logs + np.interp(logs, knots, shift)
        return np.exp(np.where((logs < knots[0]) | (logs > knots[-1]), outside, inside))

    def sizes(self, draws: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return _mapped(self.map, _pick_own(*_own(draws), rng))

    @classmethod
    def fit(cls, draws: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> QuantileMap:
        _, n = _checked(draws, y)
        _enough(len(y))
        weights = np.broadcast_to(1.0 / n[:, None], draws.shape)[draws > 0]
        x, level = _mid_levels(draws[draws > 0], weights)
        recorded, recorded_level = _mid_levels(y, np.ones(len(y)))
        log_to = np.interp(level, recorded_level, np.log(recorded))
        return cls(tuple(np.log(x).tolist()), tuple(log_to.tolist()))


def ranks(draws: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomised rank of `y` among the cell's own sizes, on (0, 1): flat if calibrated."""
    own, n = _checked(draws, y)
    used = np.arange(own.shape[1]) < n[:, None]
    below = (used & (own < y[:, None])).sum(axis=1)
    equal = (used & (own == y[:, None])).sum(axis=1)
    return (below + rng.random(len(y)) * (equal + 1)) / (n + 1)


@dataclass(frozen=True)
class Recalibration:
    """Method c: read the cell's own distribution at the levels recorded sizes really took
    (Kuleshov et al. 2018). Never above the cell's largest own size."""

    levels: tuple[float, ...]

    def sizes(self, draws: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        own, n = _own(draws)
        if ((own > 0) & (own < 1)).any():
            raise ValueError("a draw lies between 0 and 1; death counts are whole numbers")
        # slot 0 is size 1, the smallest possible; slot k is the cell's k-th own size
        logs = np.column_stack([np.zeros(len(own)), np.log(np.where(own > 0, own, 1.0))])
        slot = rng.choice(np.array(self.levels), size=own.shape) * (n[:, None] + 1)
        slot = np.minimum(slot, n[:, None])
        low = np.floor(slot).astype(int)
        high = np.minimum(low + 1, n[:, None])
        at_low, at_high = (np.take_along_axis(logs, i, axis=1) for i in (low, high))
        return np.where(n[:, None] > 0, np.exp(at_low + (slot - low) * (at_high - at_low)), 0.0)

    @classmethod
    def fit(cls, draws: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> Recalibration:
        levels = ranks(draws, y, rng)
        _enough(len(y))
        return cls(tuple(np.sort(levels).tolist()))


METHODS = {"a": Regression.fit, "b": QuantileMap.fit, "c": Recalibration.fit}


def _mapped(function, x: np.ndarray) -> np.ndarray:
    out = np.zeros(x.shape)
    out[x > 0] = function(x[x > 0])
    return out


def size_only(draws: np.ndarray, fit, rng: np.random.Generator) -> np.ndarray:
    """Correct the sizes; every zero stays zero and every non-zero draw stays non-zero."""
    if hasattr(fit, "map"):
        return _mapped(fit.map, draws)
    return np.where(draws > 0, fit.sizes(draws, rng), 0.0)


def chance_and_size(
    draws: np.ndarray,
    chance: np.ndarray,
    fit,
    opened_sizes: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Each draw is non-zero with the cell's corrected chance. Its size is one of the cell's
    own, corrected by `fit` (None: as it is); a cell with none takes one from `opened_sizes`."""
    own, n = _own(draws)
    size = _pick_own(own, n, rng) if fit is None else fit.sizes(draws, rng)
    opened = n == 0
    size[opened] = rng.choice(opened_sizes, size=(int(opened.sum()), draws.shape[1]))
    return np.where(rng.random(draws.shape) < np.asarray(chance)[:, None], size, 0.0)


def sizes_once_per_cell_month(month: np.ndarray, cell: np.ndarray, size: np.ndarray) -> np.ndarray:
    """The recorded sizes with each (month, cell) counted once, however many forecasts it is in."""
    keys, first, index = np.unique(
        np.column_stack([month, cell]), axis=0, return_index=True, return_inverse=True
    )
    if not np.array_equal(size[first][index.ravel()], size):
        raise ValueError("one cell and month has two different recorded sizes")
    return size[first]
