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


def _no_gaps(draws: np.ndarray) -> None:
    """A missing draw (NaN) compares as "not above 0" and would be read as a zero."""
    if np.isnan(draws).any():
        raise ValueError("a draw is missing (NaN)")


def _own(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's own sizes in rising order at the front, 0 after them; and their number."""
    _no_gaps(draws)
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

    def correct(self, draws: np.ndarray) -> np.ndarray:
        return _mapped(self.map, draws)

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

        # a wide first simplex: the default one around (0, 0) is tiny and can run out of steps
        options = {
            "xatol": 1e-4,
            "fatol": 1e-7,
            "maxiter": 2000,
            "initial_simplex": [[0.0, 0.0], [0.5, 0.0], [0.0, 0.3]],
        }
        best = minimize(loss, [0.0, 0.0], method="Nelder-Mead", options=options)
        if not best.success:
            raise RuntimeError(f"the regression did not converge: {best.message}")
        return cls(float(best.x[0]), float(np.exp(best.x[1])), int((~two).sum()))


def _mid_levels(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct values and, for each, the share below it plus half the share at it."""
    distinct, index = np.unique(values, return_inverse=True)
    share = np.bincount(index, weights=weights) / weights.sum()
    return distinct, np.cumsum(share) - share / 2


END_LEVELS = (0.01, 0.99)  # MIN_EVENT_CELLS = 100 is what reading these two needs


@dataclass(frozen=True)
class QuantileMap:
    """Method b: the recorded size at the draw's rank (Bremnes 2007). Straight lines in log size.

    The mapping is read between the 1st and the 99th percentile of the draws in the fit. Outside
    them the ratio at that percentile is kept, so nothing is cut off (constant correction beyond
    the last percentile: Boe et al. 2007; Themessl et al. 2012). The single largest pair does not
    set the ratio: one recorded size of 113,395 moved it from 0.2 to 159, and for a forecast that
    was already right it pulled the largest draws down to about half.
    """

    log_from: tuple[float, ...]
    log_to: tuple[float, ...]

    def map(self, x: np.ndarray) -> np.ndarray:
        knots, shift = np.array(self.log_from), np.array(self.log_to) - np.array(self.log_from)
        logs = np.log(x)
        inside = np.interp(logs, knots, self.log_to)
        outside = logs + np.interp(logs, knots, shift)
        return np.exp(np.where((logs < knots[0]) | (logs > knots[-1]), outside, inside))

    def correct(self, draws: np.ndarray) -> np.ndarray:
        return _mapped(self.map, draws)

    @classmethod
    def fit(cls, draws: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> QuantileMap:
        _, n = _checked(draws, y)
        _enough(len(y))
        weights = np.broadcast_to(1.0 / n[:, None], draws.shape)[draws > 0]
        x, x_level = _mid_levels(draws[draws > 0], weights)
        recorded, recorded_level = _mid_levels(y, np.ones(len(y)))
        inside = (x_level >= END_LEVELS[0]) & (x_level <= END_LEVELS[1])
        log_from, level = np.log(x[inside]), x_level[inside]
        low, high = np.interp(END_LEVELS, x_level, np.log(x))
        if low < log_from[0]:
            log_from, level = np.r_[low, log_from], np.r_[END_LEVELS[0], level]
        if high > log_from[-1]:
            log_from, level = np.r_[log_from, high], np.r_[level, END_LEVELS[1]]
        log_to = np.interp(level, recorded_level, np.log(recorded))
        return cls(tuple(log_from.tolist()), tuple(log_to.tolist()))


def ranks(draws: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomised rank of `y` among the cell's own sizes, on (0, 1): flat if calibrated."""
    own, n = _checked(draws, y)
    used = np.arange(own.shape[1]) < n[:, None]
    below = (used & (own < y[:, None])).sum(axis=1)
    equal = (used & (own == y[:, None])).sum(axis=1)
    return (below + rng.random(len(y)) * (equal + 1)) / (n + 1)


@dataclass(frozen=True)
class Recalibration:
    """Method c (Kuleshov et al. 2018): move each draw from its rank level in the cell to the level
    that recorded sizes really take there. Never above the cell's largest own size."""

    levels: tuple[float, ...]  # the ranks of the recorded sizes, in rising order

    def correct(self, draws: np.ndarray) -> np.ndarray:
        own, n = _own(draws)
        if ((own > 0) & (own < 1)).any():
            raise ValueError("a draw lies between 0 and 1; death counts are whole numbers")
        # the cell's k-th own size stands at level k / (n + 1)
        levels = np.array(self.levels)
        k = np.arange(1, own.shape[1] + 1)
        level = np.interp(
            np.minimum(k / (n[:, None] + 1), 1.0),
            (np.arange(len(levels)) + 0.5) / len(levels),
            levels,
        )
        # read the cell's own sizes at the new level; slot 0 is size 1, the smallest possible
        logs = np.column_stack([np.zeros(len(own)), np.log(np.where(own > 0, own, 1.0))])
        slot = np.minimum(level * (n[:, None] + 1), n[:, None])
        low = np.floor(slot).astype(int)
        high = np.minimum(low + 1, n[:, None])
        at_low, at_high = (np.take_along_axis(logs, i, axis=1) for i in (low, high))
        moved = np.exp(at_low + (slot - low) * (at_high - at_low))
        # back to where each draw stood
        order = np.argsort(np.where(draws > 0, draws, np.inf), axis=1, kind="stable")
        out = np.empty_like(moved)
        np.put_along_axis(out, order, moved, axis=1)
        return np.where(draws > 0, out, 0.0)

    @classmethod
    def fit(cls, draws: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> Recalibration:
        levels = ranks(draws, y, rng)
        _enough(len(y))
        return cls(tuple(np.sort(levels).tolist()))


METHODS = {"a": Regression.fit, "b": QuantileMap.fit, "c": Recalibration.fit}


def _mapped(function, x: np.ndarray) -> np.ndarray:
    _no_gaps(x)
    out = np.zeros(x.shape)
    out[x > 0] = function(x[x > 0])
    return out


def redraw(
    draws: np.ndarray, chance: np.ndarray, opened_sizes: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Give each cell a new number of non-zero draws: each of the S is non-zero with its `chance`.

    A cell keeps its own sizes as far as they reach, each once; only a cell that needs more of them
    than it has repeats some. Repeats make a forecast look too narrow, so they are avoided. A cell
    with none takes its sizes from `opened_sizes`.
    """
    _no_gaps(draws)
    n = (draws > 0).sum(axis=1)
    wanted = rng.random(draws.shape) < np.asarray(chance)[:, None]
    # the cell's own sizes first, in random order, then its zeros
    order = np.argsort(np.where(draws > 0, rng.random(draws.shape), 2.0), axis=1)
    own = np.take_along_axis(draws, order, axis=1)
    slot = np.arange(draws.shape[1])
    repeat = (rng.random(draws.shape) * n[:, None]).astype(int)
    size = np.take_along_axis(own, np.where(slot < n[:, None], slot, repeat), axis=1)
    opened = n == 0
    size[opened] = rng.choice(opened_sizes, size=(int(opened.sum()), draws.shape[1]))
    # the k-th draw that is non-zero takes the k-th size, wherever among the S it stands
    place = np.maximum(np.cumsum(wanted, axis=1) - 1, 0)
    return np.where(wanted, np.take_along_axis(size, place, axis=1), 0.0)


def sizes_once_per_cell_month(month: np.ndarray, cell: np.ndarray, size: np.ndarray) -> np.ndarray:
    """The recorded sizes with each (month, cell) counted once, however many forecasts it is in."""
    keys, first, index = np.unique(
        np.column_stack([month, cell]), axis=0, return_index=True, return_inverse=True
    )
    if not np.array_equal(size[first][index.ravel()], size):
        raise ValueError("one cell and month has two different recorded sizes")
    return size[first]
