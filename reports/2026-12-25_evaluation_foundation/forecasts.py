"""Known forecasts, the same forecasts with one known error, and reality drawn from them.

PREREGISTRATION_1.md sections 3 and 4. A forecast is, for every cell, a chance of any deaths `p`,
and a distribution of sizes given deaths: `sizes` (one per source cell), `take` (which source cell
each cell uses) and `k` (a factor on the size). No file is read here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import betainc, expit, logit, ndtr, ndtri
from scipy.stats import nbinom

ERRORS = {
    "too rare": (0.8, 0.5),
    "too often": (1.25, 2.0),
    "too small": (0.67, 0.33),
    "too large": (1.5, 3.0),
    "wrong place": (1, 3),
    "wrong cells": (0.1, 0.5),
    "too flat": (0.85, 0.6),
    "wrong sizes": (0.1, 0.5),
}
COLUMNS, BLOCK = 720, 10  # the grid has 720 columns; luck is shared in blocks of 10 x 10 cells


class NegativeBinomialSizes:
    """Sizes above zero from a negative binomial, per source cell."""

    def __init__(self, mu, theta):
        self.mu, self.theta = np.asarray(mu, float), np.asarray(theta, float)
        self.positive = -np.expm1(-self.theta * np.log1p(self.mu / self.theta))

    def at_least(self, x, cell):
        """P(size >= x) for whole x >= 1, one per entry of `cell`."""
        x, mu, theta = np.broadcast_arrays(np.asarray(x, float), self.mu[cell], self.theta[cell])
        tail = betainc(np.maximum(x, 1), theta, mu / (mu + theta)) / self.positive[cell]
        return np.where(x <= 1, 1.0, np.minimum(tail, 1.0))

    def draw(self, cell, rng):
        """Exact: the first event of a Poisson process with a gamma rate falls before time 1."""
        mu, theta = self.mu[cell], self.theta[cell]
        first = -np.log1p(-rng.random(len(cell)) * self.positive[cell])
        time = np.minimum(np.expm1(first / theta) * theta / mu, 1.0)
        rate = rng.gamma(theta + 1) / (theta / mu + time)
        return 1.0 + rng.poisson(rate * (1 - time))

    def quantile(self, u, cell):
        """The size below which a share `u` of the distribution lies."""
        mu, theta = self.mu[cell], self.theta[cell]
        return np.maximum(
            nbinom.isf((1 - u) * self.positive[cell], theta, theta / (theta + mu)), 1
        )


class RecordedSizes:
    """Sizes picked from each cell's own recorded non-zero months. `history` [month, cell]."""

    def __init__(self, history):
        history = np.asarray(history, float)
        self.count = (history > 0).sum(axis=0)
        self.start = np.cumsum(self.count) - self.count
        ordered = np.sort(history.T, axis=1)
        self.values = ordered[ordered > 0]

    def _pick(self, i, cell):
        return self.values[self.start[cell] + i]

    def at_least(self, x, cell):
        x, cell = np.broadcast_arrays(np.asarray(x, float), cell)
        out = np.zeros(len(cell))
        for i in range(int(self.count.max(initial=0))):
            has = np.flatnonzero(self.count[cell] > i)
            out[has] += self._pick(i, cell[has]) >= x[has]
        return out / np.maximum(self.count[cell], 1)

    def draw(self, cell, rng):
        return self.quantile(rng.random(len(cell)), cell)

    def quantile(self, u, cell):
        n = self.count[cell]
        return self._pick(np.minimum((u * n).astype(int), n - 1), cell)


@dataclass(frozen=True)
class Forecast:
    p: np.ndarray
    sizes: object
    take: np.ndarray
    k: float = 1.0

    def scale(self, x):
        return np.maximum(np.floor(self.k * x + 0.5), 1) if self.k != 1 else x

    def size_at_least(self, level, cell):
        """P(size >= level | deaths) after the factor k."""
        level = np.ceil(np.asarray(level, float))
        if self.k != 1:
            level = np.where(level <= 1, 1, np.maximum(np.ceil((level - 0.5) / self.k), 1))
        return self.sizes.at_least(level, self.take[cell])

    def chance(self, level):
        """The exact chance of reaching `level`, for every cell."""
        out, cell = np.zeros(len(self.p)), np.flatnonzero(self.p > 0)
        out[cell] = self.p[cell] * self.size_at_least(level, cell)
        return out

    def draws(self, s, rng):
        """`s` draws per cell, only the non-zero ones: (cell, size), sorted by cell, then size."""
        cell = np.repeat(np.arange(len(self.p)), rng.binomial(s, self.p))
        size = self.scale(self.sizes.draw(self.take[cell], rng))
        order = np.lexsort((size, cell))
        return cell[order], size[order]


def _shifted(p, total):
    """`p` with one shift on the log-odds, so that it sums to `total`. 0 and 1 stay as they are."""
    free = (p > 0) & (p < 1)
    z, fixed = logit(p[free]), (p == 1).sum()
    if not fixed < total < fixed + free.sum():
        raise ValueError("no shift gives the wanted number of cells")
    shift = brentq(lambda a: expit(z + a).sum() + fixed - total, -30, 30, xtol=1e-12)
    out = p.copy()
    out[free] = expit(z + shift)
    return out


def _exchanged(n_cells, among, share, rng):
    """Which cell each cell takes its forecast from, when a share of `among` is exchanged."""
    take = np.arange(n_cells)
    chosen = rng.choice(among, int(round(share * len(among))), replace=False)
    take[chosen] = np.roll(chosen, 1)  # `chosen` is in random order, and nobody keeps its own
    return take


def with_error(right: Forecast, error: str, strength: float, grid: np.ndarray, rng) -> Forecast:
    """The right forecast with one error. `grid` holds the priogrid number of every cell."""
    p, n, total = right.p, len(right.p), right.p.sum()
    if error in ("too rare", "too often"):
        return replace(right, p=_shifted(p, strength * total))
    if error in ("too small", "too large"):
        return replace(right, k=strength)
    if error == "wrong place":
        at = {g: i for i, g in enumerate(grid.tolist())}
        west = [
            at.get(g - strength, i) if (g - 1) % COLUMNS >= strength else i
            for i, g in enumerate(grid.tolist())
        ]
        west = np.array(west)
        return replace(right, p=_shifted(p[west], total), take=right.take[west])
    if error == "wrong cells":
        other = _exchanged(n, np.arange(n), strength, rng)
        return replace(right, p=p[other], take=right.take[other])
    if error == "wrong sizes":
        other = _exchanged(n, np.flatnonzero(p > 0), strength, rng)
        return replace(right, take=right.take[other])
    if error == "too flat":
        free = (p > 0) & (p < 1)
        z = logit(p[free])
        centre = (p[free] * z).sum() / p[free].sum()
        flat = p.copy()
        flat[free] = expit(centre + strength * (z - centre))
        return replace(right, p=_shifted(flat, total))
    if error == "no deaths":
        return replace(right, p=np.zeros(n))
    raise ValueError(error)


def blocks(grid: np.ndarray) -> np.ndarray:
    """The number of the 10 x 10 block each cell lies in."""
    row, column = (grid - 1) // COLUMNS, (grid - 1) % COLUMNS
    return np.unique(row // BLOCK * COLUMNS + column // BLOCK, return_inverse=True)[1]


def reality(months: list[Forecast], block: np.ndarray, rho: float, rng):
    """One reality for successive start months: a list of (cells with deaths, their sizes).

    Each cell keeps exactly its own chance and sizes. With rho > 0 the cells of a block share a
    shock that stays the same in all months: one for deaths, one for size.
    """
    shared = rng.standard_normal((2, block.max() + 1)) * np.sqrt(rho)
    out = []
    for f in months:
        own = rng.standard_normal(len(f.p)) * np.sqrt(1 - rho)
        cell = np.flatnonzero(shared[0][block] + own < ndtri(f.p))
        z = shared[1][block[cell]] + rng.standard_normal(len(cell)) * np.sqrt(1 - rho)
        out.append((cell, f.scale(f.sizes.quantile(ndtr(z), f.take[cell]))))
    return out
