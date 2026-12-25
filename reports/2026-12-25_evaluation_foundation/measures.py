"""The measures of PREREGISTRATION_1.md section 5, for one start month.

They use that nearly every cell is zero: only cells with recorded deaths or with non-zero draws
are touched. test_exam.py holds each one against a plain version on full arrays. `hit` and `y` are
the cells with recorded deaths and their sizes.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import isotonic_regression


class Chances:
    """Stated chances of reaching one level, for all cells, prepared for many realities."""

    def __init__(self, chance: np.ndarray, active: np.ndarray, reach=None):
        """`reach`: for chances from s draws, how many draws reach the level (faster)."""
        self.size, self.chance = len(chance), chance
        if reach is None:
            _, self.group, self.members = np.unique(
                chance, return_inverse=True, return_counts=True
            )
        else:
            many = np.bincount(reach)
            present = many > 0
            self.group, self.members = (np.cumsum(present) - 1)[reach], many[present]
        self.expected = np.array([chance.sum(), chance[active].sum(), chance[~active].sum()])
        self.square = (chance**2).sum()
        self.higher = self.size - np.cumsum(self.members)  # cells with a higher chance

    def ap(self, hit: np.ndarray) -> float:
        """Average precision, exact under ties; 0 is a random order, 1 is perfect.

        Within a group of t tied cells of which h are hits, after a higher cells with b hits, the
        average over all orders is the sum over j = 1..t of h/t (b + 1 + (j - 1) r) / (a + j), with
        r = (h - 1) / (t - 1). Written with harmonic numbers that sum has a closed form.
        """
        n, size = len(hit), self.size
        if n in (0, size):
            return np.nan
        groups, h = np.unique(self.group[hit], return_counts=True)
        groups, h = groups[::-1], h[::-1]
        t, a, b = self.members[groups], self.higher[groups], np.cumsum(h) - h
        r = (h - 1) / np.maximum(t - 1, 1)
        harmonic = _harmonic(size)
        reach = harmonic[a + t] - harmonic[a]
        total = (h / t * (r * t + (b + 1 - r * (1 + a)) * reach)).sum()
        chance = (n - 1) / (size - 1) + harmonic[size] * (size - n) / (size * (size - 1))
        return (total / n - chance) / (1 - chance)

    def brier(self, hit: np.ndarray) -> float:
        return (self.square + (1 - 2 * self.chance[hit]).sum()) / self.size

    def mcb(self, hit: np.ndarray) -> float:
        """The Brier score minus that of the best non-decreasing refit of the chances."""
        groups, found = np.unique(self.group[hit], return_counts=True)
        # a group without events always joins the one below it: only groups with events start one
        start = np.concatenate([[0], groups[groups > 0]])
        hits = np.zeros(len(start))
        hits[len(start) - len(groups) :] = found
        n = np.add.reduceat(self.members, start).astype(float)
        refit = isotonic_regression(hits / n, sample_weight=n)
        best = (hits * (1 - refit) ** 2 + (n - hits) * refit**2).sum() / self.size
        return self.brier(hit) - best


_known: dict[int, np.ndarray] = {}


def _harmonic(n: int) -> np.ndarray:
    """1 + 1/2 + ... + 1/k for every k from 0 to n."""
    if n not in _known:
        _known[n] = np.concatenate([[0.0], np.cumsum(1 / np.arange(1, n + 1))])
    return _known[n]


class Draws:
    """`s` random draws per cell; `cell`, `size` are the non-zero ones, sorted by cell and size."""

    def __init__(self, cell, size, s: int, n_cells: int, active: np.ndarray):
        self.cell, self.size, self.s, self.n, self.active = cell, size, s, n_cells, active
        self.many = np.bincount(cell, minlength=n_cells)
        self.first = np.cumsum(self.many) - self.many
        # place of each draw among the cell's s draws, 1 is the smallest
        self.rank = s - self.many[cell] + np.arange(len(cell)) - self.first[cell] + 1
        self.mean = np.bincount(cell, size, n_cells) / s

    def chances(self, level: float) -> Chances:
        reach = np.bincount(self.cell[self.size >= level], minlength=self.n)
        return Chances(reach / self.s, self.active, reach)

    def crps(self, hit, y, level: float) -> float:
        """Fair CRPS that counts only whether, and how far, `level` is reached; mean over cells.

        Deaths are whole numbers, so reaching `level` is passing `level - 1`: the scale is counted
        from there. At level 1 this is the ordinary CRPS."""
        level = level - 1
        s, over = self.s, np.maximum(self.size - level, 0.0)
        spread = ((2 * self.rank - s - 1) * over).sum() / (s * (s - 1))
        total = over.sum() / s - spread
        above = y > level
        cells, extra = hit[above], y[above] - level
        for c, e in zip(cells, extra):
            x = over[self.first[c] : self.first[c] + self.many[c]]
            total += (np.abs(x - e).sum() - x.sum() + (s - len(x)) * e) / s
        return total / self.n

    def qs99(self, hit, y) -> float:
        """Pinball loss at 0.99 of the quantile np.quantile gives for the s draws."""
        place = 0.99 * (self.s - 1)
        low, part = int(place), place - int(place)
        q = np.zeros(self.n)
        for rank, weight in ((low + 1, 1 - part), (low + 2, part)):
            at = self.rank == rank
            q[self.cell[at]] += weight * self.size[at]
        gap = y - q[hit]
        loss = 0.01 * (q.sum() - q[hit].sum()) + np.where(gap >= 0, 0.99 * gap, -0.01 * gap).sum()
        return loss / self.n


def places(forecast, hit, y, rng) -> np.ndarray:
    """Where each recorded size lies in the forecast's sizes, 0 to 1, random within ties."""
    reach, above = forecast.size_at_least(y, hit), forecast.size_at_least(y + 1, hit)
    return 1 - above - rng.random(len(y)) * (reach - above)


def uneven(place: np.ndarray) -> float:
    """Largest gap between the places and an even spread (Kolmogorov-Smirnov)."""
    x, n = np.sort(place), len(place)
    if not n:
        return np.nan
    return max((np.arange(1, n + 1) / n - x).max(), (x - np.arange(n) / n).max())


class Pairs:
    """All pairs of recorded events of one month with different sizes."""

    def __init__(self, y: np.ndarray):
        i, j = np.triu_indices(len(y), 1)
        differ = y[i] != y[j]
        i, j = i[differ], j[differ]
        self.big, self.small = np.where(y[i] > y[j], i, j), np.where(y[i] > y[j], j, i)
        ratio = np.round(y[self.big] / y[self.small], 9)
        self.ratio, self.group = np.unique(ratio, return_inverse=True)
        self.n = np.bincount(self.group) if len(ratio) else np.array([])

    def resolution(self, score: np.ndarray, target: float = 0.7) -> float:
        """The smallest size ratio at which `target` of the pairs are ordered rightly."""
        if not len(self.ratio):
            return np.inf
        a, b = score[self.big], score[self.small]
        right = np.where(a == b, 0.5, a > b)
        share = np.bincount(self.group, weights=right) / self.n
        reached = np.flatnonzero(isotonic_regression(share, sample_weight=self.n) >= target)
        return float(self.ratio[reached[0]]) if len(reached) else np.inf
