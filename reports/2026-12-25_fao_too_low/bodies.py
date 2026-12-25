"""The two count bodies of the FAO models, as distributions of the size given that there are deaths.

Pure functions over arrays. A body X can itself be 0. Everything a forecast needs from it here:
  reach(k)      P(X >= k)
  mean()        E[X]
  given(k)      P(X >= k | X > 0)
  cond_mean()   E[X | X > 0] = mean / reach(1)
  scaled(c)     the same body with every component mean multiplied by exp(c), shapes untouched
  sizes(u, v)   a size given X > 0, from uniforms u (and v, used by the mixture to pick the component)
`anchor(body, m)` finds c so that scaled(c).cond_mean() = m.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betainc, expit
from scipy.stats import nbinom


# views_hydranet never uses a mean or a shape below this: both are raised to it when a body is drawn
# and when it is scored (`nb_core._clamp`, v0.3.1). `NB.as_drawn` builds a body from saved values that
# way. A body rescaled here (`scaled`, `anchor`) is not floored again: it is no longer the package's.
LOG_FLOOR = np.log(1e-6)


def _log_positive(log_mu, log_theta):
    """log P(X > 0) of a negative binomial, exact also when that chance is tiny."""
    theta = np.exp(log_theta)
    return np.log(-np.expm1(-theta * np.log1p(np.exp(log_mu - log_theta))))


class NB:
    """Negative binomial with mean exp(log_mu) and shape exp(log_theta)."""

    def __init__(self, log_mu, log_theta):
        self.log_mu = np.asarray(log_mu, np.float64)
        self.log_theta = np.asarray(log_theta, np.float64)

    @classmethod
    def as_drawn(cls, log_mu, log_theta):
        """The body the package draws from when the network said these values: both floored."""
        return cls(
            np.maximum(np.asarray(log_mu, np.float64), LOG_FLOOR),
            np.maximum(np.asarray(log_theta, np.float64), LOG_FLOOR),
        )

    def reach(self, k):
        """`k` is one level, or one level per cell."""
        k = np.asarray(k, np.float64)
        if (k < 1).any():
            raise ValueError("a level is a number of deaths from 1 up")
        any_deaths = np.exp(_log_positive(self.log_mu, self.log_theta))
        if (k <= 1).all():
            return any_deaths
        mu, theta = np.exp(self.log_mu), np.exp(self.log_theta)
        return np.where(
            k <= 1, any_deaths, betainc(np.ceil(np.maximum(k, 1)), theta, mu / (mu + theta))
        )

    def mean(self):
        return np.exp(self.log_mu)

    def slope(self):
        """d P(X > 0) / dc at scaled(c), c = 0."""
        mu, theta = np.exp(self.log_mu), np.exp(self.log_theta)
        return theta * np.exp(-theta * np.log1p(mu / theta)) * mu / (theta + mu)

    def given(self, k):
        return np.where(np.asarray(k) <= 1, 1.0, self.reach(k) / self.reach(1))

    def cond_mean(self):
        return np.exp(self.log_mu - _log_positive(self.log_mu, self.log_theta))

    def scaled(self, c):
        return NB(self.log_mu + c, self.log_theta)

    def take(self, index):
        return NB(self.log_mu[index], self.log_theta[index])

    def sizes(self, u, v=None):
        mu, theta = np.exp(self.log_mu), np.exp(self.log_theta)
        size = nbinom.isf(u * self.reach(1), theta, theta / (theta + mu))
        return np.maximum(size, 1)  # u at its very end is size 1; rounding may say 0


class Mixture:
    """w * NB(mu1, theta1) + (1 - w) * NB(mu2, theta2), as views_hydranet's `mixture_nb`."""

    def __init__(self, logit_w, first: NB, second: NB):
        self.logit_w, self.first, self.second = np.asarray(logit_w, np.float64), first, second
        self.w = expit(self.logit_w)

    def reach(self, k):
        return self.w * self.first.reach(k) + (1 - self.w) * self.second.reach(k)

    def mean(self):
        return self.w * self.first.mean() + (1 - self.w) * self.second.mean()

    def slope(self):
        return self.w * self.first.slope() + (1 - self.w) * self.second.slope()

    def given(self, k):
        return np.where(np.asarray(k) <= 1, 1.0, self.reach(k) / self.reach(1))

    def cond_mean(self):
        return self.mean() / self.reach(1)

    def scaled(self, c):
        return Mixture(self.logit_w, self.first.scaled(c), self.second.scaled(c))

    def take(self, index):
        return Mixture(self.logit_w[index], self.first.take(index), self.second.take(index))

    def sizes(self, u, v):
        """Given X > 0 the component is the first with chance w q1 / (w q1 + (1 - w) q2)."""
        one = self.w * self.first.reach(1)
        first = v * (one + (1 - self.w) * self.second.reach(1)) < one
        return np.where(first, self.first.sizes(u), self.second.sizes(u))


def anchor(body, m, rounds: int = 40):
    """c, for every cell, such that body.scaled(c).cond_mean() = m. Needs m > 1.

    The size given deaths is at least 1, and its mean rises from 1 (c far below 0) without bound;
    it is never below the body's plain mean, so c is at most log(m / mean). Newton steps on the log
    of that mean, kept inside the interval known to hold the answer; a step that leaves it is
    replaced by the middle."""
    m = np.asarray(m, np.float64)
    if (m <= 1).any():
        raise ValueError("a mean size given deaths must be above 1")
    hi = np.log(m) - np.log(body.mean())
    lo = np.minimum(hi, 0.0) - 60.0
    c = (lo + hi) / 2
    for _ in range(rounds):
        now = body.scaled(c)
        some = now.reach(1)
        f = np.log(now.mean()) - np.log(some) - np.log(m)  # log of (mean given deaths / wanted)
        lo, hi = np.where(f > 0, lo, c), np.where(f > 0, c, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = c - f / (1 - now.slope() / some)
        c = np.where((step > lo) & (step < hi), step, (lo + hi) / 2)
    return c


class Anchored:
    """Sizes given deaths whose mean is `wanted`: the body rescaled where wanted > 1, else size 1."""

    def __init__(self, body, wanted):
        self.one = np.asarray(wanted) <= 1
        self.body = body.scaled(anchor(body, np.where(self.one, 2.0, wanted)))

    def given(self, k):
        return np.where(self.one, (np.asarray(k) <= 1).astype(float), self.body.given(k))

    def cond_mean(self):
        return np.where(self.one, 1.0, self.body.cond_mean())

    def sizes(self, u, v):
        return np.where(self.one, 1.0, self.body.sizes(u, v))
