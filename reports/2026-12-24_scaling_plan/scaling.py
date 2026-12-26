"""Shift and stretch for a gate or a body, with a strength taken from the data (PLAN.md 2, 3, 10).

Pure functions over arrays. A coefficient vector of zeros always means "no change".
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln
from scipy.stats import nbinom

PRIOR_SD = 1.0
MIN_ORIGINS, MIN_EVENTS = 3, 50


def scaled_gate(logit: np.ndarray, coef: np.ndarray, centre: float) -> np.ndarray:
    """The chance of deaths: logit + shift + stretch * (logit - centre)."""
    return expit(logit + coef[0] + coef[1] * (logit - centre))


def scaled_body(log_mu, log_theta, coef: np.ndarray, centre: float):
    """mu and theta after the scaling: shift, stretch and spread."""
    return np.exp(log_mu + coef[0] + coef[1] * (log_mu - centre)), np.exp(log_theta + coef[2])


def log_positive(mu, theta):
    """log P(Y > 0) of a negative binomial, exact also when that chance is tiny."""
    return np.log(-np.expm1(-theta * np.log1p(mu / theta)))


def log_size(y, mu, theta):
    """log P(Y = y | Y > 0) of a negative binomial."""
    nb = gammaln(y + theta) - gammaln(theta) - gammaln(y + 1)
    nb = nb - theta * np.log1p(mu / theta) + y * (np.log(mu) - np.log(theta + mu))
    return nb - log_positive(mu, theta)


def sizes_at(u: np.ndarray, mu, theta) -> np.ndarray:
    """The size at which a uniform `u` falls in the negative binomial given that it is above 0.
    Random `u` gives random sizes; with the same `u`, two arms differ only by their fit."""
    size = nbinom.isf(u * np.exp(log_positive(mu, theta)), theta, theta / (theta + mu))
    return np.maximum(size, 1)  # u at its very end is size 1; rounding may say 0


def _clustered(scores: np.ndarray, origin: np.ndarray, bread: np.ndarray) -> np.ndarray:
    """Covariance of the estimate when cells of one forecast origin are not independent."""
    _, group = np.unique(origin, return_inverse=True)
    g = group.max() + 1
    total = np.column_stack([np.bincount(group, s, g) for s in scores.T])
    return bread @ (total.T @ total) @ bread * g / (g - 1)


def _no_gaps(*arrays: np.ndarray) -> None:
    """A fit on a missing value (NaN) returns nonsense, or "no change", without saying so."""
    if any(np.isnan(a).any() for a in arrays):
        raise ValueError("a value is missing (NaN)")


def _enough(event_origins: np.ndarray) -> bool:
    return len(np.unique(event_origins)) >= MIN_ORIGINS and len(event_origins) >= MIN_EVENTS


def fit_gate(logit, event, origin, centre: float):
    """(coefficients, covariance) for one month, or None with too little to go on."""
    event = np.asarray(event, float)
    _no_gaps(logit, event)
    if not _enough(origin[event > 0]):
        return None
    x, b = np.column_stack([np.ones(len(logit)), logit - centre]), np.zeros(2)
    for _ in range(50):
        p = expit(logit + x @ b)
        bread = np.linalg.inv((x * (p * (1 - p))[:, None]).T @ x)
        step = bread @ (x.T @ (event - p))
        b = b + step
        if np.abs(step).max() < 1e-8:
            return b, _clustered(x * (event - p)[:, None], origin, bread)
    raise RuntimeError("the gate fit did not converge")


def fit_body(y, log_mu, log_theta, origin, centre: float):
    """The same for the body. `y` > 0, one per cell; `log_mu` and `log_theta` are [draw, cell].

    Each coefficient has a prior around "no change" (standard deviation PRIOR_SD). It matters only
    where the sizes say nothing: for very uneven sizes, mu and theta can fall together without
    end while the distribution stays the same.
    """
    _no_gaps(y, log_mu, log_theta)
    if not _enough(origin):
        return None

    def each(b):
        like = log_size(y, *scaled_body(log_mu, log_theta, b, centre))
        top = like.max(axis=0)
        return top + np.log(np.exp(like - top).mean(axis=0))

    def slopes(b, h=1e-4):
        return np.column_stack([(each(b + e) - each(b - e)) / (2 * h) for e in h * np.eye(3)])

    n, weight = len(y), 1 / PRIOR_SD**2
    best = minimize(
        lambda b: -each(b).mean() + weight * (b @ b) / (2 * n),
        np.zeros(3),
        jac=lambda b: -slopes(b).mean(axis=0) + weight * b / n,
        method="BFGS",
        options={"gtol": 1e-5},
    )
    if not np.abs(best.jac).max() <= 1e-3:  # written so that NaN also stops here
        raise RuntimeError(f"the body fit did not converge: {best.message}")
    h = 1e-3
    bend = np.column_stack(
        [(slopes(best.x + e).sum(0) - slopes(best.x - e).sum(0)) / (2 * h) for e in h * np.eye(3)]
    )
    return best.x, _clustered(
        slopes(best.x), origin, np.linalg.inv(weight * np.eye(3) - (bend + bend.T) / 2)
    )


def pool(fits: list) -> np.ndarray:
    """Partial pooling over the months of one part, one coefficient at a time.

    Each month is pulled towards the part's average by as much as its noise says, and the average
    towards "no change". A month without a fit gets the average; a part without any, no change.
    """
    have = [i for i, f in enumerate(fits) if f is not None]
    size = next((len(fits[i][0]) for i in have), 0)
    out = np.zeros((len(fits), size))
    for j in range(size):
        b = np.array([fits[i][0][j] for i in have])
        v = np.array([fits[i][1][j, j] for i in have])
        between = max(0.0, b.var(ddof=1) - v.mean()) if len(have) > 1 else 0.0
        w = 1 / (between + v)
        average = (w * b).sum() / (w.sum() + 1 / PRIOR_SD**2)
        out[:, j] = average
        out[have, j] = average + between / (between + v) * (b - average)
    return out
