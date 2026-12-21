"""LognormalFamily — the size of an event as a lognormal, read as whole deaths (story #802).

The body answers "how many deaths, given at least one". Whether there is any death is the gate's
(``forecast_composition`` must be a gate; the body never puts probability on 0).

Per cell and kind of violence (decisions on views-hydranet#801; math page
``reports/2026-12-18_forecast_level_check/LOGNORMAL_SIZE_PART_math.md`` on the research branch):

    ln Z ~ Normal(m, s^2)
    a recorded count y >= 1 is the interval  y - 1 < Z <= y
    P(y) = Phi(u(y)) - Phi(u(y - 1)),   u(x) = (ln x - m) / s,   u(0) = -inf
    a draw is Z rounded up, a whole number >= 1
    E[draw] = 1 + sum_{k >= 1} P(Z > k)

The density at ``y`` is not used: fitted to whole numbers it misses the mean by a factor 0.65 to
1.36 on data drawn from a known lognormal, and a cell that is always 1 drives ``s`` to 0 and the
loss to minus infinity (tested 2026-12-21, #801). The interval has neither fault.

**Outputs.** Two numbers per cell: the centre ``m = raw_0`` as it comes, and the spread
``s = softplus(raw_1)``, as in Wang, Liu & Miao (2019). ``m`` may be negative, which the recorded
data need (about half of the events in quiet cells are one death, ``P(y = 1) = Phi(-m / s)``).
ADR-079 Rule 1 holds: taking ``m`` as it comes is the same function as softplus applied to the
positive number ``log(1 + e^m)`` (``log(expm1(softplus(r))) = r``). The centre is not rebuilt
from that positive number, because in float32 the round trip gives infinite gradients far below
zero (code review of #826: at ``raw_0 = -90``).

**Numerics.** Everything is computed in float64 inside the family and returned in the caller's
type. The interval is evaluated on the side of the smaller tail, with a series for narrow
intervals; this form was checked against 80-digit references by an independent reviewer
(math page, section 3). Cells without a death never reach the formula, so their numbers cannot
put NaN into the gradient. Nothing is bounded or clamped. A spread that underflows to 0 gives a
loss that is not finite, and training stops on it (``training_loop``): a model whose spread
collapses is a broken model, not one to be bounded.

**The loss** is the sum of ``-log P(y)`` over cells with a death, divided by the number of all
(weighted) cells: the size term of the one hurdle likelihood (Mullahy 1986), on the same count of
cells as the gate's loss. The recorded count is read back from the log1p target in float64 and
rounded (#764): float32 reads 25 as 24.999998 (#730). The target is first checked by the shared
``to_raw_counts`` (no NaN, no negative count), as for every family.
"""

from __future__ import annotations

import logging
import math

import torch

from views_hydranet.distributions.base import DistributionFamily
from views_hydranet.distributions.nb_core import (
    check_param_target_shape,
    inverse_softplus,
    weighted_nll_mean,
)
from views_hydranet.utils.count_target_bridge import to_raw_counts

logger = logging.getLogger(__name__)

_SQRT2 = math.sqrt(2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
#: Whole terms summed exactly in ``mean``; the rest is an integral with two correction terms.
_MEAN_TERMS = 100


def _log_sf(u: torch.Tensor) -> torch.Tensor:
    """``log P(N > u)`` for a standard normal ``N``, stable in both tails.

    Above 1 through ``erfcx``; elsewhere ``log_ndtr(-u)``, whose argument is then at least -1, the
    region where its value and its gradient are both accurate.
    """
    big = u > 1.0
    u_big = torch.where(big, u, torch.ones_like(u))
    u_rest = torch.where(big, torch.zeros_like(u), u)
    tail = -0.5 * u_big * u_big + torch.log(torch.special.erfcx(u_big / _SQRT2) / 2.0)
    return torch.where(big, tail, torch.special.log_ndtr(-u_rest))


def _log_interval(ua: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """``log[Phi(ua + h) - Phi(ua)]`` for ``h > 0`` (math page, section 3).

    By symmetry the interval is moved to the side of the smaller tail, ``[lo, lo + h]`` with
    ``c = lo + h / 2 >= 0``. Three regimes, each fed only its own cells (the others get harmless
    stand-in values, so no branch that is not taken can put NaN into the gradient):

    * narrow, ``h * max(1, c) < 0.1``: the density at the middle times ``h``, with a series in
      ``h^2``;
    * ``lo >= 1``: through ``erfcx``, which keeps the ratio of the two tails exact;
    * otherwise: the difference of two ``log_sf`` values.
    """
    flip = (ua + 0.5 * h) < 0.0
    lo = torch.where(flip, -(ua + h), ua)
    c = lo + 0.5 * h
    narrow = h * torch.clamp(c, min=1.0) < 0.1
    far = (~narrow) & (lo >= 1.0)
    mid = (~narrow) & (~far)

    hn = torch.where(narrow, h, torch.full_like(h, 0.01))
    cn = torch.where(narrow, c, torch.zeros_like(c))
    c2, h2 = cn * cn, hn * hn
    series = (
        -0.5 * c2
        - _LOG_SQRT_2PI
        + torch.log(hn)
        + torch.log1p(
            h2
            * (
                (c2 - 1.0) / 24.0
                + h2
                * (
                    (c2 * c2 - 6.0 * c2 + 3.0) / 1920.0
                    + h2 * (c2 * c2 * c2 - 15.0 * c2 * c2 + 45.0 * c2 - 15.0) / 322560.0
                )
            )
        )
    )

    lf = torch.where(far, lo, torch.ones_like(lo))
    hf = torch.where(far, h, torch.ones_like(h))
    ratio = torch.log(torch.special.erfcx((lf + hf) / _SQRT2) / torch.special.erfcx(lf / _SQRT2))
    far_value = (
        -0.5 * lf * lf
        + torch.log(torch.special.erfcx(lf / _SQRT2) / 2.0)
        + torch.log(-torch.expm1(-hf * (lf + 0.5 * hf) + ratio))
    )

    lm = torch.where(mid, lo, torch.zeros_like(lo))
    hm = torch.where(mid, h, torch.ones_like(h))
    a, b = _log_sf(lm), _log_sf(lm + hm)
    mid_value = a + torch.log(-torch.expm1(b - a))

    return torch.where(narrow, series, torch.where(far, far_value, mid_value))


class LognormalFamily(DistributionFamily):
    """Per-cell lognormal size, read as whole deaths: params ``[..., 2]`` = ``(m, s)``."""

    @property
    def n_params(self) -> int:
        return 2

    def activate(self, raw: "torch.Tensor") -> "torch.Tensor":
        """``m = raw_0`` as it comes, ``s = softplus(raw_1)``; same shape."""
        if raw.shape[-1] != self.n_params:
            err_msg = (
                f"activate expects {self.n_params} channels in the last dim, got {raw.shape[-1]}."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return torch.stack([raw[..., 0], torch.nn.functional.softplus(raw[..., 1])], dim=-1)

    @staticmethod
    def log_prob_counts(m: torch.Tensor, s: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """``log P(y)`` for whole numbers ``y >= 1``, elementwise; all three of the same shape.

        ``y = 1``: ``log Phi((0 - m) / s) = log_sf(m / s)``. ``y >= 2``: the interval from
        ``u(y - 1)`` of width ``h = log1p(1 / (y - 1)) / s``.
        """
        first = y < 1.5
        ub = (torch.log(y) - m) / s
        one = _log_sf(-torch.where(first, ub, torch.zeros_like(ub)))
        y_rest = torch.where(first, torch.full_like(y, 2.0), y)
        ua = (torch.log(y_rest - 1.0) - m) / s
        h = torch.log1p(1.0 / (y_rest - 1.0)) / s
        more = _log_interval(
            torch.where(first, torch.zeros_like(ua), ua),
            torch.where(first, torch.ones_like(h), h),
        )
        return torch.where(first, one, more)

    def _split(self, params: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        """``(m, s)``."""
        return params[..., 0], params[..., 1]

    def nll(
        self,
        params: "torch.Tensor",
        target: "torch.Tensor",
        *,
        weight: "torch.Tensor | None" = None,
    ) -> "torch.Tensor":
        """Sum of ``-log P(y)`` over the cells with a death, divided by all (weighted) cells.

        ``target`` is log1p of the count. Cells with no death add nothing to the sum and are
        never passed to the formula. With no death anywhere the loss is a zero still connected to
        the graph.
        """
        m, s = self._split(params)
        to_raw_counts(target)  # the shared check: no NaN or inf, no negative count (C-140)
        counts = torch.round(torch.expm1(target.detach().to(torch.float64)))
        check_param_target_shape(counts, m)
        if weight is None:
            w = torch.ones_like(counts)
        else:
            w = torch.broadcast_to(weight.to(counts), counts.shape)
        positive = (counts >= 1.0) & (w != 0)
        if not bool(positive.any()):
            return params.sum() * 0.0
        where = positive.nonzero(as_tuple=True)
        log_p = self.log_prob_counts(
            m[where].to(torch.float64), s[where].to(torch.float64), counts[where]
        )
        per_cell = torch.zeros_like(counts).index_put(where, -log_p)
        return weighted_nll_mean(per_cell, w).to(params.dtype)

    def sample(
        self,
        params: "torch.Tensor",
        k: int,
        generator: "torch.Generator | None" = None,
    ) -> "torch.Tensor":
        """``k`` draws per cell, ``Z`` rounded up -> ``[..., k]``, whole numbers >= 1.

        Drawn in float64 (float32 normal draws stop at about 5.8 standard deviations) on the
        params' device with ``generator``. ``log Z <= 0`` is a draw of exactly 1, so a ``Z`` too
        small for float64 still gives 1, never 0. A ``Z`` too large for the caller's number type
        comes back as ``inf``, and the forecast stops on it (ADR-082); nothing is bounded.
        """
        m, s = self._split(params)
        m = m.detach().to(torch.float64)
        e = torch.randn(
            (*m.shape, k), generator=generator, dtype=torch.float64, device=params.device
        )
        log_z = m.unsqueeze(-1) + s.detach().to(torch.float64).unsqueeze(-1) * e
        draws = torch.where(log_z <= 0.0, torch.ones_like(log_z), torch.ceil(torch.exp(log_z)))
        return draws.to(params.dtype)

    def mean(self, params: "torch.Tensor") -> "torch.Tensor":
        """``E[draw] = 1 + sum_{k >= 1} P(Z > k)``.

        Exact to about 1e-9 relative when ``P(Z > x)`` changes slowly over one whole number beyond
        the 100th (``s`` above about 0.01, or a median below about 100). For a very narrow body
        with a median above 100 the error reaches about 1e-3 relative (code review of #826,
        tracked on #827). The forecast delivers draws; this mean is read by diagnostics and by
        training terms that are off by default (the straight-through surrogate, the structure
        penalty), where an ``inf`` from a body too wide for float64 would make the loss not finite
        and stop training.

        The first 100 terms are summed; the rest by Euler-Maclaurin:
        ``sum_{k > K} S(k) = int_K^inf S(x) dx - S(K)/2 + phi(u_K) / (12 K s)``, with
        ``int_K^inf S = exp(m + s^2/2) Phi((m + s^2 - ln K)/s) - K S(K)``. Computed in float64;
        a distribution too wide for that gives ``inf``, which is its mean in any finite type.
        """
        m, s = self._split(params)
        m, s = m.to(torch.float64), s.to(torch.float64)
        total = torch.ones_like(m)
        for k in range(1, _MEAN_TERMS + 1):
            total = total + torch.exp(_log_sf((math.log(k) - m) / s))
        big_k = float(_MEAN_TERMS)
        u_k = (math.log(big_k) - m) / s
        s_k = torch.exp(_log_sf(u_k))
        integral = (
            torch.exp(m + 0.5 * s * s + torch.special.log_ndtr((m + s * s - math.log(big_k)) / s))
            - big_k * s_k
        )
        density = torch.exp(-0.5 * u_k * u_k - _LOG_SQRT_2PI)
        rest = integral - 0.5 * s_k + density / (12.0 * big_k * s)
        return (total + rest).to(params.dtype)

    def prob_positive(self, params: "torch.Tensor") -> "torch.Tensor":
        """``P(Y > 0) = 1``: the body never says "no death"; the gate does."""
        m, _ = self._split(params)
        return torch.ones_like(m)

    def initial_raw_bias(self, *, priors: "dict[str, float] | None" = None) -> "torch.Tensor":
        """Raw head bias ``[m, inverse_softplus(s)]``; by default ``m = 0``, ``s = 2``.

        One constant for all three kinds of violence: fitted to recorded data the best quiet-cell
        values are ``m`` -0.05 to 0.50 and ``s`` 1.87 to 2.11, and the loss at ``(0, 2)`` is within
        9% of the fitted loss in all three (#801, decision 5).
        """
        priors = priors or {}
        m = float(priors.get("m", 0.0))
        s = float(priors.get("s", 2.0))
        return torch.tensor([m, inverse_softplus(s)], dtype=torch.float32)
