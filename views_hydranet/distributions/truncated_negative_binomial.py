"""TruncatedNBFamily — the per-cell ZERO-TRUNCATED negative-binomial body (ADR-067; #258 fix).

The occurrence/magnitude split done right. The ~99.7%-zero conflict grid is modelled by an
EXTERNAL classification gate (occurrence) composed with a positive-count *body* (magnitude). Every
prior body — ``nb``, ``zinb``'s bare core, the mixture — can itself draw a 0, so under
``soft_gate`` the sample path ``Bernoulli(gate) · body`` suppresses activation TWICE (double-zero
that collapses the 36-step rollout: views-hydranet#258). This family removes the body's own zero
mass: it is the NB conditioned on ``Y>0``, so the **gate is the only zero source**.

Per-cell law (Cragg 1971 / Mullahy 1986 zero-truncated NB, same parameterisation as ``NBCore``):
    P(Y=y | Y>0) = NB(y; mu, theta) / (1 - NB(0)),   y = 1, 2, ...   (0 has probability 0)
    E[Y | Y>0]   = mu / (1 - NB(0))                                  (the magnitude the head emits)
    P(Y>0)       = 1  (degenerate — the body NEVER draws 0; occurrence belongs to the gate)

It COMPOSES the shared ``NBCore`` (has-a) and makes no zeros of its own: it is gated exactly
like ``nb`` (``mean`` is E[Y|Y>0], the
*conditional* magnitude, which ``compose_mean`` multiplies by the gate — NOT the full forecast).

Loss: this family's likelihood is defined ONLY on ``y>0``, so ``nll`` sums over the positive
cells, and divides by every supervised cell, as ``nb`` does. That is the size term of the joint
hurdle likelihood, divided by the same number of cells as the gate's mean (#755). The ``y>0``
mask is applied inside the family, so the caller supplies no supervision window.
"""

from __future__ import annotations

import logging

import torch

from views_hydranet.distributions.base import DistributionFamily
from views_hydranet.distributions.nb_core import (
    _MAX_POISSON_RATE,
    NBCore,
    _clamp,
    _refuse_broken_draw,
    _standard_gamma,
    check_param_target_shape,
    inverse_softplus,
    weighted_nll_mean,
)
from views_hydranet.utils.count_target_bridge import to_raw_counts

logger = logging.getLogger(__name__)

_EPS = 1e-6  # shared boundary guard (matches NBCore._EPS): clamps 1-NB(0) away from 0 for log/÷.


class TruncatedNBFamily(DistributionFamily):
    """Per-cell zero-truncated NB body: params ``[..., 2]`` = ``(mu, theta)`` in natural space."""

    # The body produces NO zeros; an EXTERNAL gate (soft_gate) owns occurrence.

    @property
    def n_params(self) -> int:
        return 2

    def activate(self, raw: "torch.Tensor") -> "torch.Tensor":
        """softplus both channels -> strictly-positive ``(mu, theta)``, same shape (as ``nb``)."""
        if raw.shape[-1] != self.n_params:
            raise ValueError(
                f"activate expects {self.n_params} channels in the last dim, got {raw.shape[-1]}."
            )
        return torch.nn.functional.softplus(raw)

    def _split(self, params: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        return params[..., 0], params[..., 1]

    def nll(
        self,
        params: "torch.Tensor",
        target: "torch.Tensor",
        *,
        weight: "torch.Tensor | None" = None,
    ) -> "torch.Tensor":
        """Zero-truncated NB negative log-likelihood: the sum over ``y>0``, divided by all cells.

        ``log P(Y=y | Y>0) = log NB(y) - log(1 - NB(0))``. Zero cells have no truncated
        likelihood, so they add nothing to the numerator; they count in the denominator, as in
        the joint hurdle likelihood ``sum over positives / N`` (Mullahy 1986), which matches the
        gate's mean over the same ``N``. A caller ``weight`` defines the supervised cells
        (``None``: every cell). No positive cells gives a graph-connected ``0``.

        Until #755 the default divided by each window's own count of ``y>0`` cells. That count
        is random and often 0 or 1, so the gradient was biased and noisy, and it made this term
        35x the gate term (``reports/2026-10-15_loss_balance_prereg.md``).

        ⚠️ With ``cls_valid_mask`` configured the gate divides by land cells while this divides by
        the full grid (``weight=None``), so the two terms are then off by the land fraction. Pass
        the same valid mask as ``weight`` if that matters (found by /code-review on PR #398).
        """
        mu, theta = self._split(params)
        counts = to_raw_counts(target)
        check_param_target_shape(counts, mu)
        positive = counts > 0
        log_py = NBCore.log_prob(mu, theta, counts)
        # log(1 - NB(0)) via the C-212-stable log_prob_zero and -expm1 (avoids the small-mu
        # cancellation of 1 - (theta/(theta+mu))**theta, C-201); clamp_min guards log(0).
        p_pos = (-torch.expm1(NBCore.log_prob_zero(mu, theta))).clamp_min(_EPS)
        nll_per_cell = -(log_py - torch.log(p_pos))
        # Restrict to y>0: torch.where keeps zero cells OUT of the backward graph (their term is
        # never differentiated). The denominator is the supervised cells, zero cells included.
        nll_per_cell = torch.where(positive, nll_per_cell, torch.zeros_like(nll_per_cell))
        return weighted_nll_mean(nll_per_cell, weight)

    def sample(
        self,
        params: "torch.Tensor",
        k: int,
        generator: "torch.Generator | None" = None,
    ) -> "torch.Tensor":
        """Draw ``k`` counts per cell exactly from ``NB(mu, theta) | Y>0``: ``[..., k]``, all >= 1.

        Exact, with no rejection and no floor (#441). Write ``beta = theta/mu``. The NB is a
        Poisson(lambda) with lambda ~ Gamma(theta, rate beta); conditioning on Y > 0 weights that
        Gamma density by ``1 - exp(-lambda) = integral_0^1 lambda exp(-lambda s) ds``. So:

        1. ``s`` on [0, 1] has density proportional to ``(beta + s)^-(theta+1)``, drawn by its
           closed-form inverse CDF ``beta + s = beta * exp(-log1p(-U (1 - q)) / theta)``, with
           ``1 - q = -expm1(-theta * log1p(1/beta))``. As theta -> 0 this tends to
           ``beta * (1 + 1/beta)^U``, so the formula stays finite at the smallest theta.
        2. Given s, lambda ~ Gamma(theta + 1, rate beta + s).
        3. Given lambda, Y is zero-truncated Poisson(lambda), drawn from a Poisson process on
           [0, 1]: the first event at ``T = -log1p(V expm1(-lambda)) / lambda``, then
           ``Y = 1 + Poisson(lambda (1 - T))``.

        Checked against the exact pmf ``NB(y)/(1 - NB(0))`` by simulation (#441, 2026-12-22) and
        by ``tests/distributions/test_truncated_negative_binomial.py``. Computed in float64; the
        draws come back in the dtype of ``params``. Deterministic under ``generator``. A Poisson
        rate that is not finite or above ``_MAX_POISSON_RATE`` stops the run (ADR-082), as in
        ``NBCore.sample``.
        """
        # A draw is not reparameterised, so no gradient flows through it; no_grad keeps the
        # float64 intermediates out of the autograd graph when training feeds a draw back.
        with torch.no_grad():
            mu, theta = _clamp(*self._split(params))
            mu, theta = torch.broadcast_tensors(mu, theta)
            shape = (*mu.shape, k)
            th = theta.double()
            beta = th / mu.double()
            one_minus_q = -torch.expm1(-th * torch.log1p(1.0 / beta))  # per cell, then k draws
            u = torch.rand(shape, generator=generator, dtype=torch.float64, device=mu.device)
            rate = beta.unsqueeze(-1) * torch.exp(
                -torch.log1p(-u * one_minus_q.unsqueeze(-1)) / th.unsqueeze(-1)
            )  # beta + s
            conc = (th + 1.0).unsqueeze(-1).expand(shape).contiguous()
            lam = _standard_gamma(conc, generator) / rate
            v = torch.rand(shape, generator=generator, dtype=torch.float64, device=mu.device)
            first_event = -torch.log1p(v * torch.expm1(-lam)) / lam
            # 1 - first_event >= 0 exactly; float64 rounding can leave about -1e-16 * lam, which
            # is rounding, not a value (the same reasoning as `clamp_min(0.0)` in NBCore.sample).
            rest = (lam * (1.0 - first_event)).clamp_min(0.0)
            drawable = torch.isfinite(rest) & (rest <= _MAX_POISSON_RATE)
            if not bool(drawable.all()):
                _refuse_broken_draw(
                    f"{int((~drawable).sum())} of {rest.numel()} Poisson rates of the "
                    f"zero-truncated draw are not finite or are above {_MAX_POISSON_RATE:.0f}",
                    mu,
                    theta,
                )
            return (1.0 + torch.poisson(rest, generator=generator)).to(params.dtype)

    def mean(self, params: "torch.Tensor") -> "torch.Tensor":
        """Per-cell conditional magnitude ``E[Y | Y>0] = mu / (1 - NB(0))``.

        This is the CONDITIONAL mean (body-only); ``compose_mean`` multiplies it by the gate to
        form the forecast (occurrence × magnitude). As ``mu -> 0`` the ratio -> 1 (the ``_EPS``
        clamp guards the 0/0 limit); ``1 - NB(0)`` via the stable ``-expm1(log_prob_zero)``."""
        mu, theta = self._split(params)
        p_pos = (-torch.expm1(NBCore.log_prob_zero(mu, theta))).clamp_min(_EPS)
        return mu / p_pos

    def prob_positive(self, params: "torch.Tensor") -> "torch.Tensor":
        """Per-cell ``P(Y>0) = 1`` — the body is structurally positive (the gate owns occurrence).

        Degenerate by construction: a zero-truncated law never emits 0. Returned as ``ones_like``
        so gate-metric scoring (C-201) sees the body's true (unit) positive probability."""
        mu, _theta = self._split(params)
        return torch.ones_like(mu)

    def initial_raw_bias(self, *, priors: "dict[str, float] | None" = None) -> "torch.Tensor":
        """Raw-space head bias ``[mu, theta]`` for informed init (C-199 / C-203) — same recipe as
        ``nb``: ``softplus(bias_theta) ~= priors['theta']`` (default 1.0) keeps the theta gradient
        live from step 0; ``mu`` starts at a small positive mean."""
        priors = priors or {}
        mu_bias = inverse_softplus(0.5)  # softplus(bias) = 0.5 -> a small positive starting mean
        theta_bias = inverse_softplus(float(priors.get("theta", 1.0)))
        return torch.tensor([mu_bias, theta_bias], dtype=torch.float32)
