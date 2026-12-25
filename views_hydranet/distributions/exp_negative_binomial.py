"""ExpNegativeBinomialFamily — the negative binomial with mean = exp(raw) (issue #860).

One experiment arm. It differs from ``NegativeBinomialFamily`` in two places and nowhere else:
the mean is ``exp(raw_0)`` instead of ``softplus(raw_0)``, and the starting bias of ``raw_0`` is
``log(0.5)`` so the starting mean is 0.5 as before. Shape, loss, draws, mean and chance of any
deaths are inherited.

Why: the network reads ``log1p(counts)``. With ``softplus`` the mean is close to linear in the raw
output, so a mean of 2,000 needs a raw output of 2,000, and the derivative of the negative binomial
log-likelihood in the raw output is ``(1 - exp(-mu)) / mu`` of what it is here. Measured on two
trained models, the softplus body's mean grows with the logarithm of last month's deaths
(``reports/2026-12-25_fao_too_low/LOG_LINK.md`` on branch ``research/baseline-scorecard``).

No upper limit is applied to the mean (project rule: no clamp as a fix). ``exp`` of a raw value
above about 88.7 is ``inf`` in float32. That gives a loss that is not finite, on which training
stops, and a Poisson rate that the sampler refuses (ADR-082).
"""

from __future__ import annotations

import logging
import math

import torch

from views_hydranet.distributions.nb_core import inverse_softplus
from views_hydranet.distributions.negative_binomial import NegativeBinomialFamily

logger = logging.getLogger(__name__)


class ExpNegativeBinomialFamily(NegativeBinomialFamily):
    """Per-cell NB: params ``[..., 2]`` = ``(mu, theta)`` with ``mu = exp(raw_0)``."""

    def activate(self, raw: "torch.Tensor") -> "torch.Tensor":
        """``mu = exp(raw_0)``, ``theta = softplus(raw_1)``; same shape."""
        if raw.shape[-1] != self.n_params:
            err_msg = (
                f"activate expects {self.n_params} channels in the last dim, got {raw.shape[-1]}."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return torch.stack(
            [torch.exp(raw[..., 0]), torch.nn.functional.softplus(raw[..., 1])], dim=-1
        )

    def initial_raw_bias(self, *, priors: "dict[str, float] | None" = None) -> "torch.Tensor":
        """Raw-space head bias ``[mu, theta]``: a starting mean of 0.5 and ``priors["theta"]``
        (default 1.0), the same starting values as ``NegativeBinomialFamily``."""
        priors = priors or {}
        theta_bias = inverse_softplus(float(priors.get("theta", 1.0)))
        return torch.tensor([math.log(0.5), theta_bias], dtype=torch.float32)
