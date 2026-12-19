"""The step from a drawn value to the next month's input.

A distribution draws in the target's own units (deaths). The network reads ``log1p`` of deaths.
``log1p_of_fed_back_draws`` is that one step, for the forecast and for training alike, and it
refuses a value that is not a count.

Until 2026-12-19 this module also held ``to_cube_samples``, which drew the delivered values a
second time from each month's numbers, after the fed-back draws had been thrown away. A forecast
now delivers the values it fed back (``HydraNetInference._run_pass``, views-hydranet#723), so
there is no second draw and the function is gone.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def log1p_of_fed_back_draws(draws: torch.Tensor, *, context: str = "") -> torch.Tensor:
    """Count-space draws ``[B, n_reg, H, W]`` -> the log1p values fed back as the next input.

    A draw of deaths is finite and never negative. One that is not means the model is broken
    there, and the run stops (ADR-082, views-hydranet#769). Until 2026-12-18 this step was
    ``log1p(draws.clamp(min=0.0))``, which fed such a draw back as "no deaths".

    ``context`` says where the draw was made (training or forecast, and which step); it goes into
    the message and nowhere else.
    """
    healthy = torch.isfinite(draws) & (draws >= 0)
    if not bool(healthy.all()):
        b, j, r, c = (~healthy).nonzero()[0].tolist()
        err_msg = (
            f"A value about to be fed back is not a count: {int((~healthy).sum())} of "
            f"{draws.numel()} draws are negative or not finite. First one: "
            f"{draws[b, j, r, c].item()!r} at target {j}, row {r}, column {c} of the grid "
            f"(batch {b}). Where: {context or 'not stated'}. Nothing is bounded or replaced "
            "(ADR-082, views-hydranet#769)."
        )
        logger.error(err_msg)
        raise RuntimeError(err_msg)
    return torch.log1p(draws)
