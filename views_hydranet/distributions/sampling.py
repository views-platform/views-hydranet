"""Drawing the value that is fed back as the next month's input, for training and forecast alike.

Three steps, each one function, called in this order by training (``_family_feedback_log1p``)
and by the forecast (``HydraNetInference._draw_month``):

1. ``draw_per_target``: one draw per cell and target from the body's numbers, in deaths.
2. ``apply_gate_to_draws``: the gate applied as ``forecast_composition`` says (ADR-069).
3. ``log1p_of_fed_back_draws``: the step to the network's input, ``log1p`` of deaths. It refuses a
   value that is not a count.

Until 2026-12-21 steps 1 and 2 were written out in both callers and a parity test kept the two
copies equal (views-hydranet#762, story #814). Each caller still chooses its own random stream and
device, and the forecast alone applies the size limit of ADR-082.

Until 2026-12-19 this module also held ``to_cube_samples``, which drew the delivered values a
second time from each month's numbers, after the fed-back draws had been thrown away. A forecast
now delivers the values it fed back (``HydraNetInference._run_pass``, views-hydranet#723), so
there is no second draw and the function is gone.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def draw_per_target(params: torch.Tensor, family, generator) -> torch.Tensor:
    """One draw per cell and target: ``params [B, n_reg * n_params, H, W]`` -> deaths ``[B, n_reg,
    H, W]``.

    The targets are drawn one after the other from ``generator``, in the order of
    ``regression_targets``; that order is part of the random stream.
    """
    npar = family.n_params
    n_reg = params.shape[1] // npar
    return torch.stack(
        [
            family.sample(
                params[:, j * npar : (j + 1) * npar].permute(0, 2, 3, 1), 1, generator
            ).squeeze(-1)
            for j in range(n_reg)
        ],
        dim=1,
    )


def apply_gate_to_draws(
    draws: torch.Tensor, gate: torch.Tensor, composition: str, threshold, generator
) -> torch.Tensor:
    """The gate applied to drawn deaths ``[B, n_reg, H, W]`` as ``composition`` says (ADR-069).

    ``gate`` is the classifier's probability of any death, ``[B, >= n_reg, H, W]``; gate ``j``
    goes with target ``j``. ``self_zeroed`` returns the draws unchanged.
    """
    if composition == "self_zeroed":
        return draws
    from views_hydranet.distributions.composition import compose_samples

    n_reg = draws.shape[1]
    cube = draws.permute(0, 2, 3, 1).unsqueeze(-1)  # [B, H, W, n_reg, 1]
    g = gate[:, :n_reg].permute(0, 2, 3, 1)  # [B, H, W, n_reg]
    return (
        compose_samples(cube, g, composition, threshold, generator).squeeze(-1).permute(0, 3, 1, 2)
    )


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
