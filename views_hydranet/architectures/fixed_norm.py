"""The normalisation layer of every HydraNet architecture (ADR-084).

Training feeds the network one window and one month per call. ``nn.BatchNorm2d`` in training mode
normalises each call with the average and spread of that one window-month, so a size common to the
window never reaches the body, and forecasting, which uses saved averages, computes something the
network was not trained with (#863). This layer computes with saved numbers in every mode.

It is deliberately NOT a subclass of torch's ``_BatchNorm``: training calls ``model.train()`` on
every window, which would switch such a layer back to the window's own statistics.
"""

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

#: Added to a variance before the square root, so that a channel that is constant cannot give a
#: spread of 0 and a division by it. It is ``nn.BatchNorm2d``'s own ``eps``, used as it uses it.
NORMALISATION_EPS = 1e-5


class FixedNorm2d(nn.Module):
    """``(x - mean) / spread * weight + bias`` per channel, for ``x`` of ``[B, C, H, W]``.

    ``mean`` and ``spread`` are buffers: saved with the model, never trained, never changed by a
    forward pass. A new layer has mean 0 and spread 1; training measures them once, before the
    first lesson (``views_hydranet.train.fixed_normalisation``). ``weight`` and ``bias`` are
    parameters and start at 1 and 0. Constructing the layer draws nothing at random.
    """

    def __init__(self, num_features: int):
        super().__init__()
        self.num_features = num_features
        self.register_buffer("mean", torch.zeros(num_features))
        self.register_buffer("spread", torch.ones(num_features))
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = (1, -1, 1, 1)
        normalised = (x - self.mean.view(shape)) / self.spread.view(shape)
        return normalised * self.weight.view(shape) + self.bias.view(shape)

    def set_numbers(self, mean: torch.Tensor, variance: torch.Tensor) -> None:
        """Take ``mean`` and the spread of ``variance``, per channel. Raises on a number that is
        not finite: nothing is bounded or replaced."""
        spread = torch.sqrt(variance + NORMALISATION_EPS)
        if not bool(torch.isfinite(mean).all() and torch.isfinite(spread).all()):
            err_msg = "The measured average or spread of a normalisation layer is not finite."
            logger.error(err_msg)
            raise ValueError(err_msg)
        self.mean.copy_(mean)
        self.spread.copy_(spread)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """A model saved before ADR-084 holds ``nn.BatchNorm2d``'s statistics. In forecasting
        that layer computed ``(x - running_mean) / sqrt(running_var + eps)``, which is this
        layer with these numbers, so such a model forecasts as it did."""
        old_mean, old_variance = f"{prefix}running_mean", f"{prefix}running_var"
        if old_mean in state_dict and old_variance in state_dict:
            state_dict[f"{prefix}mean"] = state_dict.pop(old_mean)
            state_dict[f"{prefix}spread"] = torch.sqrt(
                state_dict.pop(old_variance) + NORMALISATION_EPS
            )
            state_dict.pop(f"{prefix}num_batches_tracked", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def extra_repr(self) -> str:
        return f"{self.num_features}"
