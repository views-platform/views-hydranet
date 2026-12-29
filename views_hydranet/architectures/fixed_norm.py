"""A normalisation layer that computes with saved numbers, whatever the mode (issue #863).

One experiment asks whether batch normalisation keeps the body from the size of the largest
cells. Training feeds one window and one month per call, so ``nn.BatchNorm2d`` in training mode
normalises with the average and spread of that one window-month, and a factor common to the
window never reaches the body. This layer takes the place of ``nn.BatchNorm2d`` under
``normalisation='fixed'`` and ``normalisation='none'``.

It is deliberately NOT a subclass of torch's ``_BatchNorm``:

* the training code calls ``model.train()`` on every window, and a ``_BatchNorm`` in training
  mode normalises with the window's own statistics again;
* the recalibration after training resets every ``_BatchNorm`` and recomputes its statistics.

This layer has no mode. ``mean`` and ``spread`` are buffers: saved with the model, never trained,
and never changed by a forward pass. ``weight`` and ``bias`` are parameters, as in
``nn.BatchNorm2d``, and start at 1 and 0. Constructing it draws nothing from a random generator,
as constructing ``nn.BatchNorm2d`` draws nothing, so every other weight starts as it did.
"""

import torch
import torch.nn as nn


class FixedNorm2d(nn.Module):
    """``(x - mean) / spread * weight + bias`` per channel, for ``x`` of ``[B, C, H, W]``.

    A new layer has mean 0 and spread 1: a learned scale and shift only, which is
    ``normalisation='none'``. Under ``normalisation='fixed'`` training measures ``mean`` and
    ``spread`` once, before the first lesson (``training_engine._measure_fixed_normalisation``).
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

    def extra_repr(self) -> str:
        return f"{self.num_features}"
