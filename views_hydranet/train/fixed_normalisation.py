"""Measure the numbers the normalisation layers compute with, once, before the first lesson
(ADR-084).

This module knows the network and nothing about windows, lessons or losses: the caller hands it a
function that runs the measuring windows through the network.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn

from views_hydranet.architectures.fixed_norm import NORMALISATION_EPS, FixedNorm2d

logger = logging.getLogger(__name__)


class _ChannelSums:
    """Count, sum and sum of squares per channel, in float64, over every call it hears."""

    def __init__(self) -> None:
        self.calls = 0
        self.count = 0
        self.total: torch.Tensor | float = 0.0
        self.total_sq: torch.Tensor | float = 0.0

    def hear(self, _module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        """A forward pre-hook: reads a layer's input and changes nothing."""
        x = inputs[0].detach().double()
        self.calls += 1
        self.count += x.numel() // x.shape[1]
        self.total = self.total + x.sum(dim=(0, 2, 3))
        self.total_sq = self.total_sq + (x * x).sum(dim=(0, 2, 3))

    def mean_and_variance(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.total / self.count
        return mean, self.total_sq / self.count - mean * mean


def _stop(err_msg: str) -> None:
    logger.error(err_msg)
    raise RuntimeError(err_msg)


def measure_normalisation(
    model: nn.Module, stages: Sequence[Sequence[str]], run_windows: Callable[[], None]
) -> dict:
    """Give every ``FixedNorm2d`` of ``model`` the average and spread of its own input, per
    channel, over all cells and months of the measuring windows.

    ``stages`` names the layers in the order a forward pass reaches them, grouped so that no layer
    of a group feeds another of the same group (``model.NORMALISATION_STAGES``). ``run_windows``
    runs the same windows on every call, without a gradient. It is called once per stage: a stage
    is measured with every stage before it already fixed, so what a layer is measured on is what
    it receives when the first lesson starts.

    Returns the record that is saved with the model. Raises ``RuntimeError`` if the stages are not
    exactly the model's layers, if a layer was not reached, or if a number is not finite: nothing
    is bounded or replaced.
    """
    layers = {name: m for name, m in model.named_modules() if isinstance(m, FixedNorm2d)}
    named = [name for stage in stages for name in stage]
    if sorted(named) != sorted(layers):
        _stop(
            "The layers to measure are not the model's normalisation layers. "
            f"To measure: {sorted(named)}; in the model: {sorted(layers)}."
        )
    record: dict = {"passes": len(stages), "layers": {}}
    for stage in stages:
        sums = {name: _ChannelSums() for name in stage}
        hooks = [layers[name].register_forward_pre_hook(sums[name].hear) for name in stage]
        try:
            run_windows()
        finally:
            for hook in hooks:
                hook.remove()
        for name in stage:
            if sums[name].count == 0:
                _stop(f"No measuring window reached the normalisation layer {name}.")
            mean, variance = sums[name].mean_and_variance()
            try:
                layers[name].set_numbers(mean, variance)
            except ValueError as exc:
                _stop(f"Measuring the normalisation layer {name}: {exc}")
            spread = layers[name].spread
            record["window_months"] = sums[name].calls
            record["layers"][name] = {
                "smallest_spread": float(spread.min()),
                "largest_spread": float(spread.max()),
                # The added constant is the larger part of these channels' spread: they were
                # constant, or nearly, on the measuring windows.
                "channels_at_floor": int((variance < NORMALISATION_EPS).sum()),
            }
    return record
