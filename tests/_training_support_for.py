"""Largest training values for tests that build an ``InferenceOrchestrator`` by hand (ADR-082).

Such a test is about something else: frames, horizons, the finite check. It still has to state
largest training values, because the orchestrator refuses to be built without them for a body
that estimates its target. The values here are so large that the rule of ADR-082 cannot fire:
with any factor of 1 or more the limit lies at or above the largest number float32 can hold.

A test of the rule itself states its own values instead
(``tests/test_forecast_refuses_beyond_training_support.py``).
"""

from __future__ import annotations

import numpy as np

from views_hydranet.body.vocabulary import body_name


def never_refusing(config: dict) -> dict[str, float] | None:
    """-> the ``largest_training_values`` to pass for ``config``; ``None`` for a ranking body."""
    if not body_name(config).output_estimates_target:
        return None
    return {target: float(np.finfo(np.float32).max) for target in config["regression_targets"]}
