# ADR-085: The squared-error body has no activation

**Status:** Accepted 2026-12-31. Implemented in views-hydranet#865, together with ADR-084.
**Deciders:** the owner of this repository.
**Amends:** ADR-079 Rule 1 (softplus on every output of the body), ADR-081 (the `body` vocabulary).
**Builds on:** ADR-082 (nothing is bounded), ADR-084 (fixed averages replace batch normalisation).

## Context

`mse_softplus_point` estimated log(1 + deaths) with a softplus on the head's output. Far below zero a softplus is flat: the output is 0 and so is the gradient. A head that gets there never comes back, and the model forecasts no deaths anywhere.

Batch normalisation hid this. Without it such a head died in two experiments:

| network | normalisation | with the softplus | without it, nothing else changed |
|---|---|---|---|
| the U-Net alone, 300 steps, one run each | fixed averages | dead | trained |
| HydraNet, 300 lessons (#863) | none | dead (one seed) | trained (two seeds) |

The experiment that ADR-084 rests on used a squared-error body without the softplus. Fixed averages and this body were tested as a pair.

## Decision

1. The squared-error body is `mse_identity_point`: the loss and the forecast both use the head's raw output. Its heads' biases start at log(1.5), the logarithm of 1 plus half a death.
2. `mse_softplus_point` is removed, not kept beside it. A config or a saved model that names it is refused, and the message says why, what replaces it, and that version 0.3.1 is the last that loads it. The weights of the two fit each other, so loading one as the other would give wrong numbers without an error.
3. The other bodies keep their activations. A ranking loss reads the raw output, so its softplus cannot stop it from learning. The count bodies need positive numbers.

## Consequences

- **An estimate can be below zero, and such a cell is then forecast as less than no deaths:** between -1 and 0 after the logarithm is undone. Nothing is bounded or set to 0. How often it happens in a real forecast has not been measured. A reader of the forecast must expect it.
- A squared error on the logarithm estimates the average logarithm, not the average number of deaths. That holds with or without the softplus.
- Models saved with `mse_softplus_point`, and older ones whose record names no loss for a point head, need version 0.3.1 or a new training run.
- The ten configs in views-models that name `mse_softplus_point` change that line when they move to this version.
- A softplus on the mean of a count body can die in the same way (ADR-079, C-313). It was not seen to do so with fixed averages: one run of the negative binomial with the U-Net alone. It is to be watched in the first full run.
