# ADR-083: A lognormal body for the size of an event, read as whole deaths

**Status:** Accepted 2026-12-21. Implemented in story #802 (epic #800).
**Deciders:** Simon Polichinel von der Maase. Decisions and their grounds: views-hydranet#801.
**Builds on:** ADR-067 (distribution families), ADR-069 (composition with the gate), ADR-070 (a distribution body feeds back a draw), ADR-079 (definition of a body), ADR-081 (the `body` vocabulary), ADR-082 (the size limit).

## Context

In the largest cells the negative binomial bodies return about a tenth of the recorded deaths (#722). The idea to test is a different distribution for "how many deaths, given at least one", with the gate still saying whether there is any. Two lognormal forms were worked out (math page `reports/2026-12-18_forecast_level_check/LOGNORMAL_SIZE_PART_math.md`, three independent reviews). The owner chose the form that is not truncated on 2026-12-21 and dropped the one cut at 1 (#803).

## Decision

One new `body` value, `nll_softplus_lognormal`, distribution family `lognormal`:

- `ln Z ~ Normal(m, s^2)` per cell and kind of violence. A recorded count `y >= 1` is the interval `y - 1 < Z <= y`, so `P(y) = Phi(u(y)) - Phi(u(y - 1))` with `u(x) = (ln x - m) / s`. A cell with no death is the gate's: the body never puts probability on 0, so `forecast_composition` must be a gate.
- **Outputs:** the centre `m = raw_0` as it comes, and `s = softplus(raw_1)`. ADR-079 Rule 1 holds: taking `m` as it comes is the same function as softplus on the positive number `log(1 + e^m)`. The centre is not rebuilt from that positive number, because in float32 the round trip gives infinite gradients far below zero (code review of #826).
- **Loss:** `-log P(y)` summed over cells with a death, divided by the number of all (weighted) cells, the same count the gate's loss uses. The count is read back from the log1p target in float64 and rounded.
- **Draw:** `Z` rounded up, a whole number of at least 1, drawn in float64. It is what is delivered and what is fed back (ADR-070).
- **Start:** `m = 0`, `s = 2` for all three kinds of violence.
- **Balance with the gate:** the package's frozen balancer, unchanged, as for the NB bodies.
- **Emitting another family:** not allowed. The pairs of ADR-073 are now a stated list (`nb` and `truncated_nb`), not derived from the number of parameters.

## Grounds (views-hydranet#801)

- Lognormal size part in a neural network, location as it comes and scale through softplus: Wang, Liu & Miao 2019 (arXiv:1912.07753, section 3). Lognormal for deaths per grid cell and month given at least one: Mittermaier et al. 2025 (arXiv:2512.06210). Neither paper reads a whole number as an interval, and neither uses this exact body.
- The interval, not the density at `y`: tested 2026-12-21. On whole numbers from a known lognormal the density recovered 0.65 to 1.36 of the true mean and the interval 1.00 to 1.01; on a cell that is always 1 the density loss falls without limit.
- `m` must be able to go below 0: about half of the recorded events in quiet cells are one death, and `P(y = 1) = Phi(-m / s)`.
- The denominator: the hurdle likelihood is one sum over all observations (Mullahy 1986; Cragg 1971).
- The start: fitted to recorded data, `m` -0.05 to 0.50 and `s` 1.87 to 2.11; the loss at `(0, 2)` is within 9% of the fitted loss in all three kinds.
- The whole-number draw: with continuous draws 31 to 44% of fed-back values are below 1, values the network never saw in training.

## Consequences

- To watch in evaluation: every lognormal fitted to recorded data overshoots the 10 largest cells out of sample (about 1.9 times in state-based), and the conflict literature finds a power law fits the very largest sizes better (Spagat, Johnson & van Weezel 2018; Cirillo & Taleb 2016). The mean of the draws converges slowly for a wide body; levels are judged from the distribution's mean and from counts above thresholds.
- The size limit of ADR-082 applies; for this body the chance of a stop from quiet cells is below 1 in 10 million per forecast.
- Nothing was restored from the `hurdle_lognormal` body removed in #628; the family is new code.
- Training forensics label the two channels with the NB's names (`mu_bar`, `theta_cov`); for this body they are `m` and `s`. Diagnostics only.
- `mean()` is off by up to 1e-3 relative for a very narrow body with a median above 100 (#827). The forecast delivers draws; the mean is read by diagnostics and by two training terms that are off by default.
- A spread that underflows to 0 makes the loss not finite, and training stops on it: a collapsing spread is a broken model, not one to bound.
