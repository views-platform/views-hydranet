# Class Intent Contract: ForecastTrajectories (`HydraNetInference`, `views_hydranet/utils/hydranet_inference.py`, with `views_hydranet/utils/random_streams.py`)

**Status:** Active
**Owner:** HydraNet maintainers
**Last reviewed:** 2026-12-19
**Related ADRs:** ADR-059 (the joint over the horizon), ADR-067 (distribution families, D×K),
ADR-069 (`forecast_composition`), ADR-070 (what is fed back), ADR-073 (`emit_distribution`),
ADR-081 (the body vocabulary), ADR-082 (the size limit)

> **Written 2026-12-19 (story #787; issues #723, #728, #730, #748).** It replaces the contract
> `PosteriorCubeSampler.md`, whose function `to_cube_samples` is deleted. Until then a forecast of
> a distribution body was made in two steps: one value per month was drawn and fed back, then
> thrown away, and the delivered values were drawn a second time from each month's numbers. A
> delivered column was therefore not one draw of the 36 months together.

---

## 1. Purpose

> Make the forecast from one origin: every trajectory of every pass, and deliver the very values
> that were fed back.

A **pass** is one dropout mask and one reading of the history. A **trajectory** is one value per
month, each month forecast from the value of the month before. For a distribution body the value
is a draw: it is checked, stored in deaths and fed back as `log1p` of itself. One value, used
three times. Nothing is drawn a second time.

The public method is `generate_posterior_samples(handler, origin, window_info)`. One pass is
`_run_pass`; one month of one trajectory of a distribution body is `_draw_month`. `predict` is one
pass of a point body.

---

## 2. Non-Goals (Explicit Exclusions)

- Does **not** own a distribution's math. It calls `family.sample` (and `family.mean` only for the
  diagnostic mean feedback and the body-mean dump).
- Does **not** own how the gate is applied. It calls `compose_samples` with the config's
  `forecast_composition` (see the ForecastComposer contract).
- Does **not** invert anything. A distribution body's values leave here in deaths; a point body's
  values leave in the model's space and are inverted by the orchestrator.
- Does **not** decide how many trajectories there are. The config does: `n_posterior_samples`
  passes times `n_head_samples` trajectories per pass. Neither number is fixed or assumed here.
- Does **not** bound, cap or replace a value. A value it cannot deliver stops the run.

---

## 3. Responsibilities and Guarantees

- **Delivered is fed back.** For months 1 to T−1 of every trajectory of a distribution body, the
  next month's input equals `log1p` of the delivered value in every cell, exactly. Month T is
  delivered and never fed back.
- **Deaths, not log1p of deaths.** The cube of a distribution body is float32 deaths. The draw is
  turned into float32 once, and that one tensor is delivered and fed back. A drawn 25 is delivered
  as 25. For a count body every delivered value is a whole number.
- **Width.** The cube has `n_posterior_samples × n_head_samples` columns; column `d·K + k` is
  trajectory `k` of pass `d`. A point body has one trajectory per pass.
- **One mask and one history per pass.** A pass reads the history once. Each of its trajectories
  starts from its own copy of the state the history left behind, under the pass's mask. The
  trajectories run one after the other (a batch costs as much time and more GPU memory; measured
  for story #786).
- **A gate per trajectory.** Month 1's gate is shared by a pass; from month 2 on each trajectory
  has its own, because it depends on what the trajectory fed back.
- **Random streams (`utils/random_streams.py`).** Every stream is named by `torch_seed`, the
  origin, the pass, the trajectory, the month and its purpose (the draw, the dropout mask, four
  diagnostic purposes). Different names are different streams, as surely as two random 128-bit
  numbers differ: numpy mixes a name into 128 bits before it expands them to the generator's
  state. So no seed shares a stream with another seed, and no origin with another origin. A
  month's draw depends on nothing that comes after it (ADR-070). The same name gives the same
  stream, so a forecast is reproducible. One stream is named without origin, pass, trajectory
  and month on purpose: what is fixed for a whole diagnostic feedback arm (a permutation, a month
  order), which must be the same for every trajectory of the arm.
- **Every draw is checked before it is fed back.** Negative or not finite stops the run
  (views-hydranet#769). Above `max_forecast_to_training_ratio` times the largest training value
  of its target stops the run (ADR-082); the message names the origin, pass, trajectory, month,
  target, row and column.
- **The gate's probability is checked before it is used.** A value that is not a number from 0
  to 1 stops the run, for every body. Under `threshold_gate` a NaN would otherwise drop the cell
  and deliver 0 deaths without an error.
- **Nothing is assumed.** A distribution body needs `n_head_samples` (a whole number from 1),
  `forecast_composition`, a largest training value per target and
  `max_forecast_to_training_ratio`, and each limit must be positive and finite; every forecast
  needs a `torch_seed` that can name a stream (a whole number from 0, below 2**64). A missing or
  unusable one is refused when the object is built.
- **One number of months.** The cube has one month per entry of `steps`, and `predict` reads the
  same setting. A pass fills the array it is handed and reads no second number.
- **No mean is computed** in a forecast that feeds back a draw.
- **A point body is unchanged.** Its value is the network's output, fed back as it is (checked
  against the code before this contract: byte-identical with dropout off).

---

## 4. Inputs and Assumptions

- `handler`: the volume `[months, H, W, channels]`; `origin`: index of the last month of history.
- `config`: `steps` (one entry per forecast month), `regression_targets`,
  `classification_targets`, `features`, `static_channels`, `n_posterior_samples`, `torch_seed`,
  and for a distribution body `n_head_samples`, `forecast_composition` (with `gate_threshold` for
  `threshold_gate`) and `max_forecast_to_training_ratio`.
- `largest_training_values` (constructor): `{target: largest value in the trained months}`, in
  the target's own units. Required for a distribution body.
- A distribution body's targets are `log1p`-transformed (`HydraNetConfig` checks this), so
  `log1p` of a draw is the network's input space.
- One series per call (batch size 1).

---

## 5. Outputs and Side Effects

- `(values, gate)`: `[month, H, W, target, trajectory]` and `[month, H, W, gate, trajectory]`,
  float32. `values_in_target_units` says whether the values are deaths.
- Each pass writes straight into the run's cube; it keeps no list of months and returns no array.
- Random numbers come only from named streams. torch's global generator is not read.
- Optional, diagnostic: the body-mean file (EXPERIMENTAL, #690), the mean of the distribution's
  numbers over every trajectory of every pass; the Stage-5 picture for the first trajectory of the
  first pass.

---

## 6. Failure Modes and Loudness

Every failure is logged, then raised (ADR-008):

- `ValueError` when built: no `torch_seed`, or one that cannot name a stream; a distribution body
  without `n_head_samples`, `forecast_composition`, the largest training values or the ratio, or
  with a limit that is not positive and finite; a point body with
  `n_head_samples` other than 1; `rollout_feedback='sample'` without a distribution.
- `RuntimeError` in a forecast: a gate probability that is not a number from 0 to 1; a draw that
  is negative or not finite; a draw above the size limit; in the diagnostic mean feedback, a mean
  that is not finite; numbers the distribution cannot draw from (raised by the distribution, and the log says
  which origin, pass, trajectory and month); a point body's value that is not finite, in the
  month it appears and before it is fed back.
- `ValueError` from `predict` for a distribution body: its pass gives several trajectories.
- `RuntimeError` from `random_streams`: torch keeps its generator state in a form the module does
  not recognise, or a generator rebuilt from known state words does not draw the known numbers.
  torch documents `get_state`/`set_state` but not the state's inside; the module finds the words
  and proves the route once per process, and draws nothing if either step fails.

---

## 7. Boundaries and Interactions

- **Called by** `InferenceOrchestrator`, which builds it with the largest training values, checks
  that `values_in_target_units` is what the config's `body` declares, and does not invert a
  distribution body's values.
- **Calls** the network, `draw_per_target`, `apply_gate_to_draws` and `log1p_of_fed_back_draws`
  (`distributions/sampling.py`; training draws through the same three, #814), `refuse_draw_beyond` (`utils/training_support.py`),
  `stream` (`utils/random_streams.py`), `reset_locked_dropout(generator)` on the network.
- **Training** makes its fed-back draw with the same family call and the same composition
  (`train/training_engine.py`); `tests/train/test_feedback_parity.py` holds the two together.

---

## 8. Examples of Correct Usage

```python
inference = HydraNetInference(model, config, device="cuda", largest_training_values=largest)
deaths, gate = inference.generate_posterior_samples(handler, origin=455)
# deaths[m, :, :, j, d * K + k]: month m + 1 of trajectory k of pass d, target j, in deaths
```

Going from 16 to 64 trajectories is a config change: `n_head_samples: 16` (4 passes × 16).

---

## 9. Examples of Incorrect Usage

- Applying `expm1` to a distribution body's cube: it is already deaths.
- Treating two columns of one pass as independent of each other in the way two passes are: they
  share a dropout mask and a reading of the history.
- Seeding a new stream with `torch.Generator().manual_seed(...)`: it reads only 32 bits of the
  seed (measured on torch 2.6.0), so streams collide. Name it through `random_streams.stream`.
- Reading `config.get("forecast_composition", ...)` with a fallback.

---

## 10. Test Alignment

- `tests/test_delivered_trajectory.py`: delivered equals fed back; deaths and whole numbers; the
  width for several pairs of settings; gate per trajectory; seeds, origins and months do not share
  streams; the mask's stream; the state copy; the size limit; what is refused; diagnostics.
- `tests/test_random_streams.py`: names, distinctness (192,400 names), no cut to 32 bits, the
  proof of the route into torch's generator, the refusal of an unknown state layout and of a
  route that does not reproduce a known seed.
- Independent audit of 2026-12-19: 18 bugs planted, 14 caught; the four survivors (the proof in
  `random_streams`, the size limit in the last month, the order of the per-target limits, a
  missing `torch_seed`) each got a test, and ten further planted bugs were then caught.
- `tests/test_delivered_trajectory_reaches_the_frame.py`: the orchestrator delivers a distribution
  body's values as drawn, still inverts a point body's, and refuses a config and a model that
  name different bodies.
- `tests/distributions/test_sampler_dxk.py`, `tests/distributions/test_rollout_feedback.py`,
  `tests/distributions/test_emit_distribution.py`, `tests/test_broken_draw_stops_the_run.py`.

---

## 11. Evolution Notes (Optional)

- Diagnostic modes that feed back something else on purpose (`rollout_feedback='mean'` for a
  distribution, a feedback transform, a correlated gate, a rolled input) deliver the model's own
  value of each month and log once, as a warning, that the delivered values are not the trajectory
  that was fed back. No model config uses one.
- How much of the spread between trajectories comes from the dropout mask is not known; it can be
  measured on the first trained model forecast with this code (tracked on views-hydranet#786).
- The body-mean file and what an experiment reads from a forecast are redesigned in story B4
  (#690, #770).

---

## End of Contract
