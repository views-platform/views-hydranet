# Class Intent Contract: FixedNorm2d (`views_hydranet/architectures/fixed_norm.py`)

**Status:** Active
**Owner:** HydraNet maintainers
**Last reviewed:** 2026-12-31
**Related ADRs:** ADR-084 (the decision), ADR-057 / ADR-059 (dropout on in forecasting), ADR-082 (nothing is bounded)

---

## 1. Purpose

> Normalise each channel with numbers that are part of the model, so that training and forecasting compute the same thing and a size common to a window reaches the body.

`measure_normalisation` (`views_hydranet/train/fixed_normalisation.py`) gives the layers those numbers. The two are one contract: a layer that was never measured only scales and shifts.

---

## 2. Non-Goals (Explicit Exclusions)

- **Not** a batch normalisation, and not a subclass of one: `model.train()` must not change what it computes.
- Does **not** measure anything itself, and does not know about windows, lessons or losses.
- Does **not** bound, clip or replace a value.
- Offers **no** choice of normalisation.

---

## 3. Responsibilities and Guarantees

- **One formula in every mode:** `(x - mean) / spread * weight + bias`, per channel.
- **A forward pass changes nothing.** `mean` and `spread` are buffers: saved, never trained, written only by `set_numbers` and by loading weights.
- **Measured once:** `training_loop` measures before the first lesson. From then on the numbers are the same, bit for bit, to the end of training.
- **Each layer is measured on what it will receive:** one pass per stage of `NORMALISATION_STAGES`, with every earlier stage already fixed.
- **Measuring does not disturb training:** no weight moves, and the generators of torch, numpy and Python are put back.
- **A model saved with batch normalisation forecasts as it did:** `running_mean` and `running_var` become `mean` and `spread` on loading.

---

## 4. Inputs and Assumptions

- `forward(x)`: `x` is `[B, C, H, W]` with `C == num_features`.
- `set_numbers(mean, variance)`: one number per channel. The spread is `sqrt(variance + 1e-5)`, as in `nn.BatchNorm2d`.
- `measure_normalisation(model, stages, run_windows)`: `run_windows()` runs the same windows on every call, without a gradient. A stage holds only layers that do not feed each other.

---

## 5. Outputs and Side Effects

- `forward` returns a tensor of the shape of `x`. No side effect.
- `measure_normalisation` writes `mean` and `spread` of every layer, and returns the record that is saved as `normalisation_measurement`.

---

## 6. Failure Modes and Loudness

- `set_numbers` raises `ValueError` on a number that is not finite, and changes nothing.
- `measure_normalisation` raises `RuntimeError` when the stages are not exactly the model's layers, when no window reaches a layer, or when a number is not finite. Training then stops before the first lesson and saves nothing.
- Loading weights that lack a number raises, as any missing weight does.

---

## 7. Boundaries and Interactions

- The layer depends on `torch` only. `measure_normalisation` depends on the layer, and is handed the function that runs the windows; `training_engine._measure_normalisation` chooses the windows.

---

## 8. Examples of Correct Usage

```python
self.bn_new = FixedNorm2d(base)          # in an architecture's constructor
NORMALISATION_STAGES = (..., ("bn_new",))  # and its place in the forward pass
```

---

## 9. Examples of Incorrect Usage

- `nn.BatchNorm2d` in an architecture: a test over every registered architecture fails.
- Two layers in one stage where one feeds the other: the second is measured on an input it will never receive again. A test over every registered architecture fails.

---

## 10. Test Alignment

- `tests/architectures/test_fixed_norm.py`: the formula, the mode, refusal of numbers that are not finite, every architecture, loading of older models.
- `tests/train/test_fixed_normalisation.py`: what is measured, that training is not disturbed, the removed settings, failures, the saved record.

---

## 11. Evolution Notes

- **Stable:** the layer names, which saved models are read by.
- **Revisit this contract if** evidence shows that the numbers should move during training. That is a new decision (ADR-084), not a setting.

---

## End of Contract

This document defines the **intended meaning** of `FixedNorm2d` and `measure_normalisation`.
Changes to behavior that violate this intent are bugs.
