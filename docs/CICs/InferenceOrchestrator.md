# Class Intent Contract: InferenceOrchestrator

**Status:** Active  
**Owner:** Actor  
**Last reviewed:** 13.03.2026
**Related ADRs:** ADR-038, ADR-039, ADR-044, ADR-047

---

## 1. Purpose

The `InferenceOrchestrator` is the **Unified Symmetry Engine** of the HydraNet pipeline. Its primary purpose is to execute the mandatory, bit-perfect sequence of operations required to generate spatiotemporal predictions, ensuring that "Forecast-is-Backtest."

---

## 2. Non-Goals (Explicit Exclusions)

- This class does **not** perform model training.
- This class does **not** handle raw data fetching from disk (must receive a `VolumeHandler`).
- This class does **not** implement neural network layers (must receive a `nn.Module`).
- This class does **not** decide the scientific scaling of targets (delegates to `FeatureScaler`).

---

## 3. Responsibilities and Guarantees

- **Unification Guarantee:** Ensures that the exact same code path is used for both rolling-origin backtests and single-origin operational forecasts.
- **Law of Sequence (ADR-039):** Guarantees the immutable order: Predict -> Align -> Wrap -> Invert -> Collapse -> Reconstruct.
- **Identity Integrity:** Ensures that every prediction is anchored to the correct geographic and temporal scaffold provided by the history.
- **Stochastic Awareness:** Correctly handles the 5th dimension (`S`) across the inference sequence without silent collapse.
- **Diagnostic Neutrality (2026-08-16, extended 2026-08-22 and 2026-09-02):** Carries optional **research
  diagnostics** that are forwarded to every `HydraNetInference` it builds — `freeze_recurrent` (hold a
  ConvLSTM memory half during free-running, #258/C-222), `freeze_recurrent_weight` (how far to pull that
  half back toward the anchor each step; **1.0 = the hard hold**, #280), `feedback_transform` and
  `feedback_length_scale` (#258/#262), `record_gate_probe`, `freeze_anchor_roll` and `per_step_roll` (the only entry in this list that **mutates** the forward pass rather than observing it — true only since **S7/#360**, which gave `record_gate_probe` its own RNG stream; until then it drew from the generator the feedback transforms consume, so switching the observer on changed the arm it observed). **Both diagnostic buffers the constructed `HydraNetInference` accumulates — `feedback_field_stats` and `gate_structure_stats` — are capped at `DIAGNOSTIC_STATS_MAX_RECORDS` (100,000 records each; S8/#361, the `rc=137` OOM). A refused record is counted in `inference.diagnostic_stats_dropped`, warned once, and the gate probe is refused *before* it spends its draws. A driver that reads these buffers after the run MUST check `diagnostic_stats_dropped` and refuse a non-empty count (`realism_arm_entry.refuse_a_truncated_record`): a truncated buffer is a prefix of the run — early origins only — and a column mean over it is a biased readout indistinguishable from a complete one.**, and `body_mean_dump_dir` (write the
  un-composed body mean and the gate as separate fields, so occurrence and magnitude can be read apart —
  the cube cannot do this, because its `soft_gate` composition is a per-draw Bernoulli mask on family
  draws). **Each defaults to the value that reproduces the pre-seam path**
  — `None` for every switch, and `1.0` for `freeze_recurrent_weight`, which is read only when
  `freeze_recurrent` is set and whose `1.0` branch is the original code verbatim. The production path is
  therefore **byte-identical** to before the seam existed. Since **ADR-027 §2.1** (2026-09-05) `freeze_recurrent` and
  `freeze_recurrent_weight` ARE config keys — every roster config sets `freeze_recurrent: 'cell'` — and the orchestrator
  reads them from the validated config (the `None is a config key` sentence that stood here until 2026-09-14 was stale by
  nine days). The other switches remain constructor-only. `HydraNetConfig.reject_inert_clamp` refuses a mode with
  `freeze_recurrent_weight=0.0` — the control wearing the treatment's name — and, because research drivers set these two
  attributes on the orchestrator after construction and never pass through pydantic, `HydraNetInference.__init__` refuses
  the same pair (Epic #353 / S1 #354, #372 review). ADR-027's retirement of `freeze_h` is untouched. The **Unification Guarantee** is preserved because the
  value is set once on the orchestrator and consumed identically by both construction sites. The constructed
  inference object is retained as `.inference` so a diagnostic driver can read its per-run records;
  production ignores it.

---

## 4. Inputs and Assumptions

- **History:** Assumes a valid `VolumeHandler` containing the observed historical data.
- **Model:** Requires a trained PyTorch model compatible with the feature set in the history.
- **Origin(s):** Receives either a single integer month or a list of months to initiate forecasting.

---

## 5. Outputs and Side Effects

- **A Distribution Body Is Not Inverted (story #787):** The forecast loop hands over a distribution body's values in deaths: the values it drew and fed back (`ForecastTrajectories.md`). They are delivered as they are; a drawn 25 is delivered as 25 (views-hydranet#730). Only a point body whose output estimates its target is inverted to counts. The checks at that step (finite, ADR-082) run for every body that estimates its target; for a distribution body their messages say "predictions in deaths, as the forecast loop drew them", not "after the inversion to counts".
- **Largest Training Values Go to the Forecast Loop (story #787):** `HydraNetInference` is built with `largest_training_values`, so a distribution body's every draw is compared with the limit of ADR-082 before it is fed back.
- **PredictionFrame Dicts:** Produces `List[Dict[str, PredictionFrame]]` — one dict per origin, keyed by target name (ADR-047).
- **Streaming Output:** The streaming variant calls an `origin_sink(i, pf_dict)` callback per origin, freeing memory immediately after each (ADR-047).
- **Diagnostic Summaries:** Triggers automated summaries of the prediction statistics (ADR-034).

---

## 6. Failure Modes and Loudness

- **Numerical Instability:** Fails immediately if the model produces non-finite values (`NaN`, `Inf`) during the autoregressive loop.
- **Value Not Finite After Inversion:** Fails if any value is `NaN` or `Inf` after the inversion to counts (`expm1` overflows float32 above about 88.7 in log1p space). The check runs before the collapse over draws, because a median hides a single infinite draw. Nothing is bounded or replaced: the origin is refused and no frame is produced (#707). In point mode the check runs once more after the collapse, because a float32 mean over draws that are each finite can itself overflow.
- **Forecast Beyond What the Training Data Supports (ADR-082):** For a body that estimates its target, fails with `RuntimeError` if any value of a regression target is larger than `max_forecast_to_training_ratio` times the largest value of that target in the model's training months (`training_support.refuse_forecast_beyond`). Checked for every origin right after the finite check, on every draw, and in point mode again after the collapse. Nothing is bounded or replaced. Each call logs the largest forecast value per target as a multiple of the largest training value. A ranking body is outside the rule; its first origin's log line says so (#711).
- **Cannot Be Built Without What That Rule Needs (ADR-082):** The constructor takes `largest_training_values` as a required keyword and raises `ValueError` unless: for a body that estimates its target, it is a dict with exactly the regression targets as keys and the config holds `max_forecast_to_training_ratio`; for a ranking body, it is `None`. The refusal comes before any forecast is made, so the rule cannot be skipped by leaving something out. A config without `body` is refused here too.
- **Config and Model Name Different Bodies (story #787):** Raises `ValueError` before any forecast if the model's forecast loop returns values in the targets' own units and the config's `body` declares that it does not, or the reverse (`BodyName.forecast_in_target_units` against `HydraNetInference.values_in_target_units`). Otherwise deaths would be inverted a second time, or log1p values delivered as deaths, and neither would raise by itself.
- **Temporal Discontinuity:** Fails if the requested origin does not exist within the provided history.
- **Sequence Violation:** Raises a `ContractViolation` (ADR-008) if the order of operations is bypassed.

---

## 7. Boundaries and Interactions

- **Orchestrator:** Receives instructions from `HydranetManager`.
- **Custodian:** Consumes and produces `VolumeHandler` instances.
- **Actors:** Interacts with `FeatureScaler` for vectorized inversion and `VolumeHandler` for bridge reconstruction.

---

## 8. Examples of Correct Usage

```python
orchestrator = InferenceOrchestrator(config, model, device)

# Batch evaluation (accumulates all origins in memory)
pf_dicts = orchestrator.generate_prediction_frames(handler, scaler, origins=[400, 412, 424], all_targets=targets)

# Streaming evaluation (one origin at a time, minimal memory)
orchestrator.generate_prediction_frames_streaming(handler, scaler, origins=[400, 412, 424], all_targets=targets, origin_sink=my_callback)
```

---

## 9. Examples of Incorrect Usage

- **Manual Loop Implementation:** Bypassing the orchestrator to run manual autoregressive loops in the manager.
- **In-Place Inversion:** Attempting to invert predictions before they are wrapped in a `VolumeHandler`.

---

## 10. Test Alignment

- **🟩 Green Team:** PredictionFrame shape and content tests in `tests/test_inference_orchestrator_pf.py`.
- **🟫 Beige Team:** Tests for invalid origin months and mismatched feature sets.
- **🟥 Red Team:** Survival tests in `tests/test_audit_manager_eval_survival.py`.

---

## End of Contract

This document defines the **intended meaning** of `InferenceOrchestrator`.  
Changes to behavior that violate this intent are bugs.  
Changes to intent must update this contract.
