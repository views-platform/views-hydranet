# Class Intent Contract: HydranetManager

**Status:** Active  
**Owner:** Orchestrator  
**Last reviewed:** 13.03.2026
**Related ADRs:** ADR-001, ADR-009, ADR-016, ADR-044, ADR-047

---

## 1. Purpose

The `HydranetManager` is the **Orchestrator** of the HydraNet pipeline. Its primary purpose is to narrate the high-level lifecycle of a model (Training, Evaluation, Forecasting) by wiring together specialized Actors and Custodians.

---

## 2. Non-Goals (Explicit Exclusions)

- This class does **not** perform mathematical transformations or data scaling.
- This class does **not** implement model architecture or loss functions.
- This class does **not** manipulate DataFrames or indices directly (must delegate to `VolumeHandler` or `DataFetcher`).
- This class does **not** perform low-level file I/O (must delegate to `DataFetcher` or `ModelArtifactFetcher`).

---

## 3. Responsibilities and Guarantees

- **Lifecycle Management:** Guarantees the correct sequence of operations for `Training`, `Evaluation`, and `Forecasting`.
- **Training Ends Where the Partition Says (#695):** `_train_model_artifact` reads the run type's training range from the config (`config[run_type]["train"]`, the model's partition table) through `_partition_months("train")` and cuts the data at its last month before the volume is built. No month after it reaches the sampler, the curriculum statistics or the weights. A config without that entry stops the run with a `ValueError`.
- **Training Stops If the Data Does Not Hold the Training Months (#695):** after the data is built and before anything is trained, `_require_training_months` compares the months the training volume holds (`VolumeHandler.month_ids()`) with the partition's training range: first month, last month and number of months. A data file that starts at another month or ends before the last training month stops the run with a `ValueError` that names both ranges.
- **No Month Missing Inside the Data (#695):** `_run_data_pipeline` stops, on every run type, if the data has no rows for a month between its first and its last month, or holds no month at all up to `partition_bound`. The volume numbers its steps from the first to the last month and fills a missing month with zeros, so nothing after this point could tell.
- **Evaluation and Forecasting Read the Same Table (#695):** `_setup_evaluation` reads the run type's months through the same `_partition_months`. Evaluation cuts the data at the last test month (`config[run_type]["test"]`) and makes one origin for every forecast of `len(steps)` months that fits inside the test range. Forecasting cuts the data at the last training month and forecasts the months right after it; it is refused on a run whose run type is not `forecasting`. Both are checked on the months the data actually holds (`VolumeHandler.month_ids()`): the run stops if the data does not reach the month the partition names (the last test month, or the last training month for a forecast), if the test range is shorter than the forecast, or if the data gives fewer origins than the test range needs (#700; this closed C-272). There is no fallback: a config without the run type's entry stops the run with a `ValueError`. The manager does not read views-pipeline-core's private `_partition_dict`.
- **A Model Is Scored Only on Months It Was Not Trained On (#695, #700):** `_setup_evaluation` is the one place every path goes through (a saved model, the streaming path, a forecast, a model handed over in memory by a sweep). It reads the record the model carries (`model.train_months`, measured by `training_loop`, put back by `ModelArtifactFetcher`) and stops with a `ValueError` if: the model has no usable record (every model saved before the fix of #695 is one; it must be trained again); on an evaluation, the model's last training month is not before the first scored month; on a forecast, the model's last training month is not the last month of the data (every forecast needs a model trained up to the newest month).
- **One Body per Run (#724, 2026-12-18):** `_setup_evaluation` also calls `_refuse_another_body(model)`, right after the check of the trained months and on the same four paths (a saved model, the streaming path, a forecast, a model handed over in memory by a sweep). The network is built from the model's own record, while the run decides from its config whether the forecast is converted back to counts and whether the size limit of ADR-082 applies; a model whose recorded `body` differs from the config's `body` raises `ValueError` naming both. A model that carries no body (a record from before 2026-11-20, or a hand-built model) is refused, never guessed. `training_loop` puts the body on the model; `ModelArtifactFetcher` puts it back from the record. **Not covered:** the record's other fields (`model`, hidden channels, dropout), where the saved record still wins without a comparison. Tests: `tests/test_one_body_per_run.py`.
- **The Largest Training Values Are Read Here (ADR-082):** `_setup_evaluation` is where the model's recorded training months are known, so it reads the largest value of each regression target over those months from the history of the run (`training_support.largest_training_values`) and hands them to `InferenceOrchestrator`. For a ranking body it hands over `None`. The run stops with `ValueError` if the history does not hold every recorded training month, or if a target has a negative value or no positive value in them. Nothing is saved with the model, so no model has to be trained again.
- **No Data Without an End Month:** `_run_data_pipeline(viz, *, partition_bound)` has no default for `partition_bound`. Every caller states the last month it may use.
- **Dependency Handshake:** Responsible for initializing specialized components and performing the "Checksum" validation (ADR-009).
- **Stateless Orchestration:** Guarantees that the manager does not store transformed data as internal state; data must flow through methods as `VolumeHandler` objects.
- **Contract Enforcement:** Ensures that all inbound data and outbound predictions satisfy the VIEWS pipeline contracts.
- **Narrative Traceability:** Ensures that every stage of the pipeline is explicitly logged and measurable.

---

## 4. Inputs and Assumptions

- **Configuration:** Assumes a validated, authoritative configuration dictionary is provided at initialization.
- **Model Path:** Requires a valid `ModelPathManager` to resolve artifact and data locations.
- **Execution Environment:** Assumes a valid PyTorch device (CPU/CUDA) is available.

---

## 5. Outputs and Side Effects

- **Model Artifacts:** Produces trained `.pt` files saved to the artifacts directory.
- **PredictionFrame Dicts:** Produces `Dict[str, PredictionFrame]` or `Dict[str, List[PredictionFrame]]` for consumption by evaluation libraries (ADR-047).
- **Persistent Logs:** Records the complete narrative of the run, including configuration checksums and performance metrics.

---

## 6. Failure Modes and Loudness

- **Handshake Failure:** Raises a `ValueError` (ADR-008) if the initial configuration violates architectural checksums (e.g., mismatched input channels).
- **Component Failure:** Fails loud if any delegated Actor (e.g., `FeatureScaler`) reports a contract violation.
- **State Poisoning:** Prevents subsequent tasks from running if a critical error occurs, ensuring a "Clean Fail" state.

---

## 7. Boundaries and Interactions

- **Views Core:** Acts as the primary interface for the `views-pipeline-core` library.
- **Actors:** Orchestrates `DataFetcher`, `DataSniffer`, `FeatureScaler`, `ModelArtifactFetcher`, and `InferenceOrchestrator`.
- **Custodians:** Consumes and passes `VolumeHandler` instances between Actors.

---

## 8. Examples of Correct Usage

```python
# Initialization (via views-pipeline-core)
manager = HydranetManager(model_path)

# Public API
actuals_df = manager.prepare_actuals_df(raw_df)

# Internal lifecycle methods (called by views-pipeline-core framework):
# manager._train_model_artifact()          → trains and saves .pt artifact
# manager._load_model_artifact(name=None)  → loads .pt artifact from disk → model
# manager._evaluate_model_artifact()       → batch rolling-origin evaluation → Dict[str, List[PF]]
# manager._evaluate_model_artifact_streaming()  → streaming evaluation via origin_sink callback
# manager._evaluate_sweep(eval_type, model)→ sweep-iteration evaluation (in-memory model) → Dict[str, List[PF]]
# manager._forecast_model_artifact()       → operational forecast → Dict[str, PF]
# manager._run_data_pipeline(viz, partition_bound=last_month)  → shared data ingestion, cut at last_month (required, keyword-only) → (VolumeHandler, FeatureScaler, DataSniffer)
# manager._partition_months("train")       → (first, last) month of the run type's training range, from the config ("test" for the test range)
```

---

## 9. Examples of Incorrect Usage

- **Direct Data Math:** Adding a line to the manager to `df['new_col'] = df['old'] * 2`.
- **Bypassing Handshakes:** Initializing a sub-component without going through the `_perform_strict_handshake()` gate.
- **Internal State Accumulation:** Storing a `VolumeHandler` as `self.current_data`.

---

## 10. Test Alignment

- **🟩 Green Team:** Lifecycle delegation tests in `tests/test_manager_memory_hygiene.py`. Full pipeline flow tests in `tests/test_pipeline_integration.py` (requires `views_pipeline_core`). `_load_model_artifact` and `_evaluate_sweep` decomposition tests in `tests/test_evaluate_sweep.py` (requires `views_pipeline_core`).
- **🟫 Beige Team:** Sweep skip-save logic and architecture mismatch gates in `tests/test_sweep_and_hardening_gates.py` (requires `views_pipeline_core`).
- **🟥 Red Team:** Evaluation and forecast survival gates in `tests/test_audit_manager_eval_survival.py` (requires `views_pipeline_core`).
- **⚠️ Gap:** No locally-runnable tests exist — all manager tests depend on `views_pipeline_core`.

---

## End of Contract

This document defines the **intended meaning** of `HydranetManager`.  
Changes to behavior that violate this intent are bugs.  
Changes to intent must update this contract.
