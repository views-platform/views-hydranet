# Class Intent Contract: ModelArtifactFetcher

**Status:** Active  
**Owner:** Actor  
**Last reviewed:** 13.03.2026  
**Related ADRs:** ADR-001, ADR-009, ADR-016, ADR-026

---

## 1. Purpose

The `ModelArtifactFetcher` is the **Retriever** of the HydraNet pipeline. Its primary purpose is to handle the transition from a physical file path (`.pt`) to a live, device-placed PyTorch model and its associated metadata.

---

## 2. Non-Goals (Explicit Exclusions)

- This class does **not** perform model training.
- This class does **not** save artifacts (must be handled by the Trainer or Manager).
- This class does **not** determine which model is "best"; it only retrieves what is requested or identifies the "latest" by timestamp.

---

## 3. Responsibilities and Guarantees

- **Path Resolution:** Guarantees robust resolution of either a specific named artifact or the "latest" version for a given project.
- **Dual-Mode Loading:** Loads `state_dict` + config sidecar (`.pt.config.json`, preferred, `weights_only=True`) or legacy full-object (deprecated, `weights_only=False`).
- **Integrity Verification:** Verifies SHA-256 checksum against `.pt.sha256` sidecar when present.
- **The Sidecar's Provenance Keys (#695, #595):** since 2026-12-13 a newly saved model's `.pt.config.json` also holds `train_months` (`[first, last]`, the months the model was trained on, measured on the training data by `training_loop` and never copied from the config) and `package_version` (the views-hydranet version that trained it; when the code ran from a checkout and not from the installed package, the text says so instead of naming the installed version, which may be older). They are written by `train_model_artifact` (`views_hydranet/train/train_model.py`). Loading ignores keys it does not use, so they do not change how a model is rebuilt. When the record holds `train_months`, the loaded model gets it as `model.train_months` (a tuple). A record without the key, or with `null`, sets nothing; `HydranetManager._setup_evaluation` then refuses the model, so a model saved before the fix of #695 can be loaded but not evaluated or used to forecast (#700). ⚠️ The record is plain JSON beside the weights and is believed as written; the SHA-256 check covers only the weights file. It guards against an honest mistake, not against a record edited by hand.
- **The Recorded Body Is Put on the Model (#724, 2026-12-18):** when the record itself states `body`, the loader sets `model.body` to it, beside `model.train_months`. A record from before #633 states none; its head is rebuilt from the old spelling or a guess (`body_record_from_old_sidecar`), and that guess is **not** put on the model, so `HydranetManager._refuse_another_body` refuses it rather than compare a config against a guess.
- **Traceability Handshake:** Extracts the 15-character timestamp from the filename and updates the global configuration via a callback to ensure auditability.
- **Device Placement:** Guarantees that the model is placed on the requested execution device (CPU/CUDA) immediately upon retrieval.

---

## 4. Inputs and Assumptions

- **Physical Paths:** Requires valid paths to the artifacts directory and the "latest" symlink/index.
- **Context:** Requires a callback function (`add_config`) from the Orchestrator to record the model's identity.
- **Device:** Requires an explicit device string (e.g., "cuda:0").

---

## 5. Outputs and Side Effects

- **Live Model:** Returns an initialized `nn.Module` in `eval()` mode.
- **Config Update:** Mutates the orchestration config to include the `model_timestamp`.

---

## 6. Failure Modes and Loudness

- **Missing Artifact:** Raises `FileNotFoundError` if the specified model or the "latest" symlink is missing.
- **SHA-256 Integrity Failure:** Raises `RuntimeError` when the `.pt.sha256` sidecar exists and the hash does not match. Legacy artifacts without a hash file log a WARNING and skip verification.
- **Sidecar saved before #633 (ADR-081, 2026-11-20):** a sidecar records `body`. One written before #633 states `output_distribution`, `reg_activation` and (point heads since #620) `loss_reg` instead; `body_record_from_old_sidecar` restates it with the `body` value those trained — a distribution maps to `nll_softplus_<distribution>`, a point head to the value its `loss_reg` names. Refused since ADR-085: a squared-error head, whose body was removed, and a point head that names no loss, because its activation is then not known. The checks below run first. Tested in `tests/train/test_sidecar_records_the_loss.py` and `tests/test_unknown_body_is_refused_at_the_door.py`.
- **Saved ReLU regression head (issue #632, 2026-11-20):** a model with a `standard` body is refused (`ValueError`) unless it records an activation this package has (softplus or none): in its (pre-#633) sidecar's `reg_activation`, checked before the weights file is read; or, for a pickled model, in its `_reg_activation`, checked after unpickling (which loads the weights with the object) and before the model is returned. A sidecar or model that records no activation was trained with ReLU, the default before 2026-11-20, and is refused too. Loading it would put ReLU-trained weights under another activation (same shapes) and forecast wrong numbers with no error (C-179). A distribution body is not checked; a removed body keeps its own #628 message. `refuse_a_saved_relu_head`; tested in `tests/test_saved_relu_model_is_refused_on_reload.py`.
- **Legacy Full-Object Artifact:** Logs WARNING with re-save guidance when no `.pt.config.json` sidecar is found. Falls back to `weights_only=False` loading (deprecated). Not a fatal error.
- **State-Dict Load Failure:** Raises on `load_state_dict()` mismatch when config sidecar is present but architecture has changed. Uses `weights_only=True` for security (no arbitrary code execution).
- **SHA-256 Checksum Failure:** Fails loud (`ValueError`) when a `.pt.sha256` sidecar exists and the recomputed digest does not match — the artifact is corrupt.
- **Timestamp extraction (best-effort, not validated):** the traceability timestamp is `stem[-15:]`; a non-standard filename yields a short/garbage string but does NOT raise (a missing artifact fails loud earlier via `FileNotFoundError`). Traceability is recorded on a best-effort basis. Pinned by `test_model_artifact_fetcher.py::test_red_malformed_timestamp_filename`.
- **Incompatible Weights:** Fails if the artifact is incompatible with the current architecture definition.

---

## 7. Boundaries and Interactions

- **Orchestrator:** Directly serves the `HydranetManager`.
- **Infrastructure:** Sits at the boundary between the file system and the GPU.

---

## 8. Examples of Correct Usage

```python
fetcher = ModelArtifactFetcher(
    path_artifacts, path_latest, config, add_config_fn, device,
    model_factory=choose_model,  # optional; defaults to choose_model from utils
)

# Fetch latest
model, timestamp = fetcher.fetch_model_artifact()

# Fetch specific version
model, timestamp = fetcher.fetch_model_artifact(model_artifact_name="20260219_120000_hydra.pt")
```

---

## 9. Examples of Incorrect Usage

- **Implicit Device:** Assuming the model will load to the correct device without explicit placement.
- **Manual Pathing:** Manager manually calling `torch.load` bypassing the fetcher's traceability handshake.

---

## 10. Test Alignment

- **🟩 Green Team:** Tests for successful loading and device placement in `tests/test_model_artifact_fetcher.py`.
- **🟫 Beige Team:** Tests for missing artifact files, malformed timestamps, and broken symlinks.
- **🟥 Red Team:** SHA-256 mismatch detection, empty artifact handling, state_dict roundtrip, legacy deprecation warning verification.

---

## End of Contract

This document defines the **intended meaning** of `ModelArtifactFetcher`.  
Changes to behavior that violate this intent are bugs.  
Changes to intent must update this contract.
