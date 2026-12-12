# Part 1 · What the project already knew, and why its checks missed #695

Sources: the risk register (`reports/technical_risk_register.md`), GitHub issues, ADRs and contract documents (CICs), earlier report folders, and the session memory notes. A subagent read them on 2026-12-12; the rows marked **Checked** I re-read myself the same day. The rest are **Read** (from the subagent's report).

## 1. Records that said the partition was clean

Every one compared two things that were both correct, and never looked at which months training used.

| Record | What it checked | What it did not check | Kind |
|---|---|---|---|
| Risk register C-217 (2026-07-25, tier 2): "rollout-skill origins may leak across the train boundary". Register line 62 marks it "✅ asserted", "LARGELY CLOSED 2026-08-15 by Epic #263". | The partition config, and later the emitted months. | The training data. C-217 named exactly this risk. | Checked |
| `reports/2026-07-25_t0_rollout_skill_dossier/02_design.md` §7: "Partition discipline: verified, no leakage ... the model trained only on ≤456". | `config_partitions.py`: train (121, 456), test (457, 504), and that the 13 origins fall inside 457–504. | "Trained only on ≤456" was assumed from the config. | Checked |
| `reports/2026-08-15_rollout_ruler_trust_dossier/tools/partition_audit.py:126-134` and its log (6 of 6 arms clean). | `train_max` read from `config_partitions.py`, compared with the first **emitted** forecast month. | The sampler and the training frame. It cannot see #695 by construction. | Checked |
| Register C-02 (resolved 2026-04-08): "Forecast path correctly skips partition lookup and uses `partition_bound=None`". | That forecasting does not cut at a partition. | That training for forecasting then loses its latest 36 months. | Read |
| Register C-69 and C-66 (resolved 2026-04-19): `_partition_dict` untested; validation partition untested at manager level. | Added tests that origin counts differ between partitions. | Which months training used. The fix also added tests that **require** a silent fallback (see section 2). | Checked (tests) |
| Memory note `project_bloom_epic_ruler_and_samplefeedback.md:23-24`: "Partition clean ... → no leakage". | Repeats the dossier. | Same. Stale; to be corrected. | Checked |

**Pattern (Inferred).** Three times the question "did the model train on test months?" was answered by reading what the config says the training range is. The code that cuts the training data does not read the config. A check that reads the same declaration as the thing it checks cannot find a disagreement between the declaration and the behaviour.

## 2. Tests and documents that pin the current behaviour

| Place | What it asserts | Kind |
|---|---|---|
| `tests/test_volume_sampler.py:82-87` `test_green_train_volume_excludes_horizon` | The training volume is the handler minus `len(steps)` months. This is the buggy rule, stated as correct. | Checked |
| `tests/test_volume_sampler.py:129-131` | `steps=[]` returns the full volume. | Read |
| `tests/test_lifecycle_integration.py:403`, `:431` (class `TestRed`) | A missing partition makes evaluation fall back silently to one origin. | Checked |
| `docs/CICs/VolumeSampler.md:31` | "`get_train_volume()` to slice off the test horizon". | Checked |
| `docs/CICs/VolumeHandler.md:79` | Example `handler.slice_time(0, total_t - len(steps))`. | Read |
| `docs/ADRs/active/078_horizon_selection_for_emission.md:41-43` | `len(steps)` is used "by the training-window slice". | Read |
| `tests/test_train_loop.py:193,247`, `tests/test_degenerate_configs.py:133`, `tests/test_optimization_gate.py:117` | `get_train_volume` replaced by a mock, so these tests cannot notice what it returns. | Checked (grep) |

No test compares the last training month with the partition.

## 3. Related open risks and issues

| Item | Gist | Bearing on #695 | Kind |
|---|---|---|---|
| C-350 (tier 1, open, 2026-10-20) | A static input channel computed over the full span leaks the validation period into a model input. | Same class of leak, for inputs. | Read |
| C-272 (tier 3, open) | The rolling-origin count is silently truncated by a bare `min()`. | Same area: derived counts nobody compares. | Read |
| C-280, C-286 (tier 4, open) | `partition_audit` prints "n/a" for a check that did not run; its `leak` field can only be `False`. | The audit that cleared C-217 has guards that cannot fire. | Read |
| C-315 (tier 3) | The training graph runs over the full time axis. | Confirms every month of the window is used. | Read |
| #512 (open) | `VolumeHandler.from_df` fabricates a month of zeros; the time axis is not guarded. | Same axis, same absence of a guard. | Read |
| #258 (open) | The 36-month rollout decays. | Its falloff over the horizon is confounded by #695. | Read |
| #180 (open) | FAO-02 graduation on the validation partition. | Validation scores are affected if validation training includes 505–516 (part 2). | Read |

## 4. What the records say about code structure

- Largest files are known risks: C-01 (manager monolith), C-107 (`hydranet_inference.py`, no unit tests, grew from 380 to about 1,800 lines), C-118 (`visual_diagnostics`), C-411 (`HydraNetConfig`, about 50 validators), C-246 (the time-step loop written twice), C-160 (VolumeHandler). (Read)
- Open issues: #181 (break up `utils/`, draft), #616 (a body's parts live in three files), #113/#116 (VolumeHandler decomposition, ADR-062 partial), #687 (keep model code free of pipeline-core imports), #676 (config surface), #279 (import topology). (Read)
- No issue or plan exists to split `training_engine.py` or `hydranet_inference.py`. No ADR limits file or function length. (Read)
- #627 (closed) records Simon's words on an earlier cleanup: "months of mess and deadends and bad implementations". (Read)

## 5. To correct once the investigation is done

C-217 and the cluster-16 row of the register; the two dossiers' "no leakage" statements; the memory note; the contract documents and ADR-078 lines in section 2. A register entry for #695 does not exist yet.
