# Part 10 · Attempt to disprove: "no other place derives a month range"

Written 2026-12-12 by an independent audit subagent. Read-only in all three repositories; this file is the only thing written inside a repository. Probe scripts are in `/tmp/claude-1000/-home-simon-Documents-scripts-views-platform-views-hydranet/1aa67234-87c0-4cb7-8a95-e7bdf2827ad4/scratchpad/falsify/`. Mine are `prereg.md` and the files named `pr*.py`; the other files in that folder are from another session.

**Labels.** **Checked** = I read the cited line or ran the named script in this session. **Inferred** = reasoning from Checked facts, not run. **Read** = taken from a comment or another report, not verified.

**Words.** "The frame" = the table of months × cells that views-pipeline-core fetches. "The cut" = the line that decides the last training month. "Origin" = the last observed month before a forecast starts. "Actuals" = the observed values a forecast is scored against. "02" = `02_code_review.md` in this folder. "The table" = `config_partitions.py`.

## 1. Claim and scope

**Claim attacked.** "Apart from the places already listed in 02 section (a), no place in views-hydranet, views-pipeline-core and views-models (HydraNet models only) decides which months are used for training, evaluation or forecasting from anything other than the partition table."

**Result in one line.** The claim is false as a statement of completeness: I found 4 places not in 02's list (all soft: they need a non-default setting or state, or only a record is wrong) and 4 observations. I found no hard falsification. Separately, one number in 02 is wrong (the bound on the curriculum statistic), and I measured the real value.

**Read.** views-hydranet at `ea76e5d` (branch `research/baseline-scorecard`), views-pipeline-core at `63384fa`, views-models at `98cfcbd4`. The 37 HydraNet models were found by `"algorithm": "HydraNet"` in `config_meta.py`. The installed views-pipeline-core that my scripts imported is byte-identical to the repository for the ten files I relied on (`cmp`, **Checked**).

**Order kept.** My own list (section 2) and the predictions (section 3) were written to `prereg.md` in the scratch folder before I opened 02. One exception to the reading rule, disclosed: after step 3 I ran a pattern *count* over files 03–09 to see whether my candidates were already known. I read content only from 04 and 06.

## 2. My own list, made before reading 02

"02?" says whether 02 section (a), (b) or N1–N3 already has the place. Run types: T = training, E = evaluation, F = forecast, S = sweep; cal / val / fc = calibration / validation / forecasting.

| # | Where | Derived from | Affects | 02? |
|---|---|---|---|---|
| 1 | hydranet `utils/volume_sampler.py:60-65` | frame length − `len(config["steps"])` | T, S; cal, val, fc | yes (H1) |
| 2 | hydranet `manager/hydranet_manager.py:279` | training gets the whole frame, no bound | T, S | yes (a.2) |
| 3 | hydranet `utils/curriculum.py:62-77`, used at `:106-107` | maxima over the whole frame, before the cut | T, S | yes (H3, N3, B3) — bound wrong, see section 6 |
| 4 | hydranet `train/training_engine.py:664, 1201, 1577-1579` | window length = length of the cut frame | T | yes (H2, B5) |
| 5 | hydranet `train/training_engine.py:1484-1499` | BN recalibration windows from the same cut | T | yes (H4, B6) |
| 6 | hydranet `manager/hydranet_manager.py:377` | forecast origin = last row of the frame | F | yes (H11) |
| 7 | hydranet `manager/hydranet_manager.py:380, 388` | `len(steps)`; number of origins = test length − steps + 1 | E, S | yes (H9) |
| 8 | hydranet `manager/hydranet_manager.py:381-390` | run type missing from the table → no bound, one origin | E, S | yes (H7b) |
| 9 | hydranet `utils/utils_orchestration.py:31, 38-40` | origins counted back from the end of the frame | E, S | yes (H10) |
| 10 | hydranet `utils/volume_handler.py:181-183, 236-241` | first and last month of the frame; gaps become zeros | all | yes (H17) |
| 11 | hydranet `utils/inference_orchestrator.py:329-346`; `volume_handler.py:599-625` | "is this a forecast" from frame length; future months = last month + 1… | E, F | yes (H15, H16) |
| 12 | hydranet `utils/hydranet_inference.py:1122, 1486, 1482-1484` | `config["time_steps"]`, `len(config["steps"])`, default origin = last row | E, F | yes (H12–H14) |
| 13 | hydranet `utils/data_fetcher.py:51-56` | fallback file name when no path is handed over | all | yes (H19) |
| 14 | hydranet `train/train_model.py:72-129`; `utils/utils_logging.py:147-155` | no log line and no saved file states the training months | T (record) | yes ("Not defects", H6) |
| 15 | hydranet `utils/config_initializer.py:350-356, 1242-1300`; `inference_orchestrator.py:123` | `emit_horizons`: a config key decides which forecast months are written | F | **no** |
| 16 | pipeline-core `data/partitions.py:35-66` | default table: literals 121/396/444/492; "now" | all, only without a table | yes (P2) |
| 17 | pipeline-core `data/partitions.py:82-92` | fetch range; `override_month` replaces the last month | fc | yes (P1) |
| 18 | pipeline-core `managers/configuration/configuration.py:793-805`; `cli/args.py:242-247` | `--override_timestep`: literal 121, `+1+len(steps)`; written into the run config only | fc (record) | **no** (02 and 04 list only the fetch side, #17) |
| 19 | pipeline-core `modules/dataloaders/dataloaders.py:260, 319-320, 733-744, 775` | `steps=36` default; months stored on the loader are reused; any keyword can set them | all | partly (P9, P10 as Inferred) |
| 20 | pipeline-core `managers/model/model.py:214`; `managers/configuration/script_config.py:89` | `generate()` called with no argument → `steps=36` | fc | yes (N1) |
| 21 | pipeline-core `managers/evaluation/stage.py:442-470`; `model.py:1910-1965` | first origin from the table; number of sequences = however many the model returned | E, S | yes (P7), count part in P6 |
| 22 | pipeline-core `model.py:1500, 2034-2044` | the 13-sequence check runs only on the DataFrame path | E | yes (P6) |
| 23 | pipeline-core `modules/validation/core_config_sniffer.py:21, 243, 811` | `{36}`, 12, test length = steps + 12 | E | yes (P3) |
| 24 | pipeline-core `model.py:1142` then `:1702`; `configuration.py:891`; views-models `config_sweep.py` (`time_steps`, `steps`) | in a sweep the step count comes from the sweep file, merged after the check in #23 | S (T and E) | **no** |
| 25 | pipeline-core `data/model_path.py:651-659`; `evaluation/stage.py:273-311`; `modules/validation/adapter.py:423-424, 466-474` | actuals file = first by reverse file-name order; scored months = emitted months that the file happens to hold; join key scale = largest cell id in that file | E, S | **no** |
| 26 | pipeline-core `evaluation/stage.py:412-427`; `model.py:1320-1323` | the saved metric record and the training-run config state the table's train range | E, T (record) | **no** (06 makes the same point for the manifest) |
| 27 | views-models `config_partitions.py` (3 variants cover all 37) | cal (121,456)/(457,504); val (121,504)/(505,552); fc from `date.today()`, test 37 months | all | yes (M1–M3, N1) |
| 28 | views-models `config_hyperparameters.py` `steps`, `time_steps` | literals 1…36 and 36 | all | yes (M4) |
| 29 | views-models `tools/podrun/pod_run_exp02_arm.sh:88-89` | literals 121 and 504 as the expected frame | check only | **no** |
| 30 | views-models `tools/scaffold/model_conventions.py:74-82` | template for new models carries the 37-month expression | fc (record) | **no** (N1 counts the copies, not the template) |

All rows **Checked** by reading the cited lines.

## 3. Probe plan, with the prediction written before each result

Copied from `prereg.md`. Kinds: statistic over time (PR1), boundary (PR2, PR10), default argument and another run type (PR3), command-line override (PR4), reporting (PR5), another entry point (PR6, PR8), test fixtures (PR7), stored state (PR9). PR11 was added after reading 02, as a follow-up to PR8; its prediction was written before it ran.

| # | Probe | Prediction |
|---|---|---|
| PR1 | Curriculum maxima against the training cut | Falsifies |
| PR2 | Frame ends before the table's test end: where do origins land? | Falsifies inside HydraNet; pipeline-core will refuse such a frame first |
| PR3 | Forecasting row of the table: length, and does `steps` reach it? | Falsifies (37 months; today's date; default 36) |
| PR4 | `--override_timestep`: run config against the table | Falsifies (two forecasting ranges in one run) |
| PR5 | What a run records as its training range | Falsifies, soft (record says 121–456) |
| PR6 | Sweep trial with another step count | Falsifies, soft (unusual setting) |
| PR7 | Tests that pin the cut or the silent fallback | Falsifies as a finding |
| PR8 | Two raw files for one run type: which gives the actuals? | Falsifies, soft |
| PR9 | Second fetch on one loader with another override | Falsifies, soft |
| PR10 | Test set exactly as long as the forecast; a gap before the test set | Does not falsify beyond the known cut |
| PR11 | Actuals file shorter, or with fewer cells, than the predictions | Evaluation silently scores a subset |

## 4. Probe results

**PR1 — curriculum maxima. Prediction held. Already in 02 (N3); the size is new.**
- `pr1_curriculum.py`, synthetic frame 121–504: the real `CurriculumLearner` returned a maximum of 108 where the largest count over the months the sampler trains on is 100. **Checked.**
- `pr1b_real.py` on `views-models/models/keen_orbiter/data/raw/calibration_datafactory_df.parquet` (cached 2026-11-01; 64,818 cells; months 121–504). Statistic: for each cell the number of months with a non-zero value, then the largest over cells — the same as `curriculum.py:74-75`. **Checked:**

| Target | Whole frame 121–504 (what the code uses) | Sampler's training months 121–468 | Table's training months 121–456 |
|---|---|---|---|
| `lr_sb_best` | 311 | 285 | 276 |
| `lr_ns_best` | 114 | 86 | 84 |
| `lr_os_best` | 178 | 169 | 158 |

- So the threshold is 13% (sb), 36% (ns) and 13% (os) higher than it would be on the table's training months. At the first curriculum ratio (0.665) the number of cells at or above the threshold is 5 / 2 / 5 with the code, against 6 / 5 / 8 on the table's months. **Checked** for this one cached file; not for a fresh pull, and not for validation.
- 36 of the 37 HydraNet configs use a strategy that reads the threshold (`sigmoid` 30, `threshold` 6); `boltzmann` (1) does not (`utils/sampling_strategies.py:54-74`). **Checked.**

**PR2 — short frame. Prediction held.** `pr2_origins.py` mirrors `hydranet_manager.py:379-391` and calls the real `get_rolling_origin_indices`. With the table's test set 457–504: a frame ending at 500 gives 13 origins 452…464 (first window 453–488); ending at 492 gives origins 444…456. No error. **Checked.** `pr2b_sniffer.py`: pipeline-core's `CoreDataSniffer` refuses frames 121–500, 121–552, 130–504 and a frame with one month missing. **Checked.** Verdict: already listed (H10, P11); no new place.

**PR3 — forecasting row. Prediction held; already N1.** `pr3_partition_table.py` loaded the table of `purple_alien`, `heavy_freighter`, `blazing_meteor`, `calm_counter` through pipeline-core's own loader: forecasting = train (121, 563), test (564, 600) = 37 months; `generate(steps=24)` changes only that end. **Checked.**

**PR4 — override. Prediction held.** Same script, real `ConfigurationManager`: after `--override_timestep 530` the run config says forecasting train (121, 530), test (531, 567) (37 months), while the table object the manager keeps still says (121, 563)/(564, 600). **Checked.** A pattern search of views-hydranet and views-pipeline-core found the line that writes `config["forecasting"]` and no line that reads it (**Checked** as a search, so a reader under another name is not excluded). So this changes a record, not a forecast. The fetch does follow the override (`resolve_month_range` returns (121, 530), **Checked**) — that side is 02's P1.

**PR5 — records. Prediction held.** The training run is opened with `config=self.configs` (`model.py:1320-1323`), and that dictionary contains `calibration: {train: (121, 456), …}` (PR3 output). The sampler trains on 121–468 (PR1 output). No log line in `views_hydranet/train`, `manager`, `volume_sampler.py`, `volume_handler.py` or `data_fetcher.py` prints a training month (`command grep`). **Checked.** The metric record written per target states `partition=str(partition_dict[run_type])` (`evaluation/stage.py:418-427`). **Checked** by reading; I found no such record for a HydraNet model on this machine, so that it has been written for one is **Inferred**.

**PR6 — sweep. Prediction held.** `pr6_sweep_steps.py`, with `calm_counter`'s real config files: pipeline-core's check accepts the base config; a trial that sets 24 steps is merged afterwards; HydraNet's own validation accepts it; pipeline-core's check would refuse it but is not run again (`model.py:1142` is before the trial loop, `:1702` inside it). **Checked.** With 24 steps the cut is frame − 24 and there are 25 origins (PR2, row G). That the whole trial then runs to the end without an error is **Inferred** (no sweep was run). All 37 sweep files set 36 today (**Checked**), so nothing is wrong today.

**PR7 — tests. Prediction held; already in 02 (c.1).** `tests/test_volume_sampler.py:82-87` asserts `T - 3`; `tests/test_lifecycle_integration.py:404-457` asserts the one-origin fallback. **Checked.**

**PR8 — actuals file. Prediction held.** `pr8_actuals_file.py`: with `calibration_viewser_df.parquet` (200 days old) and `calibration_datafactory_df.parquet` (new) in one folder, `_get_raw_data_file_paths` returns the viewser file first. Its docstring says "newest first"; the code sorts by name (`model_path.py:659`). Evaluation takes element 0 (`stage.py:295`). **Checked.** None of the 15 HydraNet models with a raw cache on this machine has two files (**Checked** by listing).

**PR9 — stored months. Prediction held.** Same script: after one fetch-context resolution, a second one on the same loader with override 530 still returns (121, 563) and records `override_month=530`. A loader built with `month_first=300, month_last=400` fetches 300–400 for calibration. **Checked.** The manager builds one loader per run and passes neither keyword (`model.py:963-967`), so a normal run does not reach this. This turns 02's P10 from Inferred to Checked.

**PR10 — boundaries. Prediction held (no falsification).** A test set of 36 months gives one origin at 456; a 12-month gap before the test set leaves the origins right and the cut at 468, so the gap months are trained on — that is #695 itself. **Checked** (`pr2_origins.py`, rows E, F).

**PR11 — short actuals. Prediction held, and worse than predicted.** `pr11_actuals_truncate.py` and `pr11b_collision.py` call the real `EvaluationAdapter.from_prediction_frames` with a stand-in object carrying the three attributes it reads. 13 origins × 36 months × 4 cells = 1,872 rows expected. **Checked:**
- Actuals 121–504, 4 cells: 1,872 rows.
- Actuals 121–492: accepted, 1,560 rows, last origin scored only to horizon 24. No error, no warning.
- Actuals with 2 of the 4 cells: accepted, 1,403 rows, 3 cells in the output. The prediction for (month 457, cell 4) was scored against the observed value of (month 458, cell 1): 36 of 108 rows in the single-origin check were joined to another month and cell. Cause: the join key is `month × (largest cell id in the actuals + 1) + cell` (`adapter.py:423-424`), which is only unique if no predicted cell id is larger than every cell id in the actuals.

## 5. Places not in 02's list

### Hard: none found

With today's 37 configs, one raw cache per run type, and no override flag, I found no unlisted place that changes the months used.

### Soft 1 — evaluation: which months and which observed values a forecast is scored against

- **Lines.** `views_pipeline_core/data/model_path.py:651-659` (file order by name); `managers/evaluation/stage.py:273-311` (takes the first); `modules/validation/adapter.py:423-424` (key scale from the actuals) and `:466-474` (rows without a match are dropped; a warning only if a whole sequence has none).
- **What goes wrong, with which inputs.** If `data/raw/` holds two caches for the run type from different sources, the viewser one supplies the actuals whatever its age, while the model reads the file fetched in this run (`hydranet_manager.py:131`). If that file ends earlier, later horizons are dropped without a message. If it holds fewer cells and a predicted cell id exceeds its largest, some forecasts are scored against another month's value for another cell.
- **Why soft.** It needs a second cache file. Not present for any HydraNet model on this machine.
- **Not known to 02, 04 or 06** (no mention of `adapter.py` or `_get_raw_data_file_paths`).

```python
# failing test (pipeline-core): a predicted cell absent from the actuals must not be scored
def test_cell_missing_from_actuals_is_not_joined_to_another_month():
    months = np.arange(457, 493)
    pf = SimpleNamespace(values=np.zeros((144, 1), np.float32),
                         identifiers={"time": np.repeat(months, 4), "unit": np.tile([1, 2, 3, 4], 36)})
    idx = pd.MultiIndex.from_product([np.arange(121, 505), [1, 2]], names=["month_id", "priogrid_id"])
    act = pd.DataFrame({"y": [m * 1000.0 + c for m, c in idx]}, index=idx)
    ef = EvaluationAdapter.from_prediction_frames(actual=act, predictions=[pf], target="y",
                                                  step_mapping=[{456 + s: s for s in range(1, 37)}])
    assert (ef.y_true == ef.identifiers["time"] * 1000.0 + ef.identifiers["unit"]).all()   # fails today

# failing test (pipeline-core): the docstring says newest first
def test_raw_paths_are_newest_first(tmp_path):
    old = tmp_path / "calibration_viewser_df.parquet"; old.write_bytes(b"x"); os.utime(old, (1, 1))
    new = tmp_path / "calibration_datafactory_df.parquet"; new.write_bytes(b"x")
    paths = ModelPathManager._get_raw_data_file_paths(SimpleNamespace(data_raw=tmp_path), "calibration")
    assert paths[0] == new                                                                  # fails today
```

### Soft 2 — sweep: the step count is taken from the sweep file after the only check on it

- **Lines.** views-models `models/<name>/configs/config_sweep.py` (`time_steps` in 37 of 37, `steps` in 31); pipeline-core `managers/model/model.py:1142` (check) and `:1702` (merge), `managers/configuration/configuration.py:891`.
- **What goes wrong.** A sweep file with another step count changes the training cut (frame − that count) and the number of origins (test length − that count + 1). Neither package refuses it.
- **Why soft.** All 37 files say 36 today.

```python
# sketch of a failing test (pipeline-core): a sweep trial must pass the same check as a single run
def test_sweep_trial_with_unsupported_steps_is_refused(manager, args):
    manager._config_manager.update_for_sweep_run({"steps": list(range(1, 25)), "time_steps": 24}, args)
    with pytest.raises(NotImplementedError):
        manager._validate_trial_config()      # no such step exists today
```

### Soft 3 — `--override_timestep`: a second forecasting range, written only into the record

- **Lines.** `views_pipeline_core/managers/configuration/configuration.py:793-805`; flag at `cli/args.py:242-247`.
- **What goes wrong.** The run config (which is what Weights & Biases stores) gets train (121, override), test (override + 1, override + 1 + 36): a literal 121, and a fourth copy of the 37-month range of N1. The table object used by the manager is not changed. The two disagree for the rest of the run.
- **Why soft.** Needs the flag; no reader of the wrong entry. Whether the flag was ever used for a HydraNet forecast is open (04, Q4).

### Soft 4 — records that state a training range the model did not train on

- **Lines.** `views_pipeline_core/managers/evaluation/stage.py:412-427` (metric record: `partition=…`, `data_version=month_last`); `managers/model/model.py:1320-1323` (training-run config).
- **What goes wrong.** Both carry `train: (121, 456)` for a calibration model that trained on 121–468. Default settings, every run.
- **Why soft.** Only a record. It follows from #695 and is the same pairing 06 describes for the manifest; these two sites are not in 02, 04 or 06.

### Observations (correct, but a month decision that 02's list does not have)

1. **`emit_horizons`** (`views_hydranet/utils/config_initializer.py:350-356`, `:1242-1300`). A config key selects which forecast months are written. Refused on evaluation runs; allowed on forecasting, which writes no manifest (`hydranet_manager.py:658-662`), so the selection is recorded only in the config. Not set in any of the 37 configs. **Checked.**
2. **`tools/podrun/pod_run_exp02_arm.sh:88-89`** in views-models: `EXPECTED_MONTH_FIRST=121`, `EXPECTED_MONTH_LAST=504`. A check on the fetched frame against literals, not against the table. It refuses on mismatch, so it cannot produce wrong months; it will refuse after the next partition change. **Checked.**
3. **`tools/scaffold/model_conventions.py:74-82`** in views-models: the template for new models contains the 37-month expression, so a fix to the 192 existing files does not stop new copies. **Checked.**
4. **`dataloaders.py:319-320`**: any keyword given to the loader becomes an attribute, including `month_first` and `month_last`, which then replace the table (PR9). Same mechanism as 02's P10. **Checked.**

### Research scripts under `reports/` that build their own training cut (not reviewed further)

- Cut to months ≤ 456 by month number, then call `get_train_volume()`, which removes a further `len(steps)` months: `2026-10-18_gate_underdispersion_prereg/results/e6c_power.py:65, 73` and `…/e7_bn_window_screen.py:183, 190`. If `steps` has 36 entries they analyse 121–420, which is neither the table's range nor what production trains on (**Inferred**; not run).
- Cut to months ≤ 456 by month number only: `2026-10-18_…/e6d_align.py:33`; `2026-10-13_composition_arm_outcome/r2_loss_scale.py:130`, `r3_per_target.py:77`, `r4_grad_conflict.py:114`, `r5_preflight.py:86`; `2026-10-12_underfire_diagnosis/` (`d3_clean.py:49`, `d8_support_vs_monthly.py:46`, `body_scoreboard.py:72`, `d12_variogram.py:181`, and four more with the same line); `2026-12-11_nb_tail_test/base_rates.py:28`; `2026-07-14_amount_ceiling_dossier/tools/ceiling_features.py:9`; `2026-07-15_volatility_ceiling_dossier/tools/vol_features.py:13`. These use the table's range as a typed number. (`command grep`, **Checked** as a pattern list; the scripts were not read in full.)

## 6. Places in 02's list that I could not confirm, or where 02 is wrong

1. **N3 / B3: the bound is wrong.** 02 says the maximum "can be inflated by at most 384/336 = 1.14 in calibration" (**Inferred** there). Measured on the `keen_orbiter` cache: 114 / 84 = 1.36 for `lr_ns_best` (PR1). The 1.14 bound holds only if the busiest cell is active in every month. A cell that is mostly active in the test years has no such limit.
2. **(b), "no data file is on this machine".** True for `purple_alien`; 15 other HydraNet models have a calibration cache here (**Checked** by listing). That is what made the measurement above possible. No validation or forecasting cache exists here, so the validation size is still not measured.
3. **P10 was Inferred; it is now Checked** (PR9).
4. **P6 is right but incomplete.** HydraNet's path skips the 13-sequence check, and the months are checked later by `adapter.py:438-450`. That later check runs only when metrics are computed, raises only for months *outside* the declared window, and accepts fewer months and fewer origins (PR11). 02 does not mention the adapter.
5. **Confirmed by my own run or reading:** H1, H3, H7b, H9, H10, H11, H17, H19, P1, P2, P11, N1, M1–M3 for all three table variants that cover the 37 models.
6. **Not re-checked:** N1's "186 of 192 files"; N2; H18; H20; M5; the comparison with views-stepshifter, views-r2darts2 and views-baseline; everything in (c) beyond the two test files named in PR7; all of (d).

## 7. Verdict

**FALSIFIED as a statement of completeness; no hard falsification.**

| Kind | Count | Which |
|---|---|---|
| Hard | 0 | — |
| Soft | 4 | actuals file and join (evaluation); sweep step count; override written to the record; records of the training range |
| Observation | 4 | `emit_horizons`; pod script literals; scaffold template; loader keywords |
| 02 wrong | 2 | the 1.14 bound; "no data file on this machine" |

11 probes of 8 kinds. 10 predictions held as written; PR11 held and found more than predicted (the wrong-month join). No result contradicted a prediction. That is a limit of this audit: the probes confirmed what I already suspected from reading, and the places that would have been hard falsifications (the cut, the curriculum statistic, the forecast origin) were already in 02.

**What I did not cover.**
- No training, evaluation, forecast or sweep was run end to end. Every result is a call to one real function with made-up inputs, or one statistic on one cached frame.
- The cached frame is from 2026-11-01 and was not compared with a fresh pull.
- Code outside the three repositories that touches months: views-evaluation (the step-wise truncation to the shortest sequence behind `legacy_compatibility=True`, `stage.py:158-160`), views-frames, and `datafactory_query` (whether its `end` month is inclusive is covered only indirectly, by `CoreDataSniffer`).
- Ensembles that contain HydraNet models (views-models `ensembles/`, pipeline-core ensemble managers), the reporting stage, postprocessors and the `get_feature_frame` path.
- `views_hydranet/utils/visual_diagnostics.py` and `views-hydranet/scripts/` were searched by pattern only.
- Whether any HydraNet run ever had two raw caches, used `--override_timestep`, set `emit_horizons`, or ran a sweep with another step count. These decide whether the four soft findings have ever happened.
