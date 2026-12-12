# Part 2 — code review for the training/test overlap (#695)

Written 2026-12-12 by a review subagent. Read-only: nothing in the three repositories was changed, and this file is the only thing written. After the work, `git status` is clean in views-hydranet and views-pipeline-core; views-models shows 12 untracked folders, all dated November 2026 and none from this session.

**What was read.** views-hydranet at commit `4b4ebb9` (branch `research/baseline-scorecard`), views-pipeline-core at `63384fa`, views-models at `98cfcbd4`, and, only for the question "how do the other model families cut", views-stepshifter `8a7c76b`, views-r2darts2 `8eeda57`, views-baseline `b8fbb31`.

**How every claim is labelled.**
- **Checked** — I read the code at the cited line, or ran a read-only command, in this session.
- **Read** — taken from a comment or a document; I did not verify what it says.
- **Inferred** — my reasoning from Checked facts. Where an Inferred claim explains *why* something happened it is a hypothesis, and the test that would settle it is given.

**Abbreviations.** ADR = architecture decision record (`docs/ADRs/`). CIC = class intent contract (`docs/CICs/`). BN = batch normalisation. "The frame" = the table of months × cells that views-pipeline-core fetches and writes to disk. "The handler" = the `VolumeHandler` object that holds the frame as an array. "The cut" = the line that decides the last month used for training. "Origin" = the last observed month before a forecast starts.

**One simulation supports several claims below.** I built empty in-memory handlers carrying the real month numbers and passed them through the real `VolumeSampler.get_train_volume`, `get_rolling_origin_indices` and `CurriculumLearner` (package imported from the working tree, nothing written). Output:

| Case | Months training uses | Compared with the partition table | Evaluation origins |
|---|---|---|---|
| calibration (frame 121–504, steps 36) | 121–468 (348 months) | test months 457–468 are in training (12) | 13 origins, months 456…468, last window ends 504 |
| validation (frame 121–552, steps 36) | 121–516 (396 months) | test months 505–516 are in training (12) | 13 origins, months 504…516, last window ends 552 |
| forecasting (frame 121–563, steps 36) | 121–527 (407 months) | train months 528–563 are dropped (36) | one origin, month 563; forecast months 564–599 |
| hypothetical: test set of 60 months | 121–480 | test months 457–480 in training (24) | 25 origins, 456…480 |
| hypothetical: steps = 12, test set 48 | 121–492 | test months 457–492 in training (36) | 37 origins, 456…492 |
| the old layout: test set of 36 months | 121–456 | exact | 1 origin, 456 |

All **Checked** (simulation, this session). The last row shows the rule is correct only when the test set is exactly as long as the forecast.

---

# NEW DEFECTS

Three items. None is as serious as #695. The first two are wrong numbers that reach a record; the third is a consequence of #695 that a narrow fix would leave behind.

## N1. The forecasting test range in the partition table is one month too long (wrong value, no HydraNet reader)

- **Where.** `views-models/models/purple_alien/configs/config_partitions.py:32-34`: `return (month_last + 1, month_last + 1 + steps)`. The same expression is the fallback in `views-pipeline-core/views_pipeline_core/data/partitions.py:62-65`. **Checked.**
- **Why it is wrong.** Every other range in the table is inclusive at both ends: calibration test `(457, 504)` is 48 months, and pipeline-core's own value object says "inclusive" (`views_pipeline_core/domain/temporal.py:11-16`, `length = end - start + 1`). Read the same way, `(L+1, L+1+36)` is **37** months. The forecast HydraNet actually produces is 36 months, `L+1 … L+36` (`views_hydranet/utils/volume_handler.py:599-625`; simulation row 3). **Checked.**
- **Evidence on a real artefact.** `pod_deliverables/2026-12-06_nb_realrun/calm/calm_sampler/emission_manifest.json` records `forecasting: {train: [121, 563], test: [564, 600]}`; 564…600 is 37 months. **Checked.**
- **Who reads the wrong end.** In views-hydranet: nobody (`command grep` for `["test"]` over `views_hydranet/` finds only `hydranet_manager.py:382,387`, on the non-forecast branch). In views-pipeline-core the forecasting run skips the test-length check (`core_config_sniffer.py:392-393`) and the fetch reads only the train range (`data/partitions.py:84-85`). **Checked.** views-r2darts2 does read `partition_dict["test"]` (`darts_forecaster.py:108, 244, 275`); whether the extra month matters there I did **not** check.
- **Spread.** 186 of the 192 `config_partitions.py` files in views-models contain the expression; the other 6 have the same pattern with a fixed month, `(541, 541 + steps)` (`command grep` counts). **Checked.**
- **Also:** `generate(steps: int = 36)` is always called with no argument (`views_pipeline_core/managers/configuration/script_config.py:88-89`), so the `36` here is a third hard-coded copy of the forecast length, independent of `config["steps"]`. **Checked.**
- **Effect today.** A wrong month in every run's recorded configuration: the manifest above, and the Weights & Biases run config, which is the same merged dictionary (`views_pipeline_core/managers/model/model.py:1387-1391` for the evaluation run). No forecast is changed by it.

## N2. The printed curriculum plan shows a starting threshold the curriculum never uses (log only)

- **Where.** `views_hydranet/utils/utils_logging.py:182`: `start = int(m * max_ratio)`. The curriculum itself caps the ratio at `max_ratio * roof_ratio` (`views_hydranet/utils/curriculum.py:91`). **Checked.**
- **Size.** With the values every HydraNet config uses (`max_ratio` 0.95, `roof_ratio` 0.7 — 37 of 37 configs, `command grep` over views-models) the real first ratio is 0.665, not 0.95. In the simulation a maximum of 384 gives a real first threshold of 255; the report would print 364. **Checked.**
- **Effect.** None on training. The "CURRICULUM LESSON PLAN (PRE-FLIGHT)" block in every training log overstates the starting threshold by a factor 1/0.7 = 1.43.

## N3. The curriculum threshold and the number it is compared with are counted over different months (part of #695, but survives a fix that only moves the cut)

- **Where.** `views_hydranet/train/training_engine.py:1571-1573` builds `VolumeSampler(handler, config)` and `CurriculumLearner(config, handler)` from the same uncut handler. The planner's maxima are "months with any event, per cell, maximum over cells" over the **whole** handler (`curriculum.py:62-77`). The sampler compares that threshold with the same count taken over the **cut** frame (`volume_sampler.py:126, 136`). **Checked.**
- **What that means in calibration.** The threshold is a fraction of a maximum counted over 384 months (121–504, all 48 test months included). The activity it is compared with is counted over 348 months (121–468). In the simulation a cell active in every month gives maximum 384 against a largest possible activity of 348 (and 336 over the true training months 121–456). **Checked** (simulation; synthetic cell, so this shows the mechanism, not the size on real data).
- **Two consequences.** (1) Three numbers (one per target) computed from all 48 test months steer which windows training sees — a leak beyond the 12 months already known. (2) The two statistics are not commensurate even after the cut is fixed, unless the planner is given the same cut volume.
- **Size on real data: not known.** Bound: the maximum can be inflated by at most 384/336 = 1.14 in calibration and 432/384 = 1.125 in validation (reached only if the busiest cell is active in every month). **Inferred.** The test that settles it: every training log already prints "CurriculumLearner: Established subject maxima: {…}" (`curriculum.py:60`); recompute the same three maxima on months 121–456 of the calibration frame and compare.

## Not defects, but worth knowing first

- **Which scores the 12 leaked months touch (arithmetic on Checked ranges, so Inferred).** In calibration the 13 origins are months 456…468 and training ends at 468. Origin 456+k forecasts months 457+k … 492+k, so the trained-on months 457–468 are its horizons 1 … 12−k. That is 78 of the 468 (origin, horizon) pairs (16.7%), all at horizons 1–12. Horizon 1 is a trained-on month for 12 of 13 origins. Horizons 18 and 36 (the repo's `t17` and `t35`) are never a trained-on month. Training months also end exactly at the last evaluation origin, so the model has been trained on every month it is later given as history.
- **The partition table is already inside the dictionary training receives.** pipeline-core merges the partition file into the run configuration at the top level (`views_pipeline_core/managers/configuration/configuration.py:473-491`), so `config["calibration"]["train"]` is `(121, 456)`. The manifest above shows it in `resolved_config`, i.e. in the dictionary the evaluation engine used after HydraNet's own validation. **Checked.** Training passes the same merged dictionary through the same validator (`hydranet_manager.py:275` and `:363`), so the keys are present inside `training_loop` too (**Inferred**, one step; test: print `config["calibration"]` at `training_engine.py:1522`). Nothing in views-hydranet reads them (`command grep`). The docstring that describes the merge gives the wrong shape (`configuration.py:506-508` says top-level `'train'`/`'test'` keys). So the information needed for a correct cut is present at the cut, under a name nobody would look for.
- **No trained model records which months it trained on.** The sidecar written beside the weights lists architecture keys, seeds and the body (`views_hydranet/train/train_model.py:77-127`); pipeline-core's training log records timestamps (`views_pipeline_core/files/utils.py:107-152`). **Checked.** So an existing artefact cannot be asked what it was trained on; it can only be recomputed from the run date and the rule.

---

# (a) Every derived month range

**The defect class:** a first/last month, a number of origins, or a horizon length that is *derived* from something other than the partition table, or derived in more than one place.

**Answer to the question behind this section.** The partition table is read in exactly one place in views-hydranet (`hydranet_manager.py:381-388`, evaluation only). Every other month range in the package comes from the length of the handler, the length of `steps`, or the last row. The other three model families read the table and cut by month number.

## a.1 The instances

Columns (i)–(iv): does the assumption hold for (i) calibration 121–456 / 457–504, (ii) validation 121–504 / 505–552, (iii) forecasting, (iv) a test set of 60 months, or steps = 12. All rows **Checked** at the cited line unless marked.

### views-hydranet — training

| # | Where | Expression | What it assumes | (i) | (ii) | (iii) | (iv) |
|---|---|---|---|---|---|---|---|
| H1 | `utils/volume_sampler.py:58-65` | `slice_time(0, total_t - len(steps))` | the frame ends exactly `len(steps)` months after the last training month | **no**, 12 test months in | **no**, 12 in | **no**, 36 train months out | **no**: 24 in (test 60); 36 in (steps 12) |
| H1b | `utils/volume_sampler.py:61-62` | `if not steps: return self.handler` | an empty step list means "train on everything" | unreachable through the manager: `config_initializer.py:1217-1223` refuses empty `steps` | same | same | same — but any caller with a plain dictionary gets the whole frame, silently |
| H2 | `train/training_engine.py:1577-1579` | `seq_len = sampler.get_train_volume().shape[0]` | follows H1 (progress bar only) | follows H1 | | | |
| H3 | `train/training_engine.py:1573` → `utils/curriculum.py:62-77` | maxima over `self.handler.data`, no cut at all | the handler holds only training months | **no**: sees all of 457–504 | **no**: all of 505–552 | sees 36 months training does not use; no test months exist | **no** |
| H4 | `train/training_engine.py:1490-1499` | BN recalibration draws windows with `sampler.get_batch` | follows H1 | follows H1 | | | |
| H5 | `train/training_engine.py:1293` | `input_noise_segment = config["time_steps"]` | `time_steps` is the forecast length (it is; this is a horizon length, not a month range) | fine | fine | fine | fine |
| H6 | `train/train_model.py:72-73` | artefact name = run type + wall-clock time | — (no month is recorded) | n/a | | | |

### views-hydranet — evaluation, forecast, sweep

| # | Where | Expression | What it assumes | (i) | (ii) | (iii) | (iv) |
|---|---|---|---|---|---|---|---|
| H7 | `manager/hydranet_manager.py:381-382` | `getattr(self, "_partition_dict", {}).get(run_type)`; `test_end = partition["test"][1]` | **read from the table** — the one place | fine | fine | not used | fine |
| H7b | `manager/hydranet_manager.py:382, 389-390` | if the run type is missing from the table: no bound, `num_windows = 1` | a silent fallback is acceptable | not reachable in a real run (pipeline-core refuses first: `model.py:1077`, `:1967-1997`) | same | n/a | same — reachable only from tests |
| H8 | `manager/hydranet_manager.py:183-185` | `df = df[df[time_col] <= partition_bound]` | the frame may extend past the test end | does nothing today: pipeline-core guarantees the frame ends at 504 (`core_data_sniffer.py:142-167`) | same | not applied | fine |
| H9 | `manager/hydranet_manager.py:380, 387-388` | `time_steps = len(steps)`; `num_windows = test_end - (test_start - 1) - time_steps + 1` | stride of one month between origins | 13, fine | 13, fine | n/a | arithmetic is right (25; 37), but see P3 |
| H10 | `utils/utils_orchestration.py:7-41` | `last_origin = total_months - time_steps - 1`; `min(num_windows, last_origin + 1)`; returns `[]` with a warning | the handler ends at the test end, has no missing month, and positions (not month numbers) identify months | fine | fine | n/a | fine; **but** a short frame gives fewer or zero origins with only a log warning |
| H11 | `manager/hydranet_manager.py:376-377` | forecast: no bound; `origins = [handler.shape[0] - 1]` | the last row of the frame is the last observed month | n/a | n/a | fine today (pipeline-core enforces exact coverage) | fine |
| H12 | `utils/hydranet_inference.py:1482-1484` | `if origin is None: origin = seq_len - 1` | same as H11, a second copy | | | fine | |
| H13 | `utils/hydranet_inference.py:1122, 1237` | `time_steps = self.config["time_steps"]`; `for t in range(origin + time_steps)` | the rollout length | fine | fine | fine | fine |
| H14 | `utils/hydranet_inference.py:1486, 1500-1515` | `time_steps = len(self.config["steps"])` sizes the output arrays | equals H13's number | fine while the checksum holds (`config_initializer.py:741-748`) | | | a plain dictionary with the two unequal fails with a shape error, not a clear message (**Inferred**) |
| H15 | `utils/inference_orchestrator.py:329-346` | `duration = posterior.shape[0]`; "is this a forecast?" = `origin + duration > last index`; then `slice_time` or `extrapolate_time` | the mode (evaluation or forecast) can be told from the arithmetic | fine | fine | fine | fine |
| H16 | `utils/volume_handler.py:599-625` | future months = last month + 1…steps | time axis first, channel axis last (the increment is positional although the tiling uses the labelled axis) | fine | fine | fine | fine |
| H17 | `utils/volume_handler.py:181-183, 236-241` | `month_range = max - min + 1`; missing months become rows of zeros | no month is missing | fine (pipeline-core checks) | fine | fine | fine |
| H18 | `utils/prediction_frame_assembler.py:76-89` | slices the scaffold at `start_idx=0` for `duration` steps | the window handed in already starts at origin + 1 | fine | fine | fine | fine |
| H19 | `utils/data_fetcher.py:55-56` | fallback file name `"{run_type}_viewser_df"` when no path was handed over | the cache has the old viewser name | not taken in a real run (`_cached_data_path` is set) | | | a stale spelling: pipeline-core now writes `{partition}_{source}_df` (`data/constants.py:12`) |
| H20 | `utils/inference_orchestrator.py:126-175` | the manifest reads the month of each step from the window's time channel | — (read, not derived) | fine | fine | (no manifest on forecasts) | fine |

### views-pipeline-core

| # | Where | Expression | What it assumes | (i) | (ii) | (iii) | (iv) |
|---|---|---|---|---|---|---|---|
| P1 | `data/partitions.py:82-92` | fetch range = train start … **test end** (calibration, validation); train start … train end, or the override month (forecasting) | the model will cut the frame itself | this is the join | | | |
| P2 | `data/partitions.py:45-65` | a second, default partition table: calibration `(121,396)/(397,444)`, validation `(121,444)/(445,492)`, forecasting from today's date | used only when a model has no `config_partitions.py` | not used by the 37 HydraNet models | | off by one (N1) | |
| P3 | `modules/validation/core_config_sniffer.py:21, 243, 801-822` | `SUPPORTED_TIME_STEPS = {36}`; test length must equal `time_steps + 12` | — | holds (48) | holds (48) | check skipped (`:392-393`) | **refused**: a 60-month test set or steps = 12 raises `NotImplementedError` before any data is fetched |
| P4 | `core_config_sniffer.py:824` | `num_sequences = (test_end - base_origin - time_steps) // stride + 1` | second copy of H9 (with stride) | 13 | 13 | | |
| P5 | `managers/model/model.py:914-950` | `MAX_SHIFT_COUNT + 1` = 13, a constant | third copy of "how many origins" | 13 | 13 | | wrong for (iv) but P3 refuses first |
| P6 | `managers/model/model.py:2034-2044` | predictions must be exactly 13 sequences | fourth copy; **only on the DataFrame path** (`:1500`) — HydraNet's streaming path does not pass through it | | | | |
| P7 | `model.py:1402`, `:1901`, `:1951`; `managers/evaluation/stage.py:464` | `base_origin = partition[run_type]["test"][0] - 1` | read from the table, in four places; `_get_evaluation_step_mappings` exists twice (`model.py:1910-1965`, `stage.py:442-477`) | fine | fine | | fine |
| P8 | `model.py:1933`; `stage.py:457` | forecasting `base_origin = data_loader.month_last` | the loader's stored value is this run's | | | fine | |
| P9 | `model.py:965` | `ViewsDataLoader(steps=len(configs["steps"]))` | only feeds P2 | | | | |
| P10 | `modules/dataloaders/dataloaders.py:733-744` | if the loader already holds `month_first`/`month_last`, reuse them | one fetch per loader object | fine (one fetch per run) | fine | fine | a second fetch with another partition would reuse the first range (**Inferred**; smell) |
| P11 | `modules/validation/core_data_sniffer.py:104-106, 142-167` | the fetched frame must contain exactly the months of P1 | — | enforced | enforced | enforced | enforced |

### views-models

| # | Where | Expression | What it assumes | Note |
|---|---|---|---|---|
| M1 | `models/*/configs/config_partitions.py:36-44` | calibration `(121,456)/(457,504)`, validation `(121,504)/(505,552)` | — | the table. One copy per model: 192 files, all with these values (`command grep` count), plus `meta/partitions.json`. All 37 HydraNet models agree. |
| M2 | `config_partitions.py:4-7, 28-30` | forecasting train = `(121, month of today − 1)` | the run date decides the last data month | computed once per process, at manager construction (`model.py:214`) |
| M3 | `config_partitions.py:32-34` | forecasting test = `(L+1, L+1+steps)` | — | **off by one, see N1** |
| M4 | `config_hyperparameters.py:47-83` | `steps` (a list 1…36) and `time_steps: 36` | — | two names, one number. `time_steps` is 36 in 37 of 37 HydraNet configs; `steps` is `list(range(1, 37))` in 30 and written out in 7 (**Checked** by `command grep`; that the 7 written-out lists have 36 entries is **Inferred** from the checksum that would otherwise refuse them) |
| M5 | the model's config files (37 of 37 HydraNet models) | `"rolling_origin_stride": 1` | — | read by pipeline-core (P3, P4), ignored by HydraNet (H9, H10 assume 1) |

## a.2 The specific questions

**`steps` and `time_steps`: two names for one number?** Yes. **Checked.**
- `steps` (the list) — only its length is read in views-hydranet: `volume_sampler.py:60-65`, `hydranet_manager.py:380`, `hydranet_inference.py:1486`. pipeline-core reads its *values* to map months to horizons (`model.py:1953-1957`, `stage.py:466-469`).
- `time_steps` (the integer) — `hydranet_inference.py:1122`, `training_engine.py:1293`, `config_initializer.py:1063, 1287`.
- One file reads both: `hydranet_inference.py:1122` and `:1486`.
- They are held equal by a check in two repositories: `config_initializer.py:741-748` and `core_config_sniffer.py:531-535`. A plain dictionary that skipped validation is not protected.

**`num_windows`.** `test_end - (test_start - 1) - time_steps + 1` = test length − steps + 1. Right for any test length (13 today). It is the second of four places that produce the number of origins (H9, P4, P5, P6). **Checked.**

**`get_rolling_origin_indices`.** Counts back from the end of the handler in positions. Correct today because the handler ends at the test end and has no gaps (simulation: origins 456…468 and 504…516). Its two soft spots are silent: it returns fewer origins than asked when the frame is short, and `[]` with a log warning when it is too short. The `fixed_last_origin` parameter is passed by no caller in the package or the tests (`command grep`). **Checked.**

**`extrapolate_time`.** Repeats the last month's layer and adds 1…steps to the month channel. Correct (months 564–599 from a frame ending 563). **Checked.**

**Forecasting test range `month_last + 1 + steps`: an off-by-one?** Yes — N1.

**Does validation training include 505–516?** Yes. The cut has no run-type branch (`volume_sampler.py:58-65`) and the manager passes no bound for any run type (`hydranet_manager.py:279`); the validation frame runs 121–552 (`partitions.py:86-87`). Simulation: training months 121–516. **Checked** by code and simulation. Not checked on a real validation run, because no artefact records its months.

**Does views-pipeline-core hand every model the full frame and expect the model to cut?** Yes. **Checked.**
- views-stepshifter reads the table and cuts by month number: `views_stepshifter/models/stepshifter.py:26-27`, `:165` (`ts.slice(self._train_start, self._train_end + 1)`); the table reaches it at `manager/stepshifter_manager.py:146-147`.
- views-r2darts2 the same: `engines/darts_forecaster.py:107-108, 184`.
- views-baseline the same, through one helper: `views_baseline/model/grid.py:10-32`.
- views-hydranet is the only one of the four that derives the end of training.

**Is the contract at the join written anywhere?** Half of it.
- Written and enforced: which months the frame contains (`data/partitions.py:74-80`, checked by `core_data_sniffer.py:142-167`).
- Not written: that the engine must train only on `partition["train"]`. The hook's contract says "Load training data using self._data_loader" and its example calls `self._data_loader.get_train_data()` (`managers/model/model.py:627-658`); no such method exists in views-pipeline-core (`command grep`). ADR-049 (rolling-origin evaluation) speaks only of origins. **Checked.**
- Enforced on the output side only: pipeline-core checks the *predicted* months against the table (P6, P7). Nothing checks the *trained* months. **Inferred** consequence: this is why reading the emitted months, as the eight earlier records did (**Read**, PLAN.md), could not find the overlap.

**The sweep.** pipeline-core calls `_train_model_artifact()` and then `_evaluate_sweep()` on the same run type (`model.py:1709, 1720`). So each sweep trial trains with H1 and is scored on the test set whose first 12 months it trained on; hyper-parameters are then chosen on that score. **Checked** (code path); the effect on any past sweep is not measured.

## a.3 Hypotheses about why, with the test for each

| Hypothesis (Inferred) | Test that would settle it |
|---|---|
| The rule broke when the frame handed to training began to end at a test set longer than `steps`; the rule itself never changed. | Part 0: `git log -S "PARTITION_TEST][1]"` on `data/partitions.py` and its predecessor, and the date `MAX_SHIFT_COUNT = 12` appeared. Note: the 2026-06-09 partition bump is **not** the moment — the test set was already 48 months before it (`views-models/meta/partition_bump_20260609_093443.jsonl`, first line: before `calibration_test [445, 492]`). **Checked.** |
| `partition_bound` (H8) was added because frames once extended past the test end. | pipeline-core's own error text says so (`model.py:2075-2077`, **Read**); confirm with `git log -S partition_bound` in views-hydranet. |
| No test caught it because every training test uses a hand-built handler in which every month is a training month, or mocks the sampler, with `steps` of 1–3. | Mutation: change `total_t - len(steps)` to `total_t` and run the suite. Prediction: only `tests/test_volume_sampler.py::TestGreen::test_green_train_volume_excludes_horizon` fails for the right reason. I did not run this (suite runs were out of scope). |

---

# (b) Everything computed before a cut, or over the whole frame

**Answer first.** One thing computed over the whole frame reaches the model: the curriculum maxima (N3). Everything else either learns nothing from the data (the scaler, the static channels, the head-bias start value) or is computed after the cut and so inherits exactly the 12 months of #695 (the sampler's activity count, the BN recalibration). Sizes on real data are **not measured** here: no data file is on this machine (`views-models/models/purple_alien/data/raw/` holds only `.gitkeep`, **Checked**).

Order of operations in training, for reference (**Checked**, `hydranet_manager.py:130-214` then `training_engine.py:1571-1577`): read frame → rename grid column → standardise and derive the binary targets → sniff → scale → build the handler → (no cut) → build sampler and planner from the uncut handler → the sampler cuts on every window request.

| # | What | Where | Months it sees | Does it learn from the data? | Does it matter numerically? How I know |
|---|---|---|---|---|---|
| B1 | Scaler | `utils/feature_scaler.py:36-126`, applied at `hydranet_manager.py:176-177`, before any cut | whole frame | **No.** It applies `log1p`, `asinh` or identity (`utils/config_initializer.py:19-23`); "fit" only sets a flag (`feature_scaler.py:123`). | No effect. **Checked** by reading: no statistic is stored. The name `fit_transform` suggests otherwise. |
| B2 | Binary targets | `utils/data_fetcher.py:189-199` | whole frame | No. `value > threshold`, the threshold is a config constant. | No effect. **Checked.** |
| B3 | Curriculum maxima | `utils/curriculum.py:62-77`, from `training_engine.py:1573` | **whole frame, never cut**: calibration 121–504, validation 121–552 | **Yes**: one number per target, the largest count of active months in any cell | Steers which windows are drawn (threshold = ratio × maximum, `curriculum.py:107`). Bound ≤ 14% inflation (N3). Real size unknown; test given in N3. |
| B4 | Sampler activity | `utils/volume_sampler.py:126, 136-137` | the cut frame: 121–468 in calibration | Yes: a count per cell, used to choose where windows are placed | Same months as #695, nothing beyond. Recomputed on every window (a full count over the cut frame each time — a cost, not a leak). **Checked.** |
| B5 | Window contents | `utils/volume_sampler.py:88` | the cut frame, every month of it, in every window | this *is* the training data | This is #695 itself: every window spans all 348 months (`training_engine.py:1577-1579`; ADR-025 §4), so each of the ~900 windows contains months 457–468. **Checked.** |
| B6 | BN recalibration after training | `training_engine.py:1472-1503`, called at `:1930-1937` | windows from the same sampler → the cut frame | Yes: the running mean and variance of every BN layer, saved in the artefact | Inherits #695 (12 of 348 time steps, 3.4%, are test months). Size not measured. **Inferred.** Test: recompute the buffers from windows cut at 456 and compare the buffers and the gate-logit spread. |
| B6b | — same, a second observation | `training_engine.py:1490-1492` | — | — | The recalibration asks the planner for lessons 0…29 (`planner.get_lesson(w)`), which are all at the curriculum's highest threshold: with the production values the ratio stays at 0.665 until step 214 (simulation: ratios at steps 0, 29, 213 = 0.665). So the saved BN statistics come from windows around the busiest cells, while forecasts run on the whole grid. Not a month-range issue and not a claim that it is wrong (the fix was validated, **Read**: `training_engine.py:1479-1480`); recorded because it is a statistic computed on a chosen subset. |
| B7 | `bn_recal_from` mode | `training_engine.py:1562-1567`, lesson loop | the cut frame | as B6 | as B6 |
| B8 | Static channels | `utils/static_channels.py:53-69`; `utils/volume_handler.py:256-336` | geometry only (row and column position); a data-backed one must be constant per cell or the build fails (`volume_handler.py:308-321`) | No | No effect. And none is in use: 30 of 37 configs set `static_channels: []`, the other 7 do not set it. **Checked.** |
| B9 | Classification-head bias start | `training_engine.py:98-100`, `:57-81` | none at run time: the constant −7.0 from config (37 of 37) | No (in code) | No effect in code. Where −7 came from (which months' event rate) is not recorded in the code; the docstring says "logit(event_rate)" (**Read**). Cannot be checked from here. |
| B10 | Loss constants: `loss_class_pos_weight`, `gate_threshold`, `qs99_tau`, event threshold | config constants; `training_engine.py:1261-1279` | none at run time | No | No effect in code. Same caveat as B9 for how the values were chosen. |
| B11 | Feedback clamp ceiling | `utils/hydranet_inference.py:251, 554-597` | none: `feedback_clamp_log1p` from config; not set in `purple_alien` or `heavy_freighter` | No | Not active in the two configs I read. **Checked** for those two only. |
| B12 | Point-body supervision mask and decay mask | `training_engine.py:677-691` | the window, including months after the current step | No statistic kept; it decides which cells are scored | Off by default (`body_supervision="all"`, `decay_gate_weight=0`). Inherits #695 when on. **Checked.** |
| B13 | Multi-task loss weights | `training_engine.py:117-126` | learned by the optimiser from the windows | learned | Inherits #695. Production freezes them (**Read**: comment at `training_engine.py:1737`). |
| B14 | Diagnostics: stage 1–3 plots, the sniffers, training forensics | `hydranet_manager.py:165, 180, 192`; `utils/data_sniffer.py`; `training_engine.py:1695-1700` (passes the uncut handler to a plot) | whole frame | No | Nothing is fed back to the model. The plots do show test months to whoever looks at them. **Checked.** |
| B15 | `DATA_LOG_MAX = 12.1` | `utils/rollout_diagnostics.py:23` | "log1p of the largest observed count" (**Read**) — a global maximum typed in as a constant | — | Used only by a test and a script (`command grep`), not on the training or forecast path. |

**During evaluation and forecasting** (`hydranet_manager.py:375-391`): the scaler again learns nothing; the handler is built to the test end, but the rollout reads real data only up to the origin (`utils/hydranet_inference.py:1237-1247`) and feeds its own output afterwards. The diagnostic options that read real future months (`use_real`, `wrong_month`, …) are off unless a research driver sets them (`utils/inference_orchestrator.py:94`). `tests/test_temporal_causality_audit.py:94-120` poisons future months and checks the forecast does not change. **Checked.** So the leak is in training only. There is no matching "poison the test months and check training never reads them" test.

---

# (c) What pins the current behaviour

**Answer first.** Two tests, four contract documents and one validator docstring state the buggy cut as intended behaviour. No test anywhere asserts *which months* training used. Every test that trains a model does so on a hand-built handler in which all months are training months, or replaces the sampler with a mock; the single test of the manager's training entry point replaces the whole data pipeline and the whole training function.

## c.1 Tests that assert the cut or a silent fallback

| Test | Data | What it asserts | Would it notice wrong training months? |
|---|---|---|---|
| `tests/test_volume_sampler.py:82-87` `test_green_train_volume_excludes_horizon` | real small array, 10 months numbered 500–509, no mocks | `train_vh.shape[0] == T - 3` | **No.** It pins the rule "length shrinks by `len(steps)`". It never reads the month channel it set up, and has no partition. It will fail when the rule is fixed. |
| `tests/test_volume_sampler.py:128-132` `test_beige_empty_steps_returns_full_volume` | same | `steps=[]` → the whole frame is the training volume | No. It pins the silent fallback H1b. |
| `tests/test_volume_sampler.py:373-389` `test_max_dim_produces_single_valid_window` | same | a full-grid window equals `get_train_volume()` | No. It compares the sampler with itself. |
| `tests/test_lifecycle_integration.py:403-429` `test_missing_partition_key_falls_back_gracefully` | real small frame (12 months), `DataFetcher` and `ModelArtifactFetcher` patched | a run type missing from the table → exactly one origin | No. It pins the silent fallback H7b, which a real run cannot reach. |
| `tests/test_lifecycle_integration.py:431-457` `test_no_partition_dict_at_all_uses_single_origin` | same | no table at all → one origin | No. Same. |
| `tests/test_lifecycle_integration.py:358-392` `test_calibration_and_validation_use_different_origins` | same | the two run types give different numbers of origins | No. Evaluation side only. |
| `tests/test_curriculum_integration.py:103-113` `test_subject_maxima_discovery` | real small handler | maxima are taken over the handler it is given | No. Pins B3's population only in the sense that the planner uses whatever it receives. |
| `tests/test_utils_orchestration.py:23-38` | plain integers | fewer origins when data is short; `[]` when too short | No. Pins the two silent outcomes of H10. |
| `tests/test_falsification_identical_window_selection.py:108-110, 156-158`, `tests/test_falsification_sensitivity_attribution.py:109-111, 158-160, 214-216`, `tests/test_falsification_two_phase_divergence.py:112-114, 163-165` | real small handlers | — | No. Each **re-implements the rule** (`slice_time(0, T - steps_len)`) instead of calling the sampler: seven more copies of the cut, in three test files. |
| `tests/train/test_body_training_loop.py` with `tests/golden/body_loop_golden.json` | real small handler, 5 months | final weights equal a recording (exact only on the recording machine, **Read**: file docstring) | No month assertion. But the recorded weights depend on which months the windows contain, so a fix may change them without the test saying why (**Inferred**; depends on how the fix treats a handler with no partition). |

All rows **Checked** by reading the test bodies. Collection only was run (`pytest --collect-only`: 29 tests in `test_volume_sampler.py`, `test_lifecycle_integration.py`, `test_utils_orchestration.py`); no test was executed.

## c.2 Every test that drives training, and whether the cut is real

"Drives training" = calls `training_loop`, `train_model_artifact` or `HydranetManager._train_model_artifact`. **Checked** by `command grep` and reading the set-up of each.

| File | Sampler | Handler | `steps` | Notices wrong months? |
|---|---|---|---|---|
| `tests/test_manager_memory_hygiene.py:106-126` — the **only** call of `_train_model_artifact` in the suite | never built | `MagicMock` | — | No: `_run_data_pipeline`, `ConfigInitializer`, `train_model_artifact`, `VisualDiagnostics` are all patched; it asserts one call was made |
| `tests/test_train_loop.py:192-207, 246-261` | `MagicMock` (`get_batch` returns the whole toy handler; `get_train_volume` returns a `MagicMock`) | real, hand-built | — | No: the cut is bypassed |
| `tests/test_degenerate_configs.py:132-150` | `MagicMock`, same pattern | real, hand-built | `[1]` | No |
| `tests/test_optimization_gate.py:110-117` | `MagicMock` (`get_train_volume` returns the handler uncut) | real, hand-built | `[1]` | No |
| `tests/train/test_sidecar_records_the_loss.py:31-34` | not reached (`training_loop` patched) | `MagicMock` | — | No |
| `tests/test_sweep_and_hardening_gates.py:69-126` | not reached (`make`/`training_loop` patched) | `MagicMock` | `[1]` | No |
| `tests/test_lifecycle_integration.py:139-202` | real | real, hand-built, months 100–105; **not** the frame the manager would build | `[1]` | No: trains on a handler made for the purpose, then evaluates through the manager on a different frame — the join between the two is exactly what is skipped |
| `tests/test_training_engine.py`, `tests/test_trajectory_log_end_to_end.py`, `tests/test_bn_recalibrate.py`, `tests/test_onset_bias_init.py`, `tests/test_reproducibility_gate.py`, `tests/test_wandb_train_run_lifecycle.py`, `tests/train/test_backward_gate.py`, `tests/train/test_bn_recal_augmentation.py`, `tests/train/test_bn_recal_matches_inference_regime.py`, `tests/train/test_body_training_loop.py`, `tests/train/test_gradient_health.py`, `tests/train/test_input_noise_wiring.py` | real | real, hand-built; no frame, no partition | `[1]`, `[1, 2]` or `[1, 2, 3]` | No: they assert losses, weights, files, BN buffers — never a month |

**What is missing, stated as an observation:** no test builds a frame that runs to a test end, hands it to training the way the manager does, and reads back the last month a training window contained. With `steps` of 1–3 and no partition, "cut by `len(steps)`" and "cut at the train end" cannot be told apart by any existing test.

## c.3 Every `MagicMock` standing in for the sampler, the handler or the fetcher on the training path

| Stand-in for | Where |
|---|---|
| `VolumeSampler` | `tests/test_train_loop.py:192-193, 202`; `:246-247, 256`; `tests/test_degenerate_configs.py:132-133, 142-145`; `tests/test_optimization_gate.py:111, 117` |
| `CurriculumLearner` | `tests/test_train_loop.py:196, 203-206`; `:250, 257-260`; `tests/test_degenerate_configs.py:136, 146-149`; `tests/test_optimization_gate.py:110` |
| `VolumeHandler` (class patched, `from_df` returns a `MagicMock` with `shape = (10, 10, 1, 12)`) | `tests/test_manager_memory_hygiene.py:83, 90-92`; `tests/test_data_pipeline_extraction.py:86, 100-102` |
| handler object handed to training | `tests/test_manager_memory_hygiene.py:123` (the pipeline's return value is three `MagicMock`s); `tests/train/test_sidecar_records_the_loss.py:34`; `tests/test_sweep_and_hardening_gates.py:94, 108` |
| `DataFetcher` (class patched; returns a real small DataFrame unless noted) | `tests/test_manager_memory_hygiene.py:80`; `tests/test_data_pipeline_extraction.py:83`; `tests/test_pipeline_integration.py:97, 220`; `tests/test_lifecycle_integration.py:227, 258, 287, 340, 378, 419, 447`; `tests/test_falsification_end_to_end_claim.py:206`; `tests/test_manager_integration_local.py:129` (bare patch) |
| `FeatureScaler` | `tests/test_manager_memory_hygiene.py:81`; `tests/test_data_pipeline_extraction.py:84`; `tests/test_pipeline_integration.py:96, 219` |
| `DataSniffer` | `tests/test_manager_memory_hygiene.py:82`; `tests/test_data_pipeline_extraction.py:85`; `tests/test_pipeline_integration.py:218`; `tests/test_lifecycle_integration.py:260`; `tests/test_manager_integration_local.py:180`; `tests/test_falsification_end_to_end_claim.py:207` |
| the whole data pipeline (`_run_data_pipeline`) | `tests/test_manager_memory_hygiene.py:110, 132`; `tests/test_evaluate_sweep.py` (`mock_pipeline`, `:137, 169`) |
| `train_model_artifact` / `training_loop` | `tests/test_manager_memory_hygiene.py:113-116`; `tests/train/test_sidecar_records_the_loss.py:33`; `tests/test_sweep_and_hardening_gates.py:77-84` |
| `get_rolling_origin_indices` | `tests/test_manager_memory_hygiene.py:137-140` |

**Checked** (`command grep` for `MagicMock` and `patch(` in each file, then read). The partition-bound test `tests/test_data_pipeline_extraction.py:127-137` runs with fetcher, scaler, sniffer and handler all mocked; it checks that a DataFrame with months ≤ 5 reached a mock.

## c.4 Documents, docstrings and comments that state the cut or a fallback as intended

| Where | Text | What it pins |
|---|---|---|
| `docs/CICs/VolumeSampler.md:31` | "Provides `get_train_volume()` to slice off the test horizon from the global volume" | the cut removes "the horizon", not "the test set" |
| `docs/CICs/VolumeSampler.md:37` | "Requires a reference to the complete training `VolumeHandler`" | assumes the handler holds only training data |
| `docs/CICs/VolumeHandler.md:79` | `train_vh = handler.slice_time(0, total_t - len(steps))` under "Examples of Correct Usage" | the rule, shown as the correct idiom |
| `docs/ADRs/active/025_spatiotemporal_invariance_and_scale.md:32` | "must always use `history.slice_time(0, total_t)` (minus the test horizon)" | the rule, as a law |
| `docs/ADRs/active/078_horizon_selection_for_emission.md:41-43` | "only its *length* is consumed — by the training-window slice, by a checksum … and by the reproducibility record" | states that the length of `steps` decides the training window |
| `views_hydranet/utils/config_initializer.py:1199-1203` (validator docstring) | "only the list's LENGTH is read — by the training-window slice, …" | same, inside the code |
| `views_hydranet/utils/volume_sampler.py:59` (docstring) | "Slices off the test horizon while preserving the Ledger." | same |
| `docs/CICs/CurriculumLearner.md:38` | "Needs the absolute maximum observed intensity for every subject in the volume" | maxima over the whole volume (B3) |
| `docs/ADRs/active/011_curriculum_and_training_topology.md:25` | difficulty is "relative to the specific subject's maximum observed intensity" | same, without saying over which months |
| `views_hydranet/manager/hydranet_manager.py:389-390` (code, no comment) and `tests/test_lifecycle_integration.py:404-405, 432-433` (test docstrings) | "the code falls back to num_windows=1"; "getattr fallback returns {} and num_windows=1" | the silent fallback H7b, described by its tests as the intended behaviour |
| `docs/CICs/InferenceOrchestrator.md:92, 95` | `origins=[400, 412, 424]` | the example passes what look like month numbers; the code takes positions in the handler (`hydranet_manager.py:377, 391`) |
| `docs/specs/evaluation_concepts.md:37, 47` | "The training window is then rolled forward one month … these 12 overlapping forecast sequences" | stale: the code trains once and uses 13 origins |
| `views_hydranet/train/training_engine.py:309` against `:585, :790, :1646, :1776` and `config_initializer.py:1103` | "a training window is 348 steps" against "~383 steps" (five places) | the code's own comments disagree about the length of a training window. 348 = 384 − 36 is the buggy calibration cut. 383 = 384 − 1 would be the calibration frame with **no** cut. Neither is the intended 336 (121–456). |

All **Checked** by reading the cited lines. Hypothesis for the last row (**Inferred**): the "~383" figure was computed from the frame length rather than measured in a run. Test: log `seq_len` at `training_engine.py:1578` in one calibration run; the code path gives 348.

**Outside the four flows, for the record.** Two research scripts under `reports/` re-implement or call the cut (`reports/2026-10-18_gate_underdispersion_prereg/results/e6c_power.py`, `…/e7_bn_window_screen.py`), and 127 Python files under `reports/` contain one of the literals 456, 457, 468, 504 (`command grep -rlE`, a pattern count — I did not read them, and some matches will be unrelated numbers). `reports/2026-08-15_rollout_ruler_trust_dossier/tools/rescore_v2.py:52` and `mde.py:52` hard-code `CLIM_ANCHOR = 456`, pinned by `tests/test_rollout_ruler_trust.py:461`.

---

# (d) Readability survey against STANDARD.md

Observations only. No layout is designed here and no abstraction is recommended; "smallest change" entries are the one local edit that would most help a reader of that file.

## d.1 The reading order today: config → data → training → saved model → evaluation / forecast

Starting point: the script a researcher runs for a calibration run with training and evaluation, `models/purple_alien/main.py`. Each row is one place he must open. "Must already know" lists what is not visible at that point. All rows **Checked** at the cited lines.

| Step | Repository | Open | What happens there | Must already know (not visible at this point) |
|---|---|---|---|---|
| 1 | views-models | `models/purple_alien/main.py:22-30` | builds `HydranetManager`, calls `execute_single_run` | `execute_single_run` is not in views-hydranet; it is inherited from another repository |
| 2 | views-pipeline-core | `managers/model/model.py:1026-1099` `execute_single_run` | validates, fetches data, runs the tasks | the five config files were already loaded in `__init__` (`:208-230`), including the partition table into `self._partition_dict` (`:214`) |
| 3 | views-models | `configs/config_partitions.py:11-49` | the partition table | `generate()` is called with no argument (`script_config.py:88-89`), so `steps=36` is the default, not the model's `steps` |
| 4 | views-pipeline-core | `managers/configuration/configuration.py:465-491` | merges partition table + hyper-parameters + maturity + meta + runtime into one dictionary | **hidden state:** `self.configs` is a property that re-merges on every read (`model.py:408-410`); assigning to it does not replace it, it adds a runtime layer (`model.py:412-413`). The partition table lands inside it under the run-type names. The docstring describes another shape (`configuration.py:506-508`) |
| 5 | views-pipeline-core | `model.py:1216-1300` → `modules/dataloaders/dataloaders.py:797-958` → `data/partitions.py:69-94` | fetches the frame and writes it to `data/raw/` | **the frame runs to the test end.** Nothing in views-hydranet says so. The path is stored on the manager as `_cached_data_path` (`model.py:1287`) |
| 6 | views-pipeline-core | `model.py:1164-1214`, `:1304-1349` | opens the Weights & Biases run, calls the hook `_train_model_artifact` | **steered from elsewhere:** the HydraNet method is a hook called by its parent (explained only in a comment, `hydranet_manager.py:259-263`) |
| 7 | views-hydranet | `manager/hydranet_manager.py:264-299` `_train_model_artifact` | validates config, runs the data pipeline, calls training | — |
| 8 | views-hydranet | `utils/config_initializer.py:1849-1872` (and the schema at `:201-1846`) | validates the dictionary, returns a dictionary | the file name does not say that the 1,650-line schema `HydraNetConfig` lives here; unknown keys pass (`extra = "allow"`, `:1846`), which is how the partition table rides through unnoticed |
| 9 | views-hydranet | `manager/hydranet_manager.py:100-214` `_run_data_pipeline` | fetch → standardise → sniff → scale → handler | 38 lines of code inside 115 lines; the variable is called `handler` and the docstring calls it "the history volume" (`:111`); in training it holds train **and** test months |
| 10 | views-hydranet | `utils/data_fetcher.py:36-64, 66-151, 155-205` | reads the parquet file, drops ocean rows, derives the binary targets | which file is read was decided in step 5 |
| 11 | views-hydranet | `utils/data_sniffer.py:46-158` | checks the frame and, later, that the handler matches the frame | it checks frame against handler, never frame against partition |
| 12 | views-hydranet | `utils/feature_scaler.py:36-126` | applies log1p / asinh | **a name that does not say what it holds:** `fit_transform` fits nothing |
| 13 | views-hydranet | `utils/volume_handler.py:106-363` `from_df` | DataFrame → array `[month, row, column, channel]` | the month numbers are stored in channel 0 of the array, so the handler *knows* every month — but offers only `slice_time(start_idx, end_idx)` by position (`:559-597`) |
| 14 | views-hydranet | `train/train_model.py:41-64` | calls `make` and `training_loop` | — |
| 15 | views-hydranet | `train/training_engine.py:84-128` `make` → `utils/utils.py:20-190` → `architectures/registry.py` → the architecture file; `body/` | builds model, loss, optimiser | `utils/utils.py` is where the model, the loss and the optimiser are chosen; the file name gives no hint |
| 16 | views-hydranet | `train/training_engine.py:1506-1970` `training_loop` | the lesson loop | the parameter is `handler`. The function never states which months it trains on. Sampler and planner are built from the same uncut handler on adjacent lines (`:1571, :1573`) |
| 17 | views-hydranet | `utils/volume_sampler.py:58-65, 118-144` | **the cut**, and window extraction | the cut is an 8-line method of a class named for window sampling, called again on every window (`:126`). **A name that does not say what it holds:** `steps` is a list used only for its length; `time_steps` is the same number |
| 18 | views-hydranet | `utils/curriculum.py:24-77, 96-113` | thresholds | it received the uncut handler in step 16 |
| 19 | views-hydranet | `train/training_engine.py:1147-1429` `train` → `:609-1099` `_process_sequence` | one window: forward pass and loss | 283 + 491 lines |
| 20 | views-hydranet | `train/train_model.py:65-131` | saves weights, a config sidecar and a checksum | **the saved model does not record its training months** |
| 21 | views-pipeline-core | `model.py:1351-1606` `_execute_model_evaluation` | builds the sink, calls the streaming hook | which of the two evaluation methods runs depends on `prediction_format` in the config (`:1414`) |
| 22 | views-hydranet | `manager/hydranet_manager.py:615-644` → `:301-315` → `utils/model_artifact_fetcher.py:113-205` | loads the latest artefact for the run type | "latest for the run type" is resolved in pipeline-core's path manager |
| 23 | views-hydranet | `manager/hydranet_manager.py:317-406` `_setup_evaluation` | data pipeline again (now with a bound), origins | **hidden state:** `_partition_dict` was set by the parent in step 2 and is read with `getattr(…, {})` (`:381`). `eval_type` is not the run type (the docstring spends nine lines warning about it, `:333-342`). An **origin is a position in the array, not a month number** |
| 24 | views-hydranet | `utils/utils_orchestration.py:7-41` | origin positions | — |
| 25 | views-hydranet | `utils/inference_orchestrator.py:449-532` → `:295-364` | per origin: predict, align, wrap, un-scale, assemble | **steered from elsewhere:** eight attributes on this object are set or overridden by research drivers after it is built (`:51-110`). Whether a run is an evaluation or a forecast is decided by arithmetic (`:332-346`), not by a flag |
| 26 | views-hydranet | `utils/hydranet_inference.py:1439-1619` → `:1064-1437` `predict` | the rollout | the forecast length is read under two names (`:1122`, `:1486`); 90 lines of mostly diagnostic set-up precede the loop (`:1146-1236`) |
| 27 | views-hydranet | `utils/prediction_frame_assembler.py:34-92` | array → PredictionFrame | — |
| 28 | views-pipeline-core | `model.py:1438-1483`, `:1555-1584` | writes each origin, computes metrics | — |
| 29 (forecast) | views-pipeline-core → views-hydranet | `model.py:1608-…` → `hydranet_manager.py:646-663` → `:375-377` → `utils/volume_handler.py:599-644` | same engine, one origin = the last row | the forecast uses whatever `forecasting_model_*.pt` is newest; nothing ties its training months to this frame |

**Counts (Checked by counting the table).** To follow one calibration run from the config to a saved model: **20 steps across three repositories, touching 19 different files** (not counting `body/`); the cut is at step 17. Evaluation adds 8 steps and 5 more files. Steps that need knowledge not visible on the page: 23 of 29.

**The three that matter most for #695** (**Inferred** from the table): step 5 (the frame's range is decided in another repository and not restated), step 9/16 (the object is called `handler` and "history" while holding test months), step 17 (the boundary between training and test data is an unnamed side-job of the window sampler, keyed on a variable whose name says "steps").

## d.2 The eight files over 500 lines

Comment share was measured with Python's tokenizer and syntax tree: "comment" = lines holding only a `#` comment; "docstring" = lines inside a module, class or function docstring. Package total for comparison: 17,448 lines = 9,917 code + 2,139 comment + 3,504 docstring + 1,888 blank, i.e. **32.3% of all lines, 36.3% of non-blank lines, are comments or docstrings.** **Checked.**

The owner's suspicion — long warning comments bury the code — is **confirmed for four of the eight** (training engine, inference, manager, orchestrator) and not for the other four.

| File (lines) | Comments + docstrings: share of all lines / of non-blank | Long comment blocks (≥ 8 lines) | Mentions of a ticket, risk or ADR number |
|---|---|---|---|
| `train/training_engine.py` (1,970) | 39.0% / 42.6% | 17 blocks, 235 lines; longest 39 lines at `:974` | 146 |
| `utils/config_initializer.py` (1,872) | 27.9% / 30.1% | 5 blocks, 46 lines | 187 |
| `utils/hydranet_inference.py` (1,619) | 35.5% / 37.8% | 9 blocks, 98 lines | 93 |
| `utils/visual_diagnostics.py` (1,370) | 18.2% / 20.8% | 1 block, 17 lines | 23 |
| `utils/volume_handler.py` (876) | 15.2% / 17.6% | 1 block, 10 lines | 37 |
| `architectures/HydraBNrecurrentUnet_06_LSTM4.py` (755) | 23.8% / 26.3% | 2 blocks, 23 lines | 22 |
| `manager/hydranet_manager.py` (671) | 41.4% / 45.8% | 3 blocks, 33 lines (plus docstrings: 176 lines) | 34 |
| `utils/inference_orchestrator.py` (532) | 31.4% / 34.3% | 2 blocks, 17 lines | 34 |

Inside single functions the ratio is starker (**Checked**, same measurement): `_run_data_pipeline` is 115 lines of which 38 are code and 60 comment or docstring; `_write_emission_manifest` is 106 lines, 42 code, 63 comment or docstring; `training_loop` is 465 lines, 256 code, 162 comment or docstring; `_process_sequence` is 491 lines, 288 code, 179 comment or docstring. Most long blocks narrate a past incident ("this used to …", "an earlier version …") rather than say what the next lines do.

### `train/training_engine.py` — verdict: **hard to read**

| Lines | Job |
|---|---|
| 57-128 | start values for the classification heads; `make` (build model, loss, optimiser) |
| 131-149 | channel index bookkeeping |
| 152-175 | a switch that stops BN statistics updating during one forward pass |
| 178-267 | helpers for the optional per-lesson trajectory CSV |
| 270-338 | input-noise experiment; re-attaching static channels |
| 347-465 | two optional penalties (decay gate, structure) |
| 468-606 | scheduled-sampling feedback helpers and a gradient clip hook |
| 609-1099 | `_process_sequence`: one window, forward and loss (491 lines) — also holds scheduled sampling, input noise, the pushforward step, both penalties and forensics |
| 1102-1144 | a bundle of training objects |
| 1147-1429 | `train`: one window end to end, including a second diagnostic forward pass for a plot (`:1301-1403`) |
| 1432-1503 | BN recalibration |
| 1506-1970 | `training_loop` (465 lines): set-up, a load-and-recalibrate mode, sampler and planner, scheduled sampling, trajectory CSV, the lesson loop, the backward gate, health checks, plots, gradient audit, clipping, optimiser step, Weights & Biases logging, BN recalibration, weight audit |

Twelve jobs. The three functions that are the training itself (`training_loop`, `train`, `_process_sequence`) are 1,239 lines, of which 714 are code. **Smallest change that would help most:** in `training_loop`, reduce the five incident narratives (`:1603-1613`, `:1628-1639`, `:1730-1743`, `:1797-1813`, `:1918-1929`) to one line each with the issue number. No code moves; the lesson loop then fits on about three screens.

### `utils/config_initializer.py` — verdict: **fine as it is** (one job, misleading file name)

| Lines | Job |
|---|---|
| 19-23 | `TRANSFORMS`, the table of scaling functions (imported by `feature_scaler.py:15`) |
| 25-199 | lists of allowed and removed setting values, with their check functions |
| 201-549 | `HydraNetConfig`: the fields |
| 551-1846 | `HydraNetConfig`: 48 validators (counted by decorator), each self-contained, and dictionary-style access (`:1771-1787`) |
| 1849-1872 | `ConfigInitializer`: a 24-line wrapper |

One job (the configuration schema), written flat, each validator readable alone. Its length comes from the number of settings, not from tangling. The one thing a reader cannot guess: the schema lives in a file named after the wrapper. It is imported by 13 package files and 50 test files, so renaming is not free. **Smallest change:** none needed for #695.

### `utils/hydranet_inference.py` — verdict: **one job too many**

| Lines | Job |
|---|---|
| 33-77 | seed namespaces, a ceiling for diagnostic buffers |
| 84-177 | the recurrent-state clamp |
| 187-515 | `__init__` (329 lines): option checking, mostly for diagnostic options |
| 517-597 | emit-family check, feedback clamp |
| 599-924 | **research diagnostics**: feedback transforms, feedback statistics, gate-structure probe, anchor roll, driver roll, body-mean dump (326 lines) |
| 926-1029 | how a forecast value and a fed-back value are formed (production) |
| 1031-1062 | a plot |
| 1064-1437 | `predict`: the rollout for one posterior sample (374 lines) |
| 1439-1619 | `generate_posterior_samples` |

Two jobs share the class: the production rollout, and a bench of experimental interventions on it. **Smallest change that would help most:** inside `predict`, lift the set-up at `:1146-1236` (90 lines, almost all of it conditional on diagnostic options) into one private method, so the function opens on the loop at `:1237`.

### `utils/visual_diagnostics.py` — verdict: **fine as it is**

One job: plots. Ten `biopsy_*` methods (`:106-1090`) and shared drawing helpers (`:1092-1370`). Not on the path that decides any number. `biopsy_tensor` (`:268-303`) has no caller in the package (`command grep`).

### `utils/volume_handler.py` — verdict: **fine as it is**

| Lines | Job |
|---|---|
| 15-103 | layout labels, metadata, constructor |
| 106-363 | `from_df` (258 lines): column roles, index arithmetic and bounds guards, static-channel classification and checks, fill, flip, derivations |
| 365-557 | to tensor; wrap predictions; collapse samples to a point |
| 559-709 | slice in time, extend in time, reorder axes, flip |
| 712-788 | read-only properties |
| 790-876 | derived channels; axis lookup |

One concept (the array with its labels). Two observations, neither a reason to change it now: the same 12-argument "copy myself" block appears five times here and once each in `volume_sampler.py:98-112` and `feature_scaler.py:247-261`; and time can be sliced only by position, which is why every caller does month arithmetic of its own (section a).

### `architectures/HydraBNrecurrentUnet_06_LSTM4.py` — verdict: **fine as it is**

One class, one concept: `__init__` (`:67-511`, layer declarations for four memory cells and six heads spelled out), `forward` (`:533-716`), dropout and state helpers (`:718-755`). Long because nothing is generated in loops, which also makes it directly readable.

### `manager/hydranet_manager.py` — verdict: **one job too many**, and the place where comments bury code most

| Lines | Job |
|---|---|
| 53-87 | a small result bundle; labelling targets for the manifest |
| 100-214 | `_run_data_pipeline` |
| 216-257 | constructor, actuals hook, head-count check |
| 264-299 | training entry point |
| 301-315 | load a model |
| 317-406 | evaluation set-up: bound, origins |
| 408-480 | **reading git state of two repositories** |
| 482-587 | **writing the emission manifest** |
| 589-671 | four entry points: evaluate, evaluate streaming, forecast, sweep |

Git provenance and the manifest writer (`:408-587`) are 180 of the 671 lines (27%) and are a different job from running the model. **Smallest change that would help most:** in `_run_data_pipeline`, cut the two incident narratives (`:133-142` and `:194-208`) to one line each. That function is where the #695 join sits, and it would then read as its docstring's seven steps on one screen.

### `utils/inference_orchestrator.py` — verdict: **one job too many**

| Lines | Job |
|---|---|
| 35-123 | constructor: eight attributes that outside drivers set or override, each with its history |
| 126-293 | manifest bookkeeping: months of a window, per-horizon row counts, the origin record (168 lines, 32%) |
| 295-364 | the per-origin pipeline (the core, 70 lines) |
| 366-447 | batch loop |
| 449-532 | streaming loop — the same loop, the same 14-argument construction (`:395-408` and `:477-490`) |

The core is clear. **Smallest change:** none needed for #695. Observation: any change to the loop has to be made twice.

## d.3 The other 56 files

Verdicts here come from each file's outline (top-level names, docstring, size, comment share) and from the lines cited elsewhere in this report — **not** from a line-by-line read, except for the files marked †, which I read in full. No change is proposed for a file marked fine.

| Path (under `views_hydranet/`) | Lines | Job | Verdict |
|---|---|---|---|
| `train/train_model.py` † | 139 | call `make` and `training_loop`; save weights, sidecar, checksum | fine. Records no training months |
| `utils/volume_sampler.py` † | 144 | cut the training volume; pick and extract windows | **one job too many**: the train/test boundary is an 8-line side-job of the window sampler (H1) |
| `utils/curriculum.py` † | 113 | threshold schedule and target rotation | fine as code; is handed the uncut handler (N3) |
| `utils/utils_orchestration.py` † | 41 | one function: evaluation origin positions | fine as code; **the name says nothing** |
| `utils/utils.py` | 226 | choose and build model, loss, optimiser; weight start values; a log call | **the name says nothing** about the most consequential factory functions in the package |
| `utils/utils_logging.py` | 227 | console reports | fine; prints a wrong start threshold (N2); `log_ingestion_report` has no caller in the package |
| `utils/utils_device.py` | 23 | pick CPU or GPU | fine |
| `utils/data_fetcher.py` † | 205 | read the cached frame; fix the index; drop ocean; derive binary targets | fine; carries a stale fallback file name (H19) |
| `utils/data_sniffer.py` | 465 | checks on the frame and on handler-versus-frame | fine |
| `utils/feature_scaler.py` † | 262 | apply and invert log1p / asinh | fine; "fit" is a misnomer; takes its function table from `config_initializer.py` |
| `utils/static_channels.py` † | 69 | row/column position channels | fine |
| `utils/grid_naming.py` | 62 | old and new name of the grid id column | fine |
| `utils/sampling_strategies.py` † | 106 | four ways to pick a window anchor | fine |
| `utils/model_artifact_fetcher.py` | 210 | load weights, verify checksum, rebuild from sidecar | fine |
| `utils/prediction_frame_assembler.py` | 229 | array → PredictionFrame | fine |
| `utils/integrity_guardian.py` | 89 | stop on NaN or infinity | fine |
| `utils/disk_guard.py` | 121 | refuse a run that will not fit disk or memory | fine |
| `utils/scheduled_sampling.py` | 101 | schedule for feeding back predictions in training | fine |
| `utils/warmup_decay_lr_scheduler.py` | 14 | learning-rate schedule | fine |
| `utils/body_supervision.py` | 94 | which cells the point body is scored on | fine |
| `utils/count_target_bridge.py` | 54 | log1p targets → counts | fine |
| `utils/mtloss.py` | 73 | multi-task loss weighting | fine |
| `utils/focal_loss.py` | 64 | focal loss | fine |
| `utils/weighted_bce_loss.py` | 51 | weighted classification loss | fine |
| `utils/listwise_level_loss.py` | 269 | ranking loss | fine |
| `utils/training_forensics.py` | 371 | per-lesson statistics for plots | fine (diagnostic) |
| `utils/feedback_field_transforms.py` | 291 | experimental changes to the fed-back field | fine as a file; research code living beside production |
| `utils/correlated_bernoulli.py` | 141 | spatially correlated sampling (experiment) | same |
| `utils/gate_field_structure.py` | 155 | spatial-structure statistics of the gate (experiment) | same |
| `utils/rollout_diagnostics.py` | 77 | free-running rollout probe, used by a test and a script | same; holds a typed-in data maximum (B15) |
| `architectures/registry.py` | 82 | name → architecture class | fine |
| `architectures/locked_dropout.py` | 77 | dropout with a mask held over a rollout | fine |
| `architectures/anti_aliased_pool.py`, `dual_stream.py`, `dynamic_skip.py`, `shallow_pool.py`, `upsample_interp.py`, `wide_memory.py` | 78, 55, 89, 61, 277, 40 | six architecture candidates from one comparison, one per file | fine |
| `distributions/base.py`, `registry.py`, `nb_core.py`, `negative_binomial.py`, `truncated_negative_binomial.py`, `mixture_negative_binomial.py`, `family_loss.py`, `composition.py`, `sampling.py`, `__init__.py` | 79, 106, 167, 103, 228, 147, 40, 78, 91, 16 | output distributions: one concept per file | fine; the clearest folder in the package |
| `body/bodies.py`, `body/vocabulary.py`, `body/__init__.py` | 321, 125, 4 | the regression bodies and the one setting that names them | fine |
| `infrastructure/emission_manifest.py` | 336 | the record of what an evaluation emitted | fine |
| `infrastructure/coverage.py` | 185 | read a model's declared spatial coverage | fine |
| `infrastructure/pod_preflight.py` | 315 | check the installed package against a config before renting a machine | fine |
| `infrastructure/reproducibility_gate.py` | 161 | lock random seeds; a config completeness check | fine; `audit_manifest` has no caller in the package (`command grep`) |
| `infrastructure/__init__.py`, `views_hydranet/__init__.py` | 0, 36 | package markers | fine |

**Summary:** of 64 files, 8 exceed 500 lines; of those, 4 are fine as they are. Of the other 56, one has a job too many (`volume_sampler.py`) and two have names that hide what they do (`utils.py`, `utils_orchestration.py`). The rest are small, single-purpose files.

## d.4 Is `views_hydranet/utils/` a dumping ground?

**Yes.** It holds 34 of the package's 64 files and 10,616 of its 17,448 lines (60.8%). **Checked** (`wc -l`). The other folders: `train/` 2 files, `manager/` 1, `architectures/` 9, `distributions/` 10, `body/` 3, `infrastructure/` 5.

Unrelated things that live side by side in `utils/`:

| Kind of thing | Files |
|---|---|
| Data: reading, checking, scaling, the array and its channels | `data_fetcher.py`, `data_sniffer.py`, `feature_scaler.py`, `grid_naming.py`, `static_channels.py`, `volume_handler.py` |
| Training data selection (where the cut lives) | `volume_sampler.py`, `sampling_strategies.py`, `curriculum.py` |
| The configuration schema | `config_initializer.py` |
| Losses and loss helpers | `focal_loss.py`, `weighted_bce_loss.py`, `mtloss.py`, `listwise_level_loss.py`, `count_target_bridge.py`, `body_supervision.py` |
| Training helpers | `scheduled_sampling.py`, `warmup_decay_lr_scheduler.py`, `integrity_guardian.py`, `utils.py` (the model / loss / optimiser factories) |
| The whole inference engine | `hydranet_inference.py`, `inference_orchestrator.py`, `prediction_frame_assembler.py`, `utils_orchestration.py`, `model_artifact_fetcher.py` |
| Research diagnostics and experiments | `feedback_field_transforms.py`, `correlated_bernoulli.py`, `gate_field_structure.py`, `rollout_diagnostics.py`, `training_forensics.py`, `visual_diagnostics.py` |
| Machine and console | `disk_guard.py`, `utils_device.py`, `utils_logging.py` |

Against STANDARD.md's "the package structure is understandable from the directory tree alone": the tree says where architectures, distributions and bodies are. It does not say where the data is prepared, where the train/test boundary is drawn, where the losses are, or where forecasting happens — all four are "in utils". The two classes that decide what training sees (`VolumeSampler`, `CurriculumLearner`) and the whole forecasting engine are in the folder whose name means "miscellaneous", while `train/` holds two files and `manager/` one. Three files are themselves named `utils*.py`.

---

# What I did not check

- **No real data and no real training run.** Every month range above comes from code and from a simulation with empty arrays carrying real month numbers. The sizes in section (b) are bounds, not measurements.
- **No test was executed** (collection only). The mutation prediction in a.3 is a prediction.
- **Other model families** were read only at the lines cited, to answer how they cut. N1's effect on views-r2darts2 is open.
- **Section d.3** verdicts rest on outlines for the files not marked †.
- **`reports/`**: only two pattern counts; no script was reviewed.
- **History** (who changed what, when) is part 0's question; the three hypotheses in a.3 are stated with their tests and not settled here.
