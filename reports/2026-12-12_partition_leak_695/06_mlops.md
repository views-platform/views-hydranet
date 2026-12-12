# Part 6 · ML operations: checks at stage boundaries, and a record of what each model trained on

Written 2026-12-12 by a read-only subagent. This file is the only thing written. Repositories read: views-hydranet at `d219a1b` (branch `research/baseline-scorecard`), views-pipeline-core and views-models as found on disk (read-only).

**Labels.** **Checked** = I read the code line, the file on disk, or the source page in this session. **Read** = taken from another report or note; not re-verified. **Inferred** = my reasoning from Checked facts. Every statement about what a source says is Checked on the cited page unless marked. Page numbers are the printed page for books and journal articles, and the PDF page for conference papers.

**Words used.** *Artifact* = a saved model file. *Sidecar* = the small JSON file written next to the weights file. *Manifest* = the JSON file an evaluation run writes beside its predictions. *Provenance* (also *lineage*) = the record of what an output was made from. *Schema* = a written list of what a dataset must look like. *Staleness* = how old the newest data is that a model has learned from. *Hash* (sha256) = a fingerprint of a file that changes if any byte changes. *Assertion* = a line that stops the run when a stated condition is false. *W&B* = Weights & Biases, the online experiment log this pipeline writes to.

---

## 1. Conclusion

1. The sources prescribe two things that fit this code: check data against a written expectation at the point where a stage consumes it (Breck 2019 §3 and §5; Schelter 2018 §3.1), and store with every model a record of the data it was trained on (Schelter 2017 §2; Huyen pp. 322–323).
2. Applied the way the sources describe them, neither would have caught #695. A record of "which dataset" would have named the frame 121–504, which is true and does not show the cut (Inferred). The ML Test Score has no item on training/test separation, and its staleness item counts wall-clock age, which was zero for the FAO model (section 3.7).
3. What does catch it is one rule, already written in this repo as ADR-074 §2.3 (Checked as quoted in `infrastructure/emission_manifest.py:8-14`; I did not open the ADR) and visible in part 1: measure the months on the array the training windows are cut from, record that measurement, and compare measured values with each other, never a declaration with itself.
4. Smallest set worth adopting: five changes, about 60–70 production lines in five existing files, no new file, class or dependency (Estimated). Measure and log the training months (R1); stop before the first training step if they differ from the partition (R2); write them into the sidecar with the package version (R3); evaluation refuses a model whose last training month is not before the first scored month (R4); forecasting logs, and limits, the gap between the last training month and the forecast start (R5).
5. R1 and R3 can ship before the fix and would print "121–468" in every calibration log. R2, R4 and R5 fail on today's code by design, so they ship with the fix.
6. Rejected here: a data-validation library, a metadata or experiment-tracking server, a data-versioning tool, distribution-drift tests, inferred schemas, and model-quality gates as a leak detector (section 5).
7. The library covers rolling-origin evaluation poorly: one econometrics paper and two VIEWS papers. Eleven absent sources are listed in section 8.

---

## 2. What is recorded and checked today

All rows Checked in this session at the cited line or file, unless marked.

### 2.1 What a saved model records

| Record | Written at | Fields | Anything about the training data? |
|---|---|---|---|
| Weights file name | `views_hydranet/train/train_model.py:72-75` | run type + wall-clock time: `calibration_model_20260813_062540.pt` | No |
| Sidecar `.pt.config.json` | `train_model.py:77-129` | `model`, `input_channels`, `total_hidden_channels`, `output_channels`, `dropout_rate` (77-87); `static_channels` (91); `static_top_skip` (95); `torch_seed`, `np_seed` (99-100); `body` (106); for a point body its loss parameters (112-117); for a distribution body `n_head_samples` and, if set, `body_nll_denominator` (122-126) | No |
| Weights hash `.pt.sha256` | `train_model.py:131-133`; verified on load at `utils/model_artifact_fetcher.py:156-173` (a missing hash file is a warning only) | sha256 of the weights | No |
| pipeline-core run log `{run_type}_log.txt` | `views_pipeline_core/files/utils.py:70-104`, called from `managers/training/stage.py:58-62` | model name, model timestamp, data-generation timestamp, data-fetch timestamp, deployment status | Only the wall-clock time of the fetch |
| W&B training run | `views_pipeline_core/managers/model/model.py:1320-1324` | the merged config. That it contains the partition table **as declared** is Read from part 2 and Checked on an evaluation manifest (2.3), not on a training run | Declared range only |
| Training log text | `utils/curriculum.py:60` | "Established subject maxima: {…}" | Indirectly; this line is how #695 was found (Read, part 0) |
| Summary returned by `training_loop` | `train/training_engine.py:1962-1970` | losses, gradient norm, weight norms, learning rate | No |

Three checks on real files:
- `views-models/models/purple_alien/artifacts/forecasting_model_20261125_094034.pt.config.json` has 12 keys: `model`, `input_channels`, `total_hidden_channels`, `output_channels`, `dropout_rate`, `static_channels`, `static_top_skip`, `torch_seed`, `np_seed`, `output_distribution`, `reg_activation`, `n_head_samples`. None describes data, code version or partition.
- The pipeline-core log is one file per run type, opened in write mode (`files/utils.py:78, 94`), so it describes only the newest model. `purple_alien/artifacts/` holds two validation models (`20260907_125651`, `20260916_173143`); `validation_log.txt` names only the second.
- The loader has to work out which code version wrote a sidecar from which keys are present (`body_record_from_old_sidecar`, `model_artifact_fetcher.py:54-85`), because the sidecar has no version field. views-hydranet issue #595 ("The .pt.config.json sidecar records no package version") is open (Checked with `gh issue view`, 2026-12-12). A views-models note of 2026-11-12 found 6 of 11 checkpoints whose config no longer described the saved model (Read: `views-models/reports/2026-11-12_config_vs_sidecar_provenance/FINDING_views-models-725.md`).

### 2.2 Which of the fields asked about exist

| Field | In the sidecar | Anywhere else |
|---|---|---|
| First and last training month, number of months (measured) | Missing | Nowhere (`command grep` for `train_end`, `trained_months`, `last_train` over `views_hydranet/` finds nothing) |
| The partition the run was given | Missing | Declared value in the W&B config and in the evaluation manifest's `resolved_config` |
| Run type | Only in the file name | — |
| Hash or shape of the training data | Missing | Nowhere |
| Package version | Missing (#595) | Evaluation manifest only (`manager/hydranet_manager.py:545`) |
| Commit | Missing | Evaluation manifest only (`hydranet_manager.py:408-480`), and it is empty in a real run (below) |
| Seeds | Present | — |
| Curriculum maxima | Missing | Training log text only |

### 2.3 What an evaluation run records

The manifest (`infrastructure/emission_manifest.py:103-138`, filled at `hydranet_manager.py:541-568`) holds run type, model name, package version, the full config, the origins with the first forecast month and the month of every horizon, the commit and "modified" flag of two repositories, and the artifact's name and hash. Checked on `pod_deliverables/2026-12-06_nb_realrun/keen/keen_sampler/emission_manifest.json`: `resolved_config["calibration"] = {train: [121, 456], test: [457, 504]}`; 13 origins; first origin `first_month = 457`; `package_version = 0.1.17`; views-hydranet commit `None`, dirty `True`.

So an evaluation result carries the declared training range and the measured forecast months, and nothing measured about training. This is the same pairing the eight earlier records compared (Read, part 1). The forecasting path writes no manifest at all (`hydranet_manager.py:658-662`).

### 2.4 What is checked at each stage boundary

| Boundary | Check that exists | What it does not check |
|---|---|---|
| Fetched frame → model package | pipeline-core: the frame holds exactly the expected months, none missing, none extra (`modules/validation/core_data_sniffer.py:142-167`). For calibration and validation "expected" is training start to **test end** (`data/partitions.py:82-88`). | Nothing here is wrong; it is the frame, not the training data. |
| Frame → array | `DataSniffer`: structure, finiteness, uniqueness; and the array's first and last month equal the frame's (`utils/data_sniffer.py:113-122`). | Frame against partition. |
| Array → training windows | Window size against grid size (`utils/volume_sampler.py:33-41`). | Any month. The cut is at `volume_sampler.py:58-65`; every window takes all time steps of the cut array (`:88`). The curriculum reads the uncut array (`training_engine.py:1573`). |
| Saved model → evaluation | Weights hash; architecture rebuilt from the sidecar; a ReLU head is refused (`model_artifact_fetcher.py:156-198`). | Which months the model trained on. A missing partition entry falls back silently to one origin (`hydranet_manager.py:381-390`). |
| Saved model → forecast | The newest file named `forecasting_model_*` is loaded (`views_pipeline_core/data/model_path.py:773-787`); the origin is the last row of the frame (`hydranet_manager.py:375-377`). | Anything linking the model's training months to this frame. |
| Freshness | pipeline-core `validate_model_conditions` (`modules/validation/ensemble/check.py:13-111`): model trained since last July (67-80); data fetched this calendar month (88-99). Called only for ensembles (`managers/ensemble/ensemble.py:176-178`). | Data months. Both conditions read wall-clock timestamps. |

The FAO artifact was trained on 2026-11-25 from data fetched on 2026-11-25 (Checked: `purple_alien/data/generated/forecasting_log.txt`). So on the delivery date it met every condition of the freshness check (Inferred from the code; I did not run it), while its training months ended 36 months before the frame did (Read, part 0).

---

## 3. What each source says

Present in the library and read this session: Huyen 2022; Breck et al. 2019; Breck et al. 2017; Schelter et al. 2017; Schelter et al. 2018; Shankar et al. 2022; Sculley et al. **2014** (the library file is named `Sculley2015_TechnicalDebtML.pdf`, but its text is the 2014 workshop paper); Hastie et al. 2009 ch. 7; Giacomini & White 2006; Hegre et al. 2021; Hegre et al. 2022; von der Maase et al. 2025 (draft); Mitchell et al. 2019. I read Huyen chapters 8–10 as well as 4–6, because staleness and model records are treated there.

### 3.1 Huyen 2022, *Designing Machine Learning Systems*

- **Leakage (ch. 5, pp. 135–141).** Split time-correlated data by time, or "information from the future is leaked into the training process" (p. 137). "Always split your data first before scaling, then use the statistics from the train split"; some advise splitting before any exploratory analysis (p. 138). Using the test split "to tune hyperparameters" also leaks (p. 141).
- **Her detection methods** (pp. 140–141) are feature–label correlation, feature ablation and watching new features. They look for a leaking *feature*. None of them looks at which rows a split contains, so none finds a training window that runs too long (Inferred).
- **Data lineage (ch. 4, p. 90).** "Keep track of the origin of each of your data samples."
- **Versioning (ch. 6, pp. 162–165).** Log "all the details of an experiment for the purpose of possibly recreating it later" (p. 162). Tracking everything "can be overwhelming … and tracking less important things can distract you from tracking what is really important" (p. 163). Data versioning "is like flossing. Everyone agrees it's a good thing to do, but few do it" (p. 164). "ML models fail silently" (p. 165).
- **Offline evaluation (ch. 6, pp. 178–188)** covers baselines, perturbation, invariance and slices. It says nothing on rolling origins or evaluation over time (Checked: no match for "rolling", "time series", "temporal" or "backtest" in that section).
- **Unit tests for data (ch. 8, p. 253).** Check that "the min, max, or median values of a feature are within an acceptable range."
- **Freshness (ch. 9, pp. 279–282).** Measure the value of fresh data by training on different past windows and testing on the newest data (p. 280). A backtest scores a model on a recent period "assuming that data from the last hour wasn't included in the data used to update your model" (p. 282).
- **What to store with a model (ch. 10, pp. 321–324).** Eight items, among them *Data* ("pointers to the location where the data is stored or the name/version of your data") and *Model generation code*, including "the details on how the train/valid/test splits were created" (pp. 322–323).

### 3.2 Breck et al. 2019, "Data Validation for Machine Learning"

- Data errors usually come from "bugs in code", and checks must not rely "on detection of second-order effects" such as model quality, because a small drop "can be easily missed" (§1, p. 2). Alerts must have "high precision" or people ignore them (p. 2).
- A schema is a narrow, hand-curated set of constraints kept in version control (§3, pp. 4–6).
- "Time travel": a feature read from a source that changes after the fact has different values in training and in use (§4, p. 6).
- **§5, "Model unit testing" (pp. 7–8)** is the part that matches #695. Training code makes assumptions that are "not part of the schema (so they cannot be caught through schema validation) and they may be satisfied in the specific instance of training data (and so will not trigger during training)" (p. 7). The remedy: write the assumption down, and run the training code on generated data that breaks it. In their deployment 6% of the runs of such tests failed, meaning the training code made a wrong assumption or the schema was incomplete (p. 9).
- The paper has no rule for train/test splits or time ranges (Checked: a search for "split", "holdout", "temporal" finds only the "time travel" passage).

Here (Inferred): the sampler assumed "the months that will be scored are exactly the last `len(steps)` months of the frame". That stopped matching the partition table on 2025-01-07, when the frame began to end at a 48-month test set, and it became false in practice on 2026-01-28, when evaluation began to score the whole test window (Read, part 0). The assumption was written nowhere, and nothing fired at either date. It is a §5 case.

### 3.3 Schelter et al. 2018, "Automating Large-Scale Data Quality Verification"

- "'Unit tests' for data": declared constraints that "either result in errors or warnings" (§3.1, p. 2). Table 1 (p. 3) includes `hasSize`, `hasMin`, `hasMax`. Run them "before starting the data ingestion process" (p. 3).
- The system runs on Spark and is built for "terabyte-sized tables with several billions of rows" (p. 6).

Here (Inferred): the three constraints, applied to the month column, are exactly the assertion needed: first month, last month, number of months.

### 3.4 Schelter et al. 2017, "Automatically Tracking Metadata and Provenance of ML Experiments"

- Without a record "there is no standard way to determine whether two models had been trained on the same input data" (p. 1).
- Their schema "strictly enforces the storage of lineage information (e.g., which dataset was used to train a model)" and leaves the rest free-form (p. 2). A model record points to the dataset it was trained on; an evaluation record must name both the model and the evaluation dataset (Figure 2, p. 3; p. 5).
- Two principles (p. 3): store facts about artifacts, not code; write each record once and never change it. Version the code by "the git commit id" (footnote, p. 3).
- The system is a document database with a web interface and client libraries (p. 2).

Here (Inferred): their unit of record is the dataset. For #695 the dataset is the frame, and training and evaluation are handed the same frame. A model record saying "trained on the calibration frame, months 121–504" would have been correct and would have shown nothing. The record must be taken after the last cut.

### 3.5 Shankar et al. 2022, "Operationalizing Machine Learning: An Interview Study"

- Leakage is "typically discovered after the model was deployed". "Anticipating any possible form of data leakage is tedious and hinders velocity", so it is sometimes "retroactively checked during code review" (§5.1.1, pp. 8–9).
- Practitioners use "hard constraints" and "common sense checks" on data going in and out (§4.5.4, p. 7). Too many false alerts lead to "fatigue and silencing of alerts" (§5.1.2, p. 10).
- Most pipeline bugs are one-off, but they share a symptom: a gap between offline and production accuracy (§5.1.3, p. 11). One engineer: such bugs "don't get caught by tests or production systems and just silently cause errors" (p. 11).
- No interviewee reported "any scientific procedure" for how often to retrain (§4.5.1, p. 7).

Here (Inferred): the shared symptom is not available to this project. Ground truth for a 36-month forecast arrives over three years, and the leak makes offline scores better, not worse. The check has to be on the months themselves.

### 3.6 Sculley et al. 2014, "Machine Learning: The High-Interest Credit Card of Technical Debt"

- Inputs owned by someone else change "without regard for how the machine learning system may be affected" (§3.1, pp. 3–4).
- "Assertions about configuration invariants can be critical to prevent mistakes, but careful thought is needed about what kind of assertions will be useful" (§4.4, p. 7).
- Limits used as sanity checks "should be broad enough not to trigger spuriously" (p. 8).

Here (Inferred): the end of the frame is owned by views-pipeline-core. The sampler's unstated invariant was "test length = `len(steps)`". pipeline-core enforces a different one, "test length = `time_steps` + 12" (Read, part 2, row P3). Nobody had written the first one down, so the contradiction was not visible.

### 3.7 Breck et al. 2017, "The ML Test Score" — which items apply, and where the repo stands

The rubric has 28 items in four groups (pp. 2–7). **None says that training and evaluation data must not overlap** (Checked: I read all 28). So a perfect score would not have prevented the calibration leak. The table lists only items that bear on #695; "not applicable" items are named below it.

| Item (page) | Applies here? | Repo today | Evidence |
|---|---|---|---|
| Data 1: expectations in a schema (p. 2) | Yes | Met for the frame, not for the training data | Section 2.4 rows 1–3. Checked |
| Data 7: input feature code is tested (p. 3) | Yes | Met | `tests/test_data_fetcher.py`, `tests/test_feature_scaler.py` exist. Checked that they exist; not run |
| Model 1: "know the exact code that was run to produce a given learned model" (p. 3) | Yes | Not met | No version or commit in the sidecar; #595 open. Checked |
| Model 3: hyperparameters tuned (p. 3) | Yes | Done, but each sweep trial was scored on a test set whose first 12 months it trained on | Read, part 2 |
| Model 4: "the impact of model staleness is known" (p. 3) | Yes, strongly | Not met | No measurement found; `command grep -i stale` over `views_hydranet/` finds only unrelated config-naming comments. Checked |
| Model 5: a simpler model is not better (p. 3) | Yes | Met by hand | `tests/test_baseline_scorecard.py`, `tests/test_fair_persistence.py` exist (Checked). Comparisons at horizons 1–12 are affected by the leak (Inferred from part 2) |
| Infra 1: training is reproducible (p. 4) | Yes | Half | Seeds locked (`infrastructure/reproducibility_gate.py:58-85`) and saved. "The same data" cannot be shown, because no artifact identifies its data. Checked |
| Infra 2: model code unit tested; avoid "golden tests" that compare with a previously trained model (pp. 4–5) | Yes | Met; but three golden files exist | `tests/golden/body_loop_golden.json` and two more. Checked |
| Infra 3: the full pipeline is integration tested (p. 5) | Yes | Not met at the join that broke | `tests/test_lifecycle_integration.py:192` trains by calling `training_loop` directly on a hand-built array, then evaluates through the manager (`:213-234`). Checked lines; "a different frame" is Read from part 2 |
| Infra 4: a model is validated before it is used (p. 5) | Yes, for forecasts | Not met | Section 2.4, last two rows. Checked |
| Infra 7: roll back to an earlier model (p. 5) | Yes | Met | Timestamped files; `artifact_name` argument (`hydranet_manager.py:301-315`). Checked |
| Monitor 1: a change in a dependency is noticed (p. 6) | Yes | Not met | Nothing in views-hydranet states what it assumes about the frame. Inferred |
| Monitor 2: data invariants hold on inputs (p. 6) | Yes | Met for the frame only | Section 2.4. Checked |
| Monitor 3: training and use see the same thing (p. 6) | In one form: the months trained on against the months run on | Not checked | Section 2.4. Checked |
| Monitor 4: "models are not too stale" (pp. 6–7) | Yes | Wall-clock only, ensembles only | `ensemble/check.py:67-99`. Checked |
| Monitor 5: numerically stable (p. 7) | Yes | Met | `utils/integrity_guardian.py`; `_assert_bn_buffers_finite` at `training_engine.py:1951`. Checked |

Not applicable (online serving, user data, or features bought at a cost): Data 2–6, Model 2, 6, 7, Infra 5, 6, Monitor 6, 7.

On Monitor 4: the paper's main metric is "the age of the model in production" (p. 7). It adds that derived tables "can themselves grow stale" and their age must be watched too (p. 7). The FAO model had age zero by the first measure and 36 months by the second.

### 3.8 Leakage in time-series evaluation, and what the library lacks

| Source | What it says | Bearing |
|---|---|---|
| Hastie, Tibshirani & Friedman 2009, §7.10.2, pp. 245–246 | Held-out samples "must be 'left out' before any selection or filtering steps are applied." One exception: "initial unsupervised screening steps can be done before samples are left out." The test set belongs "in a 'vault'" (p. 222). | The curriculum maxima are counted on the target columns (`curriculum.py:62-77`, Checked), so they are not "unsupervised" and the exception does not cover them (Inferred). |
| Hegre et al. 2021, *J. Peace Research* 58(3), pp. 600–601 | Train "from 0 to t_e where … t_e is the last observation before the calibration period"; then retrain on training plus calibration. For true forecasts the last period used ends "at the last month of UCDP-GED data release" (Table I). | The project's own published procedure: training ends at the month before the held-out period, and a forecasting model is trained up to the last data month. |
| Hegre, Vesco & Colaresi 2022, *International Interactions* 48(4), p. 528 | Shift the data so as to "maximize the data available without causing any data leakage"; a test set from the true future "helps to avoid that any intentional or accidental data leakage … will lead to poor generalization performance." | Names the risk; gives no check. |
| von der Maase et al. 2025, pipeline handbook (draft), p. 11 | "In both partitions, the last 36 months are reserved for hold-out validation and not used for training." | The rule the code implements, written when the held-out set was 36 months long. |
| Giacomini & White 2006, *Econometrica* 74(6), p. 1548 | Their tests also hold for a "fixed estimation sample" scheme: parameters estimated once, then used "to produce all out-of-sample forecasts." | Names what HydraNet does (train once, 13 origins). Says nothing on where estimation must end. |

**Not covered by the library** (Checked by search over `papers/_extracted_text/` for "rolling origin", "time series cross-validation"; two passing mentions only):
- how to design a rolling-origin evaluation, and whether the model is refitted at each origin (Tashman 2000);
- cross-validation for dependent data (Bergmeir & Benítez 2012; Bergmeir, Hyndman & Koo 2018; Cerqueira et al. 2020);
- a definition and taxonomy of leakage (Kaufman et al. 2012; Kapoor & Narayanan 2023).

One question none of the present sources answers: with one training run and 13 origins, the model is 0 to 12 months old at the origins it is scored on, while a production forecast (after a fix) uses a model of age 0. What the rolling-origin average then estimates is open (section 7, Q5).

---

## 4. Recommendations for this code

Ordered. Each is small, local, and can be removed by deleting the lines. Line counts are Estimated. None adds a dependency, a class or a file.

**One helper, used by R1, R4 and R5.** A read-only property `months` on `VolumeHandler` (`utils/volume_handler.py`, beside the properties at `:711-788`) returning the month number of every time step, read from the time channel. About 6 lines. The array already stores the month in every cell; today each caller reads it by hand (`data_sniffer.py:91-96`) or does position arithmetic instead (Read, part 2 d.2). Whether it lives there is a question for parts 3 and 8; what matters here is that all three checks read months from the same place.

### R1. Measure and log the months training uses
- **Where.** `training_loop`, `train/training_engine.py:1577`, where `sampler.get_train_volume()` is already called once for its length.
- **What.** Read `months` from that volume. Log one line: first month, last month, number of months. Stop if the number is not `last − first + 1`. Return the three numbers in the summary dictionary (`:1962-1970`).
- **Why there.** It is the array every window is cut from (`volume_sampler.py:88, 126`). Measured anywhere earlier, it describes a frame, not the training data. It stays correct wherever a fix puts the cut.
- **Cost.** About 10 lines, one file. No upkeep.
- **Undo.** Delete the lines.
- **Removes.** "No log or file states which months training used" (part 2). The code's own comments disagree on the window length, 348 against "~383" (Read, part 2 c.4); the log would settle it on every run.
- **Can ship now.** On today's code it prints 121–468 for calibration.

### R2. Compare the measured months with the partition before the first training step
- **Where.** Same place, directly after R1.
- **What.** Stop the run unless measured first month, last month and count equal the partition's training range. For calibration today: first = 121, last = 456, count = 336. For validation: 121, 504, 384. For forecasting: 121, the last data month, and the count between them. The message names the run type, the measured range and the expected range.
- **Also.** Build the curriculum from the same months: the array passed to `CurriculumLearner` at `:1573` must have the same `months` as the training volume. Either pass it that volume or assert equality. This closes N3 of part 2.
- **How the expected range arrives** is a design question for parts 3–4. The manager owns the partition table (`hydranet_manager.py:381`), so the least surprising way is that the manager passes it. `train_model_artifact` has one production caller and three test callers, so the argument can be required there. `training_loop` is called directly by 15 test files (`command grep`, Checked); there the range can be absent, in which case R3 refuses to save (below). No model is then ever saved unchecked, and no test needs a made-up partition.
- **Cost.** About 10 lines plus one argument through two calls.
- **Undo.** Delete.
- **Removes.** The #695 class at the point where it happens: a training range derived from anything, by any future code, that differs from the partition. It also catches a change made outside this repository. The frame's last month is set in views-pipeline-core and the partition table in views-models (Read, part 2), so either can change with no commit here, and a unit test on made-up data cannot see what they hand over. (The commit that started the leak, on 2026-01-28, was in this repository and passed every test; Read, part 0.)
- **Ships with the fix.** On today's code it stops every run.

### R3. Write the measurement into the sidecar
- **Where.** `train_model_artifact`, `train/train_model.py:77-129`.
- **What.** One new entry, taken from the summary and never recomputed:

```json
"trained_on": {
  "run_type": "calibration",
  "first_month": 121, "last_month": 456, "n_months": 336,
  "partition_train": [121, 456],
  "array_shape": [336, "H", "W", "C"],
  "curriculum_maxima": {"...": 0.0}
},
"package_version": "0.1.x"
```

  `first_month`, `last_month`, `n_months` and `array_shape` are measured (R1). `partition_train` is what the manager passed. `curriculum_maxima` is what the planner computed (`curriculum.py:59`). Refuse to save if `partition_train` is absent.
- **Commit.** Reuse `_repo_provenance` (`hydranet_manager.py:408-480`) only if wanted: in a real run the package is an installed wheel and the recorded commit is `None` (section 2.3). The package version is the field that works.
- **Cost.** About 12 lines, one file. Two or three tests replace `training_loop` with a stub returning a short summary (`tests/train/test_sidecar_records_the_loss.py:32`) and need the new key.
- **Undo.** Delete. Old readers are unaffected: the loader reads named keys only (`utils/utils.py:20-42`, Checked), and the sidecar already carries keys that reload ignores (`train_model.py:96-100`).
- **Removes.** "An existing artifact cannot be asked what it was trained on" (part 2). Closes #595. Makes R4 and R5 possible.
- **Can ship now.** Before the fix it would honestly record `last_month: 468` beside `partition_train: [121, 456]`.

### R4. Evaluation refuses a model that trained on scored months
- **Where.** `_setup_evaluation`, `manager/hydranet_manager.py`, after the origins are known (`:391`).
- **What.** Read `trained_on` from the sidecar of the model just loaded (a 6-line reader beside the existing sidecar read, `model_artifact_fetcher.py:177-181`). Compute the first scored month as `handler.months[min(origins)] + 1`. Stop unless `trained_on.last_month < first scored month`. On today's artifacts: 468 < 457 is false. Second line: stop unless the number of origins equals the number computed from the partition (the silent shortening at `utils_orchestration.py:7-41` is open risk C-272; Read, part 1).
- **Both sides are measured.** One comes from the training array, the other from the evaluation array. Neither is read from the config.
- **It also covers a wrong model passed by name.** A validation model (trained to 504) evaluated on the calibration test set fails the same comparison.
- **Cost.** About 15 lines, two files.
- **Undo.** Delete.
- **Removes.** The pattern of part 1: every earlier check compared the declared range with the forecast months.
- **Decision for Simon.** What to do with an artifact that has no record: refuse, or run and write "training months unknown" into the manifest. I recommend refuse, because an artifact without the record was trained before the fix (Inferred, if R3 and the fix ship together).

### R5. Forecasting logs and limits the age of the model's data
- **Where.** `_setup_evaluation`, forecast branch, `hydranet_manager.py:375-377`.
- **What.** `gap = handler.months[-1] − trained_on.last_month`. Log it on every forecast. Stop if it exceeds a stated limit. For the FAO run the gap was 36 (Read, part 0).
- **The limit is Simon's to set.** After a fix, a model trained and used in the same run has gap 0. pipeline-core's own rule accepts a model trained up to 11 months earlier: one trained in July is accepted until the following June (`ensemble/check.py:67-80`, Checked). A limit of 12 would agree with that practice. The sources say the limit should come from a measured curve of skill against age (Breck 2017, Model 4, p. 3; Huyen p. 280). That curve does not exist here (section 7, Q3).
- **Record.** The forecast path has no manifest. The model's timestamp already reaches the run config through `add_config` (`model_artifact_fetcher.py:202`); the last training month can travel the same way in one line.
- **Cost.** About 10 lines, one file.
- **Undo.** Delete.
- **Removes.** A forecast built on a model whose training ended long before the forecast start, with nothing said. It holds whichever way the forecasting question in the earlier reading (§4.6) is decided, because a forecast run can load an older artifact.

### Stopping point

Stop after R5. Totals: about 60–70 lines across `volume_handler.py` (6), `training_engine.py` (20), `train_model.py` (12), `hydranet_manager.py` (20) and `model_artifact_fetcher.py` (6) (Estimated).

Considered and left out for now:
- **Copy `trained_on` into the evaluation manifest.** It would let a later audit read a measured value from the result folder. It needs a new field, a schema version bump (`emission_manifest.py:37`) and reader changes. R4 already enforces the condition at run time. Do it only if after-the-fact audits of result folders continue.
- **A hash of the training array.** It would tell apart two datasets with the same months. The project has had that confusion (Read: memory notes on Africa-scoped rows and on cached data; age not known). `array_shape` in R3 is free and separates grids of different size. Add the hash only if two same-shape datasets are ever confused; time it first (Q4).

Fine as they are, for this part's purposes: `utils/data_sniffer.py`, pipeline-core's `core_data_sniffer.py`, `infrastructure/emission_manifest.py`, `infrastructure/reproducibility_gate.py`, `utils/feature_scaler.py`.

---

## 5. What the sources suggest that we should not do here, and why

| Suggested by | What | Why not here |
|---|---|---|
| Huyen p. 253 (Great Expectations, Deequ); Schelter 2018; Breck 2019 | A data-validation library | The need is three integer comparisons on one column. Deequ is built for Spark tables with billions of rows (Schelter 2018, p. 6). A new dependency would remove no bug that R2 leaves in. |
| Breck 2019 §3, p. 5; Schelter 2018, p. 6 | Infer the schema from the data, then curate it | An expectation inferred from what training received would have recorded the bug as the rule. The expectation must come from the partition table. |
| Schelter 2017, p. 2; Huyen pp. 162–164, 324 | A metadata store or experiment-tracking server | One person. The record belongs next to the weights file it describes. W&B is already running. The repo's own manifest shows a JSON file is enough. |
| Huyen p. 164 (DVC) | A data-versioning tool | Frames are fetched again from a server on each run. First month, last month, count and shape answer the question that was actually asked of an artifact. |
| Breck 2019 §4, pp. 6–7; Huyen ch. 8 | Distribution-distance and drift tests | #695 is not a change in distribution. Breck et al. show a chi-square test raising a false alert 7 times in 10 on harmless noise (p. 7); Shankar reports alerts being silenced (p. 10). |
| Breck 2017 Infra 4; Shankar p. 11 | Use model quality as the detector | Breck 2019 warns against relying on such second-order effects (p. 2). Here the leak improves the offline score, and the truth for a forecast arrives over 36 months. |
| Huyen pp. 140–141 | Find leakage by feature ablation or feature–label correlation | The leak is in the rows (months), not in a feature. |
| Breck 2019 §5, p. 8 | Generate random test data from a schema | One hand-built array in which every wrong cut gives a different month does the same job (the fixture in the earlier reading, §4.2). Part 7 owns this. |
| Breck 2017 §V, p. 6; Sculley 2014, p. 8 | Dashboards, alerts, someone on call | Nothing runs continuously. A run that stops with a clear message is the alert. |
| Breck 2017 §VI, p. 7 | Compute the ML Test Score and raise it over time | 12 of the 28 items do not apply (online serving, user data, feature cost). The table in 3.7 is the whole use of it. |
| Shankar §4.5.1, p. 7 | Retrain on a fast fixed schedule so staleness does not matter | The FAO model was retrained on the delivery day and was still 36 months behind. A schedule counts days, not data months. |
| Huyen p. 163 ("track everything you can") | Copy the whole config into the sidecar | The config is a declaration. It is already in W&B. The same page warns that tracking too much hides what matters. |
| Breck 2017 Infra 2, p. 5 | (advises against) tests that compare with previously trained weights | The repo has three. I do not propose removing them here; a fix will change them (Read, part 2 c.1), and part 7 should say what replaces them. Do not add a fourth for month ranges. |

---

## 6. Where the sources disagree with each other, or with Option A

**Among the sources**

1. **What a provenance record points at.** Schelter 2017 and Huyen (pp. 322–323) record the dataset: a name, a version, a location. That is too coarse for this defect (section 3.4). Mitchell et al. 2019 go further the other way: a model card's training-data section "may not be possible to provide in practice" (§4, PDF p. 3). The repo's ADR-074 §2.3 is stricter than all three: record the object the computation used. I follow ADR-074.
2. **Which clock measures staleness.** Breck 2017 counts the age of the model (p. 7). Huyen counts in data time: train on different months, test on the newest (p. 280). pipeline-core follows the first. The FAO case separates them: 0 against 36.
3. **Fixed or moving test set.** Hastie et al. keep the test set in a "vault" (p. 222), and Huyen wants static test splits as "a trusted benchmark" (p. 282). Shankar's interviewees say "validation datasets should be dynamic" (§4.4.1, p. 5). Here the partitions moved 12 months on 2026-06-09 (Read, part 0). A config read afterwards describes the new partition, not the one a model was trained under. That is a reason the record must carry months, not a partition name.
4. **Statistics before the split.** Huyen: split before everything, even exploration (p. 138). Hastie et al.: statistics that do not use the outcome may be computed first (p. 246). The curriculum maxima use the outcome, so both sources exclude them. The size on real data is unknown and bounded at 14% (Read, part 2 N3).
5. **How much to anticipate.** Shankar's interviewees find anticipating leakage "tedious" and check afterwards. Breck 2019 says catch errors early. The middle taken here: one class of error (month ranges), three checks.

**With Option A** (the earlier reading, `LITERATURE_design_and_testing.md`)

6. **Option A leaves the saved model without a record.** Its list "what this does not cover" (§4.5) does not mention it. Schelter 2017, Huyen and Breck 2017 (Model 1) all call for one. Without it R4 and R5 cannot exist, and a model saved before the fix cannot be told from one saved after, except by file date.
7. **Where the check sits.** Option A puts a check on the table of rows inside `_run_data_pipeline` (its §4.1 item 4). Between that table and the optimiser lie the conversion to an array, which fills a missing month with zeros (Read, part 2 H17), and the sampler. Option A covers that stretch with tests. Breck 2019 §5 and part 1 both point to checking the object the consumer uses. R1–R2 do that and hold under any fix design. If R2 is adopted, Option A's item 4 is redundant for training and still useful for evaluation.
8. **Tests alone against a change made elsewhere.** Option A says code regressions belong to tests and a run-time check is needed only for data that ends early (its §2.1). #695 did not come from a regression in the cut: the rule never changed (Read, part 0). It became wrong when the frame handed over by views-pipeline-core grew longer than the rule assumed (2025-01-07) and evaluation was then changed to score the whole test window (2026-01-28). The months that decide whether the rule is right are set in two other repositories. A test on made-up data cannot see them; a run-time comparison at the join can (Inferred).
9. **"Every training run passes through the manager"** (Option A, §1.2). True of production runs. Part 2 found research scripts under `reports/` that call or copy the cut, and 15 test files call `training_loop` directly (Checked). A cut in the manager does not reach those callers. R1 reports the months for every caller.
10. **Forecasting.** Option A leaves it out of scope and flags the choice as Simon's (§4.6). Hegre et al. 2021 (Table I) train the forecasting model up to the last data month. The operations sources would call the current 36-month gap staleness. That is evidence for the decision, not the decision.
11. **Agreement.** Option A's test fixture (every wrong cut lands on a different month) is what Breck 2019 §5 prescribes. Its removal of the silent fallback at `hydranet_manager.py:381-390` agrees with every source read here.

---

## 7. Open questions, as hypotheses with tests

| # | Hypothesis | Test that would settle it |
|---|---|---|
| Q1 | The partition table is present in the config dictionary inside `training_loop` on a real run. (Inferred in part 2. I Checked only that it is present in an evaluation run's saved config, section 2.3.) | Log `config.get(config["run_type"])` at `training_engine.py:1522` in one short run. Decides whether R2 can read the range there or must be passed it. |
| Q2 | The pipeline-core freshness check did not flag the FAO model for two reasons: it is never called for a single model, and it compares wall-clock dates. | First part Checked by `command grep` (callers only under `managers/ensemble/`). Second part: call `validate_model_conditions` on a copy of `forecasting_log.txt` with the system date set to 2026-11-25; prediction: it returns True. |
| Q3 | A model whose training ends 36 months before the origin forecasts worse at short horizons than one trained up to the origin. | After the fix, train two calibration models, one ending at 456 and one at 420, and score both on the same origins, per target and at horizons 1, 18 and 36 separately. This is Huyen's freshness experiment (p. 280) and Breck's Model 4. It gives the limit for R5. The design is Simon's decision. |
| Q4 | Hashing the training array takes seconds, not minutes. (Estimated.) | Time `hashlib.sha256` over the array once on a real frame. |
| Q5 | The average over 13 origins understates what a production forecast achieves, because the model is up to 12 months old at the later origins. | Plot score against origin index for the model of Q3. A downward trend supports it. No source in the library addresses this; Tashman 2000 would. |
| Q6 | The leak was not visible in scores because it touches 16.7% of origin–horizon pairs, all at horizons 1–12 (Read, part 2), and makes them better. | Score the same origins before and after the fix. Prediction: a drop at horizons 1–12 that shrinks with horizon, and no change at horizons 18 and 36. |
| Q7 | No artifact saved so far trained on a frame other than the one its run type implies. (Open in part 0.) | Cannot be settled for existing artifacts: none records its data. From R3 onward it can be read from the sidecar. |

Not hypotheses but decisions for Simon: the limit in R5; what to do with artifacts that carry no record (R4); whether forecasting models train up to the last data month.

---

## 8. Absent sources

Not in the library (Checked by file-name search for each first author and by text search). Citations and DOIs below are **from memory, unverified**.

| Source | Would have answered |
|---|---|
| Kaufman, S., Rosset, S., Perlich, C. & Stitelman, O. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD* 6(4), art. 15. doi:10.1145/2382577.2382579 | (c): a definition of leakage and rules for time-stamped data |
| Kapoor, S. & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9), 100804. doi:10.1016/j.patter.2023.100804 | (c): a taxonomy that includes temporal leakage. (b): their "model info sheets" as a record format |
| Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting* 16(4), 437–450. doi:10.1016/S0169-2070(00)00065-0 | (c): rolling-origin design, and refitting at each origin or not. Q5 |
| Bergmeir, C. & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences* 191, 192–213. doi:10.1016/j.ins.2011.12.028 | (c) |
| Bergmeir, C., Hyndman, R. J. & Koo, B. (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. *Computational Statistics & Data Analysis* 120, 70–83. doi:10.1016/j.csda.2017.11.003 | (c) |
| Cerqueira, V., Torgo, L. & Mozetič, I. (2020). Evaluating time series forecasting models: an empirical study on performance estimation methods. *Machine Learning* 109, 1997–2028. doi:10.1007/s10994-020-05910-7 | (c) |
| Hyndman, R. J. & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice*, 3rd ed., OTexts, section on time series cross-validation. https://otexts.com/fpp3/ (no DOI) | (c) |
| Sculley, D. et al. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems* 28, 2503–2511. (no DOI) | (a), (e): its passages on data testing and reproducibility. The library holds the 2014 workshop paper under this file name |
| Hegre et al. (2021), Online appendix A to the ViEWS2020 article | (c): the full description of the project's periodization; the library holds the article only |
| Zinkevich, M. Rules of Machine Learning: Best Practices for ML Engineering. Google. https://developers.google.com/machine-learning/guides/rules-of-ml | (d): the rule on freshness requirements that Breck 2017 and Huyen both cite |
| Kang, D., Raghavan, D., Bailis, P. & Zaharia, M. (2020). Model assertions for improving ML models. *Proceedings of MLSys 2020*. (no DOI known to me) | (a): run-time assertions around a model, cited by Shankar 2022 |

The brief listed Schelter 2018 and Sculley 2014/2015 as "if present": Schelter 2018 is present and was read; of Sculley only the 2014 paper is present.
