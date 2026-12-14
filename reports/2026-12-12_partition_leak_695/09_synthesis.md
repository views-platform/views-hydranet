# Part 9 · Synthesis: the training/test overlap (#695), the fix, the guards, and readable code

Written 2026-12-12 by the main session from parts 0–8 in this folder. A claim marked **Checked**
was checked by me in this session; **Read** means it comes from a reviewer's part and I did not
re-check it; **Inferred** and **Estimated** as usual. Nothing here is approved. Section 9 lists
the decisions, to be taken one at a time.

## 1 · What happened

- The training rule is "use every month of the data except the last 36". It was right while
  evaluation meant one forecast over the last 36 months (Checked, part 0).
- On 2026-01-28 (commit `5851a9c`) evaluation was changed to rolling forecast origins over a
  48-month test period. The training rule was not changed. From then on training included test
  months: 11 at first, 12 from 2026-03-03 (`290b2d3`); today 457–468 (Checked).
- Forecasting runs have always dropped their latest 36 months, in the original code too (Checked).
- In the original code and today, the choice of where to place training windows reads event counts
  over all months, test months included. This is older than #695 (Checked, part 0 note; part 7).
- Why nothing caught it (part 1, part 7):
  - No test stated the requirement "training sees exactly the partition's training months". One
    test restated the formula; others replaced the cutting code with a stand-in.
  - Every earlier "no leakage" check read the partition table or the forecast months, never the
    months training used.
  - A saved model does not record its training months.
  - When the January commit was made the repository had no automatic checks at all (Read, part 5).

## 2 · The fix (what #695 needs, and nothing more)

Parts 3, 4 and 5 arrived at the same change independently. No new class, file or layer.

| # | Change | Where | Size (Read / Estimated) |
|---|---|---|---|
| F1 | Training asks the partition table for its last training month and passes it to the month filter that already exists. | `manager/hydranet_manager.py`, `_train_model_artifact` (:279) → `_run_data_pipeline` (:183-185) | +2 lines |
| F2 | Delete the old rule. Everything downstream (window sampler, curriculum statistics, batch-norm recalibration) then only ever receives cut data. | `utils/volume_sampler.py:58-65`, `get_train_volume` | −9 lines |
| F3 | The filter's month argument has no default, so a call that forgets it fails at once. | `_run_data_pipeline` signature | 7 test calls change |
| F4 | Remove the silent fallback when the partition has no entry for a run type: stop with an error. | `_setup_evaluation` (:379-391) | 11 → 6 lines; 2 tests change |
| F5 | Forecasting passes "no bound": the forecasting frame already ends at the last training month (`views_pipeline_core/data/partitions.py:84-92`, Checked), so training months = frame months. | forecast path in the manager | 1 line |
| F6 | Correct the documents and the test that state the old rule. | `tests/test_volume_sampler.py:82-131`, `docs/CICs/VolumeSampler.md:31`, `docs/CICs/VolumeHandler.md:79`, ADR-078 :41-43 | text |

F1 and F2 must go in one commit. F1 alone cuts twice and training loses 36 more months (Read,
part 5).

**Consequences to accept knowingly:**
- Forecasting models will train on 36 more recent months. Production forecasts change.
- The curriculum statistics will no longer read test months. So even where the old rule was right,
  trained weights are not bit-identical to the old code unless the test months hold no events
  (Read, part 7; prototype run by the reviewer).
- Nine research scripts under `reports/` build their own sampler; two call the deleted function and
  stop running (Read, part 3). They are archived work and stay as they are.

## 3 · How we know the fix works and breaks nothing else

From part 7. Five tests in one new file, about 15 seconds, no new dependency. They read the months
at the point where training consumes its windows, on the real route from a data file to a training
step, with no stand-in on the way.

| Test | In one sentence |
|---|---|
| J1 | Every training window holds exactly the partition's training months (equality, not "at most"). |
| J2 | The curriculum statistics come from exactly those months. |
| J3 | Train, then evaluate: for every origin, no scored month is a training month; the first scored month is the first test month. |
| P1 | Changing a test month never changes the trained weights; changing the first or last training month must. |
| J4 | Training stops when the partition has no entry for the run type. |

J1 and J2 run over nine small calendars chosen so that every wrong rule gives a different number,
plus the real one (121–456 / 457–504 / 36). A prototype of these tests on today's code reports the
defect: 121–468 for windows, 121–504 for statistics (Read, part 7).

Then, in this order:
1. **Write the expected effect before the first run** (which months, which tests flip, what changes in the weights).
2. **Old against new.** On a calendar where the old rule was right, old and new code select the same window months. Where it was wrong, the new code follows the partition.
3. **Nothing else changed.** The existing weight recording (`tests/golden/body_loop_golden.json`) still matches exactly when its data is cut to the same months (a prediction; Read, part 7).
4. **Delete the fix, watch the tests fail.** Revert F1/F2 and confirm J1, J3 and P1 go red.
5. **Mutation run by an independent reviewer** in a separate working copy: 21 hand-written wrong versions of the code (off by one month, inclusive/exclusive end, train and test swapped, old rule restored, argument ignored, sampler cut but not the statistics, wrong run type's entry, …). 17 must be caught; the other 4 are listed with the reason no test can catch them. Plus a mechanical pass over the changed lines.
6. **Simon merges.** Not the session.

## 4 · What keeps it from coming back

Part 6's finding: standard ML-operations practice, as usually written, would not have caught this.
Recording "the dataset was 121–504" is true and hides the cut. What works is measuring months on
the data training actually draws from, recording that, and comparing measured values.

| # | Guard | Where | Size (Estimated) |
|---|---|---|---|
| G1 | Training measures first month, last month and count on the data it draws windows from, logs them, and stops before the first step if they differ from the partition's training range. | training set-up | ~15 lines |
| G2 | The saved model's sidecar file records those measured months and the package version. | `train/train_model.py:77-129` | ~15 lines |
| G3 | Evaluation refuses a model whose recorded last training month is not before the first scored month. Today that would read 468 against 457. | `_setup_evaluation` | ~15 lines |
| G4 | Forecasting logs the gap between the frame's last month and the model's last training month, and stops above a limit. The FAO run had a gap of 36. | forecast path | ~10 lines |
| G5 | One extra line in the automatic checks runs the five tests by name, so deleting one makes the check fail. | `.github/workflows/ci.yml` | 1 line |

Together about 60–70 lines in existing files. G3 is the only guard that covers a model trained by
one version of the code and evaluated by another (parts 4, 5, 6 agree).

Found on the way, not part of #695 (each would be its own small issue):
- The automatic checks run only on pull requests and pushes to `main` and `development`; a research branch is never checked (Checked).
- The release workflow runs no tests (Read, part 7).
- The "minimum number of tests" check expects 287; the suite has about 3,100, so it cannot notice deleted tests (Checked: 287 in `tests/conftest.py`).
- 22 test files skip silently if `views_pipeline_core` fails to import (Read, part 7).
- 3 tests fail on this branch today; by name they check documents (Read, part 7; not investigated).

## 5 · Readable code (a separate piece of work; never rides in on the fix)

From part 8. No file has to move for #695 to be fixed. The proposal is seven steps, each one
commit that one `git revert` undoes, and then it ends.

| Step | What | Risk |
|---|---|---|
| A1 | Shorten 4 long incident-history comments on the path the fix touches. | none: the parsed code is identical before and after |
| B1 | Shorten the other 27 long comment blocks in the four long files on the path. Rule: keep one to three lines of reason in the code, with a pointer to the issue, register entry or test that holds the history. | none, same check |
| B2 | A list of sections at the top of the three longest files; the manager's constructor moved to the top. | very low |
| B3 | Move the three files that decide what training sees from `utils/` to `train/`. | import lines in 3 package files, 9 test files |
| B4 | Move the five forecasting files to a new `forecast/` folder. | 102 import lines in 43 test files |
| B5 | Move the six data files to a new `data/` folder. | 86 import lines in 47 test files |
| stop | After B5. `utils/` goes from 34 files and 61% of the lines to 20 files and about 33%. | |

Left alone, with reasons, in part 8 section 6: the architecture file, `volume_handler.py`,
`config_initializer.py`, `visual_diagnostics.py`, and most small files.

**Where the reviewer and Simon's wish part ways.** Simon asked for code that is not "hidden away in
source files of thousands of lines". The reviewer recommends not splitting `training_engine.py`
(1,970 lines) or `hydranet_inference.py` (1,619 lines): 42 test files import the first by path, 11
tests patch it by text, and one test checks that something is absent from that file's text and
would keep passing while looking at the wrong file after a split (Read, part 8). That is a reason
a split is risky, not a reason it can never be done. It is decision 7 below.

## 6 · What we will not do, and why

All rejected because they add machinery without removing a demonstrated source of bugs here:
a new "training window" class or partition class (pipeline-core already has an unused one,
`PartitionSet`); a translation layer between pipeline and model package; moving the cut into
views-pipeline-core; Strategy or Template Method patterns; an import-rule checker (it would have
passed on the January code); a data-validation library, experiment-tracking server or
data-versioning tool; a property-testing library; a mutation-testing tool; a data hash in the
sidecar (left out for now).

## 7 · Past results touched by the overlap

**Simon's decision (2026-12-12):** every past result carries an asterisk. Nothing is re-read or re-scored now. Configurations of interest are rerun after the fix and the code work are done and shown to hold. This section is the working list for that later choice, not a plan to salvage numbers.

**The rule (arithmetic from the Checked training range 121–468).** A calibration forecast for origin
`f` (first forecast month, 457…469) at step `k` is scored on month `f + k − 1`. That month was a
training target when `f + k − 1 ≤ 468`. So step `k` has `min(k, 13)` clean origins out of 13:

| step | origins scored on a training month | clean origins |
|---|---|---|
| 1 | 12 (457–468) | 1 (469) |
| 6 | 7 | 6 |
| 12 | 1 | 12 |
| 13–36 | 0 | 13 |

78 of the 468 origin–step pairs are touched, all at steps 1–12. Validation is the same picture
shifted by 48 months (training 121–516, origins 505…517). Inferred, not run on a validation model.

**Which way the bias goes.**
- Model against a reference that is not trained (last month, 12-month mean): the model is favoured
  at steps 1–12. Size unknown.
- Model against model (ranker against count body, NB against count body): both sides saw the same
  months. The sign of the bias on the difference is unknown.
- Hypothesis, not a finding: the effect may be small, because the count body at step 1 (12 of 13
  months in training) still only ties the 12-month mean on Harrell's C (sb 0.687 against 0.688,
  E-1/E-3). Test that would settle it without retraining: score steps 1–12 per origin with the E-3
  scorer and compare model-minus-reference skill between touched and clean origins at the same
  step. Confounded by calendar month; the references partly control for that. The clean test is a
  retrained model after the fix.

**Results in the experiment log (`reports/2026-11-10_ranking_head_dossier/07_experiment_log.md`).**
All use calibration models trained with the defect (Checked on an E-2 NB model's run log; the E-1
models use the same code path at 0.1.16, Inferred).

| Result | Steps | Touched? |
|---|---|---|
| E-1 (ranker against count body, Harrell's C) and its post-hoc battery | 1 | Yes: 12 of 13 months |
| E-2 (NB arm) | 1 | Yes: 12 of 13 months |
| E-3 (ranker against count body over the horizon) | 1, 18, 36 | Step 1 yes; steps 18 and 36 clean |
| E-3 post-hoc (NB over the horizon) | 1, 18, 36 | Step 1 yes; 18 and 36 clean |
| Gate over-firing; gate against NB body on occurrence | 1, 18, 36 | Step 1 yes; 18 and 36 clean |
| Tail test step 3 (positive-part families) | 1, 18, 36 | Step 1: all 6 scored origins (458, 460, …, 468) and 6 of 7 fit origins are training months. 18 and 36 clean |
| Tail test step 4 (gate recalibration) and the pos_weight follow-up | 1, 18, 36 | As step 3 |
| Check 1 (start rates, training against test years) | data only | No model involved. Its "training" label (133–456) is the stated range, not what the models saw |
| Check 2 (curriculum window rates) | data only | Re-creates the sampler on 121–456. The real sampler drew from 121–468, and the curriculum maxima from 121–504 |

**What survives as it stands:** every step-18 and step-36 number. **What must be re-read after a
fixed retrain:** every step-1 number, most of all any comparison of a model with a non-trained
reference.

**Older work.** Any score at forecast months 1–12 on the calibration or validation partition, from
a model trained after 2026-01-28 (commit `5851a9c`), is touched in the same way. This project
reports at t0 / t17 / t35, so the t0 column of those programmes is touched and t17 / t35 are not.
The list of programmes is not enumerated here; that is a decision for Simon (how far back to
re-read).

**Production.** Forecasting models never trained on their latest 36 months (Checked on one
delivered run, `purple_alien`, 2026-11-25: training ended 2023-10 for a frame ending 2026-10).

**Research scripts that describe "what training saw" (found by the part 3 reviewer).** Nine
scripts under `reports/` build a `VolumeSampler` themselves (Read from part 3). At least five
first filter the frame to months 121–456 and then go through the sampler, which removes 36 more.
Checked by me on one: `reports/2026-10-13_composition_arm_outcome/r2_loss_scale.py:21-23,130`
says "months 121-456 minus the 36-step horizon = 121-420 ... the population training actually
saw". Production calibration training saw 121–468. So those scripts measured a window population
48 months shorter than the real one. Whether that changes any of their conclusions is not known;
the size of the difference has not been measured. After the fix, `get_train_volume` is gone and
these archived scripts stop running as they are (two call it directly:
`2026-10-18_gate_underdispersion_prereg/results/e6c_power.py`, `e7_bn_window_screen.py`).


## 8 · Records to correct once the fix is in

- Risk register: C-217 and the cluster-16 row say the partition is verified; add an entry for #695.
- Dossiers of 2026-07-25 (§7) and 2026-08-15: "no leakage" statements.
- `partition_audit.py:126-134`: it checks declared months only.
- `docs/CICs/VolumeSampler.md:31`, `docs/CICs/VolumeHandler.md:79`, ADR-078 :41-43 (F6).
- `PLAN.md`, parts 1 and 2 say 64 package files; it is 65 (Read, parts 5 and 8).
- Part 2 calls the curriculum statistics a consequence of #695; they are older (section 1).
- Part 4 quotes the January 2026 table from the first version of part 0 (396/408); the corrected values are 444/456. Its arithmetic is unaffected.

## 9 · Decisions for Simon (one at a time)

| # | Decision | Yes means | No means | Recommendation |
|---|---|---|---|---|
| 1 | Approve the fix F1–F6 as an epic, with the tests and the mutation run of section 3. | A branch off `development`; I build it in that order; you merge. | #695 stays open; no model is retrained. | Yes |
| 2 | Forecasting models train up to the last observed month. | Production forecasts change (36 more recent months of training). | Forecasting keeps the old rule on purpose; a second rule stays in the code. | Yes |
| 3 | Guards G1–G5. | ~60–70 more lines; every new model carries its training months; evaluation checks them. | The fix is guarded by tests only; a model trained by old code can still be evaluated unnoticed. | Yes, in the same epic, after the fix is green |
| 4 | A saved model with no record of its training months: refuse to evaluate it, or warn. | Refuse: every model trained before the fix must be retrained before it can be evaluated through the package. | Warn: old models still evaluate, with a warning in the log. | Refuse (it matches the asterisk decision) |
| 5 | The limit for G4: how many months may lie between a model's last training month and the forecast start. | A number, e.g. 0 or 1. | No limit: the gap is only logged. | Simon's call; I do not know how forecasting runs are scheduled |
| 6 | Keep the 17 wrong versions as a small script (~70 lines) that is re-run when the guarded lines change. | One more file to keep. Re-running is one command. | They are replayed by hand before a release, which in practice may not happen. | Yes. This goes against the 2026-11-15 decision "no new mutation tooling"; it is a list, not a tool, but it is your rule to bend |
| 7 | Readable code: do steps A1–B5, and decide on splitting the two largest files. | (a) A1–B5 only; (b) A1–B5 and then a split, planned separately with its own safety checks. | Leave the layout as it is. | (a) now; plan (b) only after the fix has held for a while |
| 8 | File two issues on other repositories: views-models (the forecasting test range is 37 months, not 36; no HydraNet code reads it) and views-pipeline-core (the training hook's documentation names a method that does not exist). | I open them. | Nothing is filed. | Yes for views-models; pipeline-core is shared with others, so your call |

Decided already: every past result carries an asterisk; reruns are chosen after the fix (2026-12-12).

**Decided 2026-12-12, row 2 (forecasting):** Simon: "Yes. The forecasting models - using the forecasting partition - should be trained up the last month in the forecasting partition." [he wrote "petition"; read as partition]
- Consequence for F5: forecasting uses the same rule as the other run types, the training end of its own partition entry. It does not pass "no bound". One rule for all three run types.
- Open detail for the build (session's note, not Simon's): with the command-line month override, the forecasting frame ends at the override month, before the partition's training end (`views_pipeline_core/data/partitions.py:91-92`, Checked). The build must find how the override reaches views-hydranet and treat the override month as the training end in that case; test calendar C7 gets a second variant for it.

**Decided 2026-12-12, row 3 (guards G1–G5):** Simon: "Yes."

**Simon's statement of the partitions, 2026-12-12 (the specification the fix is built to):** calibration and validation each split into a training set and a test set; the test set is the last 48 months of the partition and the rest is training. Forecasting has no test set: the whole partition is training. Validation is calibration plus 48 months: its training set is the full calibration partition, its test set the next 48 months.

**Requirement from Simon, 2026-12-12 (no month counts in the code):** "48 should also not be hard coded anywhere here. Everything need to ensure that the partitions are correct and that we can test that they are correct should be derivable [...] from one or more of the config files that gets defined in views models. [...] I don't want any month count and stuff hard-coded inside this model class. That'll just break down the road."

What this fixes in the plan:

- **Package code** reads three things and computes the rest. From the model's `config_partitions.py`: the training range and the test range of the run type. From `config_hyperparameters.py`: `steps` (and `time_steps`, which the config check already ties to `len(steps)`, `config_initializer.py:742`). From the command line: the run type. Test length is `test_end - test_start + 1`; the number of forecast origins is test length minus `len(steps)` plus 1 (`hydranet_manager.py:380-388`). No 36, 48, 13, 121 or 456 appears in package logic.
- **Checked 2026-12-12:** a search of `views_hydranet/` for month counts next to time-related words found none in logic. The hits are comments, and one default `steps: int = 48` in a diagnostic helper (`utils/rollout_diagnostics.py:44`, not on the training or forecasting path).
- **Tests** take a partition table and hyperparameters in the same format as the real files. They use small made-up tables, so a rule that only works for one set of numbers fails.
- **Change to part 7's plan:** calendar C9 copied the real numbers (121-456 / 457-504 / 36) into a views-hydranet test. That copy goes stale when views-models moves the partitions (it did on 2026-06-09). C9 is dropped. The real table is checked where it is used: guard G1 runs on every training run with the real config.
- **Checked 2026-12-12 in views-models (`98cfcbd4`):** every model folder has its own copy of `config_partitions.py` (192 copies, 10 variants). The 37 HydraNet model folders all state the same ranges (121-456 / 457-504, 121-504 / 505-552), in 3 file variants. Nothing makes the copies agree. Not ours to change; candidate for the views-models issue in row 8.

**Decided 2026-12-12, row 4 (saved model without a record of its training months):** Simon: "Yes we should refuse." Evaluation and forecasting refuse such a model. Every model saved before the fix is in this group.

**Note from Simon, 2026-12-12 (run log / model card):** he wants a run log or model card in views-pipeline-core at some point. His caution: a run log is the truth about what was logged during training, not about what was trained; the two must be the same, and a run log alone does not guarantee that. Consequence for G1 and G2: the months written into the model's record are measured on the data that training draws its windows from, never copied from the config, and G1 stops the run when the measured months differ from the partition's training range. A later run log can copy from that record.

**Decided 2026-12-12, row 5 (forecasting with a model trained in an earlier month):** Simon chose "Refuse". Forecasting only runs with a model trained up to the last month of the forecasting data. No gap limit and no number in the code. Consequence he accepted: every monthly forecast needs a model trained that same month.

**Decided 2026-12-12, row 1 (build the fix):** Simon: "Yes, build the fix." Built as epic #696: stories #697 (training cut), #698 (evaluation and forecasting read the config, no fallback), #699 (check before training, record in the saved model), #700 (refusals at evaluation and forecasting), #701 (record the outcome); tracking checklist #702. One branch and one pull request per story, merged in order. Row 6 (planted bugs as a script) is settled without a script: the bugs are planted by an independent reviewer per story and the tables go into the pull requests.

**Design fact found while planning (Checked in a real run record, `pod_deliverables/2026-12-06_nb_realrun/mellow/mellow_sampler/emission_manifest.json`):** the config that reaches the package holds the partition table (`calibration`, `validation`, `forecasting`, each with `train` and `test`). The fix reads it from there. `FeatureScaler.fit_transform` applies fixed transforms only and computes nothing from the data (Checked in `feature_scaler.py`).

## 10 · Sources that the library does not hold

Citations from the reviewers' memory, **unverified**. The first group would have answered a question
this investigation could not answer from the library (rolling-origin evaluation design and leakage).

- Kaufman et al. 2012, Leakage in data mining, doi:10.1145/2382577.2382579
- Kapoor & Narayanan 2023, Leakage and the reproducibility crisis, doi:10.1016/j.patter.2023.100804
- Tashman 2000, Out-of-sample tests of forecasting accuracy, doi:10.1016/S0169-2070(00)00065-0
- Bergmeir & Benítez 2012, doi:10.1016/j.ins.2011.12.028; Bergmeir, Hyndman & Koo 2018, doi:10.1016/j.csda.2017.11.003
- Cerqueira et al. 2020, doi:10.1007/s10994-020-05910-7
- Sculley et al. 2015 (NeurIPS version; the library has the 2014 workshop paper)
- Papadakis et al. 2019, Mutation testing advances, doi:10.1016/bs.adcom.2018.03.015
- Petrović et al. 2021, doi:10.1109/TSE.2021.3107634; Just et al. 2014, doi:10.1145/2635868.2635929
- Khorikov 2020, Unit Testing, ISBN 9781617296277
- Parnas 1972, doi:10.1145/361598.361623; Garlan et al. 1995, doi:10.1109/52.469757
- Adkins et al. 2020, ch. 6 (only ch. 2 and 13 are in the library)

## 11 · Independent attack on the central claim

Done 2026-12-12, report `10_falsify_month_ranges.md` (Read; I did not re-run its probes).

**Verdict: no hard falsification.** With today's 37 HydraNet configs, one data file per run type and
no override flag, the reviewer found no place outside part 2's list that changes the months used.
The claim is false as a statement of completeness: four soft findings, none in views-hydranet's
training path, each needing an unusual setting or touching records only.

1. **Evaluation in views-pipeline-core** (`data/model_path.py:651-659`, `managers/evaluation/stage.py:273-311`, `modules/validation/adapter.py:423-474`): if a model's raw-data folder holds two cache files for one run type, the one with the later file name supplies the observed values, whatever its age; observed values that are 12 months short are accepted without warning; with fewer cells the join can score a forecast against another cell's value. None of the 15 HydraNet models with a cache on this machine has two files.
2. **Sweep:** the number of forecast steps can come from the sweep file after the only check on it. All 37 sweep files say 36 today. After the fix the training cut no longer depends on the step count, so this stops affecting training months.
3. **`--override_timestep`** writes a second, 37-month forecasting range into the run record; no reader found.
4. **Records state a training range the model did not train on** (the saved metric record and the training-run config carry 121–456 for a model trained on 121–468). Guard G2 (measured months in the sidecar) is the answer inside views-hydranet.

**Part 2 corrected:** the curriculum's threshold statistic (largest per-cell count of non-zero
months) is inflated by more than part 2 said. Measured by the reviewer on one cached calibration
frame (`keen_orbiter`, 121–504): sb 311 against 276 on the table's training months, ns 114 against
84 (1.36×), os 178 against 158. 36 of the 37 configs use a sampling strategy that reads it. The fix
removes this (F2: the curriculum only receives cut data).

**Not covered by the attack:** no end-to-end run; views-evaluation, views-frames and the
data-fetch service; ensembles containing HydraNet models; whether any real run ever had two cache
files, an override month, or a swept step count.

Findings 1 and 3 are in views-pipeline-core, which is shared. They are candidates for issues there
(decision row 8).

## 12 · What was built (2026-12-12 and 2026-12-13, epic #696)

The fix is merged to `development` (merge commit `0065df1`). It is not released: the package
version on `development` is still 0.1.17, and a release is Simon's decision. Everything below is
Checked in the session that built it unless it says otherwise.

### The four pull requests

| Story | Pull request | What it does |
|---|---|---|
| #697 | #703 | Training ends at the last training month of the run type's partition entry, read from the config (`config[run_type]["train"]`). The old rule (`get_train_volume`, "data minus forecast length") is deleted. |
| #698 | #704 | Evaluation and forecasting read their months from the same entry, through the same method. The silent fallback (one origin, no month cut) is gone. The data cannot be loaded without an end month. The three partition keys are declared in the config schema. |
| #699 | #705 | Before training, the months the data actually holds must equal the training range (first, last, count), and no month between may be missing. A trained model carries the months it was trained on, measured on the data; the saved model's record holds them and the package version (#595). |
| #700 | #706 | Evaluation and forecasting refuse: a model with no record of its training months; a model whose last training month is not before the first scored month; a forecasting model not trained up to the last month of the data. The run also stops if the data does not reach the month the partition names. |

Size (Checked with `git diff --stat 915ad57 origin/development`): package code 7 files, +349 −42
lines; tests 27 files, +1493 −201 lines. The plan estimated about 70 lines of package code. The
difference is the run-time checks and their error messages.

### What changed against the plan in section 2

- F5 (forecasting passes "no bound") was replaced by Simon's decision of 2026-12-12: one rule for
  all three run types. Forecasting cuts at the training end of its own entry.
- The partition is read from the config (`config[run_type]`), not from views-pipeline-core's
  private `_partition_dict`. The config already carried the table (section 9, design fact).
- No month count is written in the package code or the tests. The tests use ten made-up partition
  tables that differ in every length.
- Added beyond the plan, each found by a review or an audit during the build:
  - a data file with a month missing in the middle is refused (the volume fills a missing month
    with zeros, so it was trained on as "no events");
  - a data file that ends before the last test month is refused at evaluation (origins are
    counted from the end of the data, so they all moved earlier; risk register C-272, open since
    2026-08-15);
  - a forecast on a run whose run type is not `forecasting` is refused;
  - the recorded package version says "source tree" when the code did not run from the installed
    package, instead of naming an older installed version.

### How we know it works

| | Before the fix | After |
|---|---|---|
| Story 1 tests (24 at first) | 19 failed, 5 passed | all passed |
| Story 2 tests (17 at first) | 15 failed, 2 passed | all passed |
| Story 3 tests (33 at first) | 30 failed, 3 passed | all passed |
| Story 4 tests (22 at first) | 22 failed | all passed |
| Guard test file `tests/test_training_months_match_partition.py`, final | | 145 passed |
| Full suite as CI runs it, local | 3102 passed, 0 failed (untouched `development`) | 3265 passed, 0 failed |

- CI was green on each of the four pull requests before its merge (lint, build, tests on
  PyTorch 2.15).
- The pinned weights of `tests/golden/body_loop_golden.json` are reproduced unchanged. The golden
  file was not regenerated.
- Checked on real data: one real calibration file (`calibration_datafactory_df.parquet` of the
  2026-12-06 run) holds months 121 to 504 with none missing, so the new checks pass on it. A
  reviewer found the same for four cached files in views-models (Read from its report).

### The bug-planting audits

For each story an independent subagent with a clean context planted bugs in the package code and
ran the tests against each one. No tool was added (owner decision 2026-11-15); the tables are in
the pull requests.

| Story | Bugs planted | Caught at first | Verdict at first | After one round of added tests |
|---|---|---|---|---|
| #697 | two rounds | | WEAK, then HOLDS | the narrow survivors closed and verified |
| #698 | 38 | 32 | HOLDS | the 4 survivors that mattered re-planted: all caught |
| #699 | 52 | 35 | WEAK | 14 survivors re-planted: all caught |
| #700 | 54 | 43 | WEAK, narrowly | 11 survivors re-planted: all caught |

The audits and reviews found real gaps that the author's tests had missed: the missing month
inside the data, the package version from an older installed copy, a record of two true/false
values read as months, and that no test checked that a refused model makes no forecast before the
refusal. Each is fixed or tested in the pull request where it was found.

### What this means in use

- Every model saved before the fix is refused at evaluation and forecasting until it is trained
  again (Simon, 2026-12-12).
- Every monthly forecast needs a model trained that month (Simon, 2026-12-12). A forecasting run
  whose newest month is not in the data yet is refused; `--override_timestep` names the last
  month the data holds.
- The record of training months is plain JSON beside the weights and is believed as written. It
  guards against an honest mistake, not against a record edited by hand.

### Not proven

- A real run on a pod with a real model config. Nothing was trained or evaluated outside the
  small made-up tables of the tests.
- A real sweep. The in-memory path a sweep takes is tested.
- The size of the effect on scores. No model was retrained. Every result before the fix keeps its
  asterisk (section 7).
- That every model's data file starts at its partition's first training month. Five real files
  were checked (one here, four by a reviewer). A file that does not will now stop the run.
- The PyTorch version on the pods. CI runs 2.15, the development machine 2.6.

### Found on the way, not fixed (risk register on `development`)

- C-435: the partition table reaches the package through a merge in views-pipeline-core that
  this package does not own.
- C-436: `scheduler: "plateau"` passes the config check and crashes at the end of the first
  lesson. No model config uses it.
- C-437: with the loss balancer unfrozen, the `WarmupDecay` scheduler does not know the
  balancer's parameter group: silent on PyTorch 2.6, a crash on 2.15. All 37 model configs freeze
  the balancer. Whether the balancer should follow the schedule is a design decision.
- C-438: the emission manifest's `package_version` still names the installed distribution.
- C-434 (the #695 defect) and C-272 are resolved there.

### Decisions that now need Simon, one at a time

1. A release that carries the fix, and its version number.
2. Telling views-models that existing models must be trained again, and that a monthly forecast
   needs a model trained that month.
3. Which model configurations are rerun, and with which money and pods.
4. The readability work of section 5.
5. The corrections of older records listed in section 8.
6. The scheduler questions C-436 and C-437.
7. Issues on views-models and views-pipeline-core (section 9, row 8).

## 13 · Rehearsal on a pod (2026-12-13)

Simon asked for one real run on a pod before any release. The views-models session ran it; its
files are in `pod_deliverables/2026-12-13_hydranet_695_rehearsal/`. Everything below marked
"checked" was checked by this session in those files after they came back.

**Set-up.** Model `mellow_counter`, 30 lessons (a rehearsal, not fit to deliver), views-hydranet
installed from GitHub at commit `0065df1` (the merge of epic #696; it still reports version
0.1.17), views-pipeline-core 3.6.0, torch 2.15.0. Three parts.

| Part | Run | Training months (log line and saved record) | Forecast months | Ended |
|---|---|---|---|---|
| 1 | calibration, train and evaluate | 121 to 456 (336) | 13 origins; the first 457-492, the last 469-504 (the last as reported from the pod, 12 origins were not brought back) | FAILED at scoring |
| 2 | forecasting, no override month | 121 to 563 (443) | 564 to 599 | OK |
| 3 | forecasting with `-o 562` | 121 to 562 (442) | 563 to 598 | exit 0 |

**What it shows (checked).** In all three parts the model trained to the last training month of
its partition entry, the saved record holds the months measured on the data, and the forecast
starts the month after. The data files have no missing month.

**What went wrong (checked).** The forecasts of the three count targets hold infinite values in a
few cells. Part 2, `lr_sb_best`: 18 infinite values; 94 of 64,818 cells hold a value above one
million or an infinite one; the first such cell appears in forecast month 573 (step 10) and the
number grows to the end of the horizon. Part 1 was refused by views-evaluation for this reason
(`ValueError: Input contains infinity`). Parts 2 and 3 do not pass through views-evaluation and
ended as successes with the infinite values in the files.

**What is known about the cause.**
- Checked: the fix changed no forecasting code (diff `v0.1.17..0065df1`: manager, train_model,
  training_engine, config_initializer, model_artifact_fetcher, volume_handler, volume_sampler).
- Checked: the 300-lesson `mellow_counter` of 2026-12-05, before the fix, has no drift line in its
  log and a largest forecast value of about 122.
- Checked with a control run (Simon's go, same pod, same day): the same model, same seeds, 30
  lessons, on released views-hydranet 0.1.17 from PyPI, stopped after the first origin. It
  overflows too, and more. First origin (months 457-492), infinite values in `lr_sb_best`,
  `lr_ns_best`, `lr_os_best`: 60, 11, 15 with the fix; 633, 254, 273 without it. Drift lines: 59
  with the fix, 315 without (reported from the pod; the control's 315 checked in `control/drift.txt`).
  So the infinite values come from too few lessons together with #707, not from the fix. One run
  on each side: the size of the difference means nothing, only that both overflow.
- Older than the fix, filed as views-hydranet#707: at forecast time nothing stops at the ceiling
  of 1000 that the log line names, and nothing checks the values after `expm1`.

**Month 563 (checked, views-models#802).** Part 2 took its last training month from the calendar.
Month 563 holds 3, 1 and 2 cells with deaths (sb, ns, os); month 562 holds 541, 235 and 217. The
model trained on that nearly empty month as its newest one. The new checks cannot see this.

## 14 · Released as 0.1.18 (2026-12-13)

Simon asked the data factory, post-processing, FAO API and views-models sessions whether the
nearly empty newest month (month 563, November 2026, in a run made on 13 December) is handled.
None handles it; it exists with or without the fix, and the fix only adds it as one training
month. He then approved the release.

- Version bump: pull request #708, merged to `development` as `ae3ca71`.
- Rehearsal upload to TestPyPI from that commit: green (run 49108532426).
- GitHub release `v0.1.18` on `ae3ca71`; upload to PyPI green (run 49108645624).
- Checked: the wheel downloaded from PyPI (sha256 starts `c3767fe8618f3e66`) holds the seven
  changed package files byte for byte as on `development`.

Open and tracked elsewhere: the nearly empty month (views-models#802 and #805,
views-datafactory#748 and its pull request #758, views-faoapi#793, views-postprocessing#379);
no stop for a forecast that grows without bound (views-hydranet#707). Not shown: a full-length
run with 0.1.18.

## 15. The stop for a forecast that is not finite (2026-12-14, views-hydranet#707)

Found during the rehearsal of section 13, older than the #695 fix, and fixed on its own.

- Merged to `development` as pull request #709 (merge commit `dcfa693`). Not released: 0.1.18
  does not hold it.
- A forecast is refused with an error if any value is NaN or infinite after the inversion to
  counts, and in point mode again after the collapse over draws. Nothing is bounded or replaced.
- The second check was not in the first version. An independent reviewer found, with no bug
  planted, that a float32 mean over draws that are each finite can be infinite.
- Three rounds of planted bugs, 42 in total; the final tests catch 40. One of the other two is
  caught by `tests/test_integrity_guardian.py`, and one changes no behaviour.
- 8 existing tests in `tests/test_ranker_raw_score_emit.py` expected infinite counts to be
  delivered. Rewritten to the new rule, none deleted.
- Checked on delivered files: the 300-lesson `mellow_counter` run holds 0 values that are not
  finite in 91 million (largest 325); the 30-lesson forecast of section 13 holds 32 in 224 million.

Open in #707: whether to refuse a value that is finite but impossible as a count. Not shown: a
run with a real model on a pod.

## 16. The rule for a forecast far above the training data (2026-12-14, ADR-082)

Answers the question section 15 left open. Decided as ADR-082, then built as epic #713.

- Merged to `development`: the ADR as pull request #712 (`34165f9`), the rule by itself as
  pull request #716 (`f83d892`), its connection as pull request #717 (`b77771f`). Not released.
- A forecast of a body that estimates its target is refused when any value of a regression
  target is above `max_forecast_to_training_ratio` times the largest value of that target in
  the months the model records as trained on. Nothing is bounded or replaced. Checked in the
  target's own units after the inversion, on every draw, and in point mode again after the
  collapse.
- The factor is a required configuration field with no default. Owner decision: 1000, one
  number, each target against its own maximum. Ranking bodies are not covered (#711).
- The largest training values are read from the data of the run when the forecast is made.
  No model has to be trained again.
- Checked on the real history through the new code: each month from 241 to 563, treated as a
  forecast against all months before it, passes at a factor of 1000 (323 months; largest
  multiples sb 1.57 at month 512, ns 0.82, os 0.28). Month 172 against the 51 months before it
  is 89.8 times: refused at a factor of 10, delivered at 100 and 1000.
- Two independent bug-planting passes. Pass 1: 88 planted, 13 survived. Pass 2, aimed at
  combinations: 20 planted, 14 survived. After each pass tests were added; all 20 of pass 2
  and 8 of the 13 of pass 1 are now caught (the other 5 are explained in pull request #717).
  The last re-run was made by the author's session, not by an independent reviewer.
- Faults the passes found in the code itself, both small and fixed: an unclear error for a
  month range with its last month before its first; `FeatureScaler.to_own_units` read another
  transform than the volume inversion for a column listed under two transforms.
- Found on the way, not fixed: a column listed under two transforms is transformed twice and
  brought back once (views-hydranet#718). Not checked: whether any configuration in
  views-models does this.

Before a release: every model configuration in views-models must state the factor
(views-models#810; reminder views-hydranet#710). Not shown: the individual draws of a healthy
model on a pod. Every origin now logs the largest forecast value as a multiple of the largest
training value, so the first pod run gives that number.

## 17. Released as 0.1.19 (2026-12-14)

- Published from `development` commit `8968130` (tag `v0.1.19`, version change in pull request
  #719), after a green rehearsal on the same commit. It holds sections 15 and 16.
- Order kept: views-models pull request #811 (the factor in the 32 configurations with an
  estimating body, none in the 5 ranking ones) was merged to views-models `development`
  first. No pod had installed anything before the release.
- Checked before publishing: all 37 HydraNet configurations build with the release candidate
  for calibration, validation and forecasting (111 of 111), and still build on 0.1.18. The
  merge of meta, hyperparameters and partitions was an imitation of views-pipeline-core's.
- Checked after publishing: the wheel downloaded from PyPI says 0.1.19 and its package is
  identical to the commit (66 Python files, no difference).

Not shown: any model trained with 0.1.19. Open: sweep configurations state no body, so which
of them need the factor is not settled (views-models#810, views-hydranet#710); the first pod
run gives the multiples of the individual draws (the log line of section 16).
