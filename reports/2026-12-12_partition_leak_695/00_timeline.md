# Part 0 · Timeline: when the training cut stopped matching the test set

All claims here are **Checked** on 2026-12-12 in git history or old code, unless marked. Commit authors are as git records them; git cannot show whether an AI session typed a commit.

## The short version

The training rule never changed: "train on everything except the last 36 months of the data". It was correct as long as evaluation also used "the last 36 months of the data", with one origin. On **2026-01-28** evaluation was changed to rolling origins that cover the whole test window. The training rule was not changed with it. From that commit on, the first months of the test window are both trained on and scored: 11 months at first, 12 from 2026-03-03 (corrected 2026-12-12, see the end).

Forecasting is a separate, older problem: the same rule has always dropped the latest 36 months of a forecasting frame.

## The steps

| Date | Commit / place | What the code did | Overlap between training and scored months |
|---|---|---|---|
| to 2025-01-30 | Original pipeline. `conflictNet/src/utils/utils.py:357`; `views_pipeline/models/purple_alien/src/utils/utils.py:363`; partitions in `views_pipeline/common_configs/set_partition.py` | Own partitions with a 36-month test set (calibration train 121–396, predict 397–432). Data fetched from train start to predict end. Training: `views_vol[:-config.time_steps]` (comment: "Not using the last 36 months - these ar for test set"). Evaluation: one origin, the last 36 months (`utils_prediction.py:66`). | None. Training ends at 396 = the partition's training end. |
| 2025-01-07 | views-hydranet `a688ad3` ("almost working", author Dylan): HydraNet ported into the views-pipeline-core manager | Data and partition now come from views-pipeline-core, whose calibration test set is 48 months (`data/dataloaders.py:80` at `c590ec8`: test (397, 444)); the frame runs to the test end. Training rule unchanged (`utils.py:359`). Evaluation unchanged: the last 36 months. | None. Training used 121–408 and evaluation 409–444. But training now ended 12 months **after** the partition's stated training end (396), and only 36 of the 48 test months were evaluated. The code and the partition table had stopped agreeing; nothing depended on it yet. |
| 2026-01-28 | views-hydranet `5851a9c` ("Finalize evaluation robustness suite", author Polichinl) | Evaluation changed to rolling origins: `num_windows = 12` for calibration and validation, origins from the new `get_rolling_origin_indices`, each scoring 36 months. Later 13 windows, derived from the partition (`hydranet_manager.py:388` today). Training rule not touched. | **Starts here.** The partition table was then train 121–444, test 445–492 (views-models `8dfe98aa`, 2025-10-20), so training used frame minus 36 = 121–456. The 12 origins forecast from months 446…457 (`last_origin = total_months - time_steps - 1` is the last input month). Scored months 446–456 were trained on: **11 months**. |
| 2026-03-03 | views-hydranet `290b2d3` | The number of origins is now derived from the partition: `test_end - (test_start - 1) - time_steps + 1` = 13. The first origin forecasts from the first test month. Training rule not touched. | **12 months** (445–456 then; 457–468 after the June bump). |
| 2026-02-01 | `f7031f0`, `05eaa6d`, `c64c50c` (sampler refactor) | The same rule moved into `VolumeSampler.get_train_volume` (`slice_time(0, total_t - len(steps))`). A test and the contract document were written that state it (`tests/test_volume_sampler.py:82`, `docs/CICs/VolumeSampler.md:31`). | Unchanged; the rule is now pinned by a test. |
| 2026-06-09 | views-models `5c1aee88` | Partitions moved 12 months: calibration train 121–456, test 457–504. | Unchanged in kind: months 457–468 in training. |
| 2026-07-25, 2026-08-15 | dossiers and `partition_audit.py` | "No leakage" verified from the partition config and from the emitted months. | Not detected (see part 1). |
| 2026-12-12 | #695 | Found from the curriculum maxima in a training log. | |

## Forecasting

- The rule `[:-time_steps]` has no branch for forecasting, in the original code or now. A forecasting frame ends at the last observed month, so training has always stopped 36 months before it. Old code: `get_train_tensors` is called for every run type; `generate_forecast.py:66` says "you havn't trained a real forecast partition model yet".
- Confirmed on a delivered run: FAO delivery of `purple_alien`, 2026-11-25, views-hydranet 0.1.10: frame 1990-01..2026-10, training ended 2023-10.
- So this part was not broken by a refactor. It was never right for forecasting, and went unnoticed because the forecast still starts from the latest month (the model reads the full history at inference).

## What this corrects

- Simon (2026-12-12): the code worked until a refactor. **Correct for calibration and validation**: the leak starts with the evaluation refactor of 2026-01-28.
- My first statement the same day, that the cut "was written in the February refactor": wrong commit. The February sampler refactor only moved the rule.
- My later statement that the break is "at the join between HydraNet and the views pipeline, not inside the refactored code": half right. The join (2025-01-07) made the frame longer than the rule assumed, and the 2026-01-28 refactor turned that into a leak.

## Corrected 2026-12-12 (found by the part 5 reviewer, then Checked by me in git)

- The first version of this file gave the January 2026 training range as 121–408 and the overlap as 12 months from 2026-01-28. Both wrong. The table had been 121–444 / 445–492 since 2025-10-20 at the latest, so training was 121–456; the overlap was 11 months with the 12 origins of `5851a9c`, and became 12 with the 13 origins of `290b2d3` (2026-03-03).
- Not checked: which partition table applied between 2025-01-07 and 2025-10-20, and whether the single-origin evaluation of that period overlapped training (by the same arithmetic it did not: one origin on the last 36 months, training on everything before).

- Found by the part 7 reviewer, Checked by me (`conflictNet/src/utils/utils.py:286,356`): in the original pipeline the training **targets** were cut (`views_vol[:-config.time_steps]`), but the choice of **where to place a training window** was not. `get_train_tensors` hands the uncut `views_vol` to `get_window_index`, which counts events per cell over all months, the 36 test months included. So "Overlap: None" in the first row holds for training targets only. Today's code has the same property in the curriculum statistics (`curriculum.py:62-77`); it is older than #695 and is not caused by it. Size of the effect: not measured.

## Open

- Whether any run between 2026-01-28 and the datafactory migration received a shorter frame (Inferred: no; the code path is the same).
- Validation run type: by the same arithmetic, validation training includes 505–516 (Inferred; part 2 checks it).
