# Part 0 · Timeline: when the training cut stopped matching the test set

All claims here are **Checked** on 2026-12-12 in git history or old code, unless marked. Commit authors are as git records them; git cannot show whether an AI session typed a commit.

## The short version

The training rule never changed: "train on everything except the last 36 months of the data". It was correct as long as evaluation also used "the last 36 months of the data", with one origin. On **2026-01-28** evaluation was changed to rolling origins that cover the whole test window. The training rule was not changed with it. From that commit on, the first 12 months of the test window are both trained on and scored.

Forecasting is a separate, older problem: the same rule has always dropped the latest 36 months of a forecasting frame.

## The steps

| Date | Commit / place | What the code did | Overlap between training and scored months |
|---|---|---|---|
| to 2025-01-30 | Original pipeline. `conflictNet/src/utils/utils.py:357`; `views_pipeline/models/purple_alien/src/utils/utils.py:363`; partitions in `views_pipeline/common_configs/set_partition.py` | Own partitions with a 36-month test set (calibration train 121–396, predict 397–432). Data fetched from train start to predict end. Training: `views_vol[:-config.time_steps]` (comment: "Not using the last 36 months - these ar for test set"). Evaluation: one origin, the last 36 months (`utils_prediction.py:66`). | None. Training ends at 396 = the partition's training end. |
| 2025-01-07 | views-hydranet `a688ad3` ("almost working", author Dylan): HydraNet ported into the views-pipeline-core manager | Data and partition now come from views-pipeline-core, whose calibration test set is 48 months (`data/dataloaders.py:80` at `c590ec8`: test (397, 444)); the frame runs to the test end. Training rule unchanged (`utils.py:359`). Evaluation unchanged: the last 36 months. | None. Training used 121–408 and evaluation 409–444. But training now ended 12 months **after** the partition's stated training end (396), and only 36 of the 48 test months were evaluated. The code and the partition table had stopped agreeing; nothing depended on it yet. |
| 2026-01-28 | views-hydranet `5851a9c` ("Finalize evaluation robustness suite", author Polichinl) | Evaluation changed to rolling origins: `num_windows = 12` for calibration and validation, origins from the new `get_rolling_origin_indices`, each scoring 36 months. Later 13 windows, derived from the partition (`hydranet_manager.py:388` today). Training rule not touched. | **Starts here.** Training still uses frame minus 36 (121–408 then; 121–468 with today's partition). The rolling origins score the whole test window, so its first 12 months are in training. |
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

## Open

- Whether any run between 2026-01-28 and the datafactory migration received a shorter frame (Inferred: no; the code path is the same).
- Validation run type: by the same arithmetic, validation training includes 505–516 (Inferred; part 2 checks it).
