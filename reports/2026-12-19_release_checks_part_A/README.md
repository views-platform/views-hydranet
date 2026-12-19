# Checks before the release of part A (story #788)

Checks before the release of part A, run on 2026-12-19 on `development` at `482eab4` (after story #787). Development machine, torch 2.6.0, one laptop GPU. Nothing was written in views-models.

## 1. All model configs build

All 37 model configs of views-models that name a `body` build through `HydraNetConfig` on the candidate. The result is the same, config by config, as on the code before story #787.

## 2. The eight production models trained in December 2026 load and forecast

**Deviation from the plan, and why.** The manager's own route could not run on this machine: the machine's memory watchdog stopped it twice at 8.5 GB, while it was still preparing the data, because other programs held most of the memory. So the check took a leaner route:

- the history (months 121 to 562, 360 x 720 cells) was prepared in blocks of 24 months by the package's own classes (`DataFetcher.standardize_raw_df`, `DataSniffer`, `FeatureScaler`, `VolumeHandler`) and joined along time;
- the saved model was loaded by `ModelArtifactFetcher` (checksum, record, body, training months);
- the forecast object was built with the settings `InferenceOrchestrator` holds, and the forecast was `HydraNetInference.generate_posterior_samples` at full size on the GPU: 4 passes x 4 trajectories, 36 months;
- the largest training values of ADR-082 came from the package's own function, block by block.

Not exercised at full size: the manager's data route as one piece, and the orchestrator's steps after the forecast (the frames). Check 3 exercises both at a small size. Diagnostic plots were off.

**Result.** All eight forecast without an error and without a stop by the size limit. In every one: every value finite, no negative value, every delivered count a whole number, all 16 trajectories different, every gate probability between 0 and 1. The recorded body and training months (121 to 562) of every model matched its config.

| model | body | composition | seconds | GPU peak (GiB) | largest delivered value | December values that were not whole |
|---|---|---|---|---|---|---|
| blazing_meteor | `nll_softplus_mixture_nb` | `threshold_gate` | 1213 | 3.67 | 1460 | 37170 |
| blue_stranger | `nll_softplus_mixture_nb` | `soft_gate` | 1829 | 3.67 | 1098 | 28823 |
| bold_comet | `nll_softplus_mixture_nb` | `threshold_gate` | 355 | 3.67 | 11611 | 54070 |
| bright_starship | `nll_softplus_nb` | `soft_gate` | 288 | 3.63 | 4312 | 23457 |
| heavy_freighter | `nll_softplus_nb` | `soft_gate` | 289 | 3.63 | 5863 | 42211 |
| pink_pirate | `nll_softplus_mixture_nb` | `soft_gate` | 370 | 3.67 | 1671 | 23086 |
| purple_alien | `nll_softplus_mixture_nb` | `soft_gate` | 982 | 3.67 | 2198 | 21257 |
| violet_visitor | `nll_softplus_nb` | `threshold_gate` | 366 | 3.63 | 2557 | 49547 |

The largest training value is 35,767 (state-based), 1,669 (non-state) and 212,017 (one-sided); the limit is 1,000 times that. The seconds differ because the laptop's GPU limited its own power for part of the time (18 W at 81 degrees); they say nothing about the code.

**Beside the forecast the same saved model delivered in December (package 0.1.19).** Same weights, same input data; the random numbers differ by design. Per kind of violence and forecast month, never pooled over months. World total = sum over the 64,742 land cells, mean over the 16 trajectories (new) or 16 draws (December), then the mean over the eight models. The ratio and the gate columns give the smallest and the largest of the eight models.

| kind | month | world total, new | world total, December | new / December, range over models | cells above 0, new | cells above 0, December | gate probability, new against December (%), range over models |
|---|---|---|---|---|---|---|---|
| sb | 1 | 4099 | 4326 | 0.84 to 1.07 | 297 | 295 | -0.9 to +0.8 |
| sb | 6 | 2649 | 2598 | 0.94 to 1.10 | 227 | 226 | -1.6 to +1.4 |
| sb | 12 | 2649 | 2600 | 0.95 to 1.08 | 222 | 225 | -1.3 to +1.3 |
| sb | 18 | 2553 | 2630 | 0.92 to 1.11 | 222 | 223 | -1.3 to +1.6 |
| sb | 24 | 2663 | 2549 | 0.97 to 1.21 | 223 | 221 | -1.5 to +2.1 |
| sb | 36 | 2607 | 2603 | 0.85 to 1.10 | 221 | 224 | -2.0 to +2.2 |
| ns | 1 | 754 | 729 | 0.85 to 1.69 | 63 | 65 | -2.9 to +1.1 |
| ns | 6 | 374 | 367 | 0.78 to 1.25 | 34 | 34 | -2.9 to +1.4 |
| ns | 12 | 367 | 362 | 0.72 to 1.21 | 34 | 34 | -2.8 to +2.0 |
| ns | 18 | 357 | 362 | 0.77 to 1.31 | 34 | 33 | -2.7 to +1.1 |
| ns | 24 | 354 | 362 | 0.82 to 1.54 | 33 | 34 | -3.3 to +1.6 |
| ns | 36 | 375 | 375 | 0.89 to 1.17 | 33 | 34 | -3.3 to +1.6 |
| os | 1 | 561 | 580 | 0.73 to 1.18 | 68 | 69 | -1.5 to +0.8 |
| os | 6 | 423 | 378 | 0.66 to 1.91 | 43 | 42 | -4.0 to +2.0 |
| os | 12 | 377 | 375 | 0.47 to 1.93 | 42 | 44 | -3.5 to +2.9 |
| os | 18 | 341 | 328 | 0.77 to 1.41 | 42 | 42 | -2.4 to +2.3 |
| os | 24 | 358 | 380 | 0.64 to 1.26 | 42 | 43 | -3.5 to +1.0 |
| os | 36 | 355 | 376 | 0.65 to 1.62 | 40 | 44 | -5.3 to +0.9 |

At month 1 the gate probability depends only on the history and the dropout mask, so it checks the leaner data route against December's: the difference is between -2.9% and +1.1%, with both signs among the models.

This comparison is a check that the software gives forecasts of the same kind as before. It is not an evaluation: there are no observed values in it.

## 3. One model trained and forecast end to end

Through `main.py -r forecasting --train --forecast --saved`, that is the manager's whole route, on the GPU. A copy of one model's config (`nll_softplus_mixture_nb`, soft gate) with two changes: 5 lessons instead of 300, and a window of 96 x 96 cells (7,630 land cells) cut from the same December data, because the full grid does not fit in this machine's free memory. The window is for this software check only.

- Exit 0 after 7 minutes: 5 lessons, the BatchNorm pass, the model saved with its record (body, `n_head_samples` 4, training months 121 to 562), then loaded and forecast.
- The log states the learning rate once per lesson, what is fed back (`a draw`, from `mixture_nb`), and that the forecast is in deaths with no inverse transform.
- Six forecast files written by the pipeline: 274,680 rows x 16 columns each, months 563 to 598; every count whole, finite, not negative; the 16 columns all different; probabilities between 0 and 1.
- Largest forecast value as a multiple of the largest training value: 0.03 (state-based), 23.2 (non-state), 0.006 (one-sided), limit 1,000. A model of 5 lessons is hardly trained.

## Not shown by these checks

- The manager's route at full size, and any real model on torch 2.16.0. The automatic checks run the test suite on torch 2.16.0; no saved model has forecast on it with this code. A production run happens on a pod with torch 2.16.0, so the first rehearsal there is the first such run.
- That any score changes. There are no observed values here.

## Files

- `configs_build.py`: check 1. `results/configs_candidate.json`: its result.
- `make_mirror.sh`: copies a December model, its configs and its input data out of views-models into a temporary folder.
- `lean_forecast.py`, `lean_chain.sh`: check 2. `results/lean_<model>.json`: one result per model. `summarise.py` prints them.
- `small_run.sh`: check 3. `results/small_forecast_check.json`: what its forecast files hold.

The shell scripts hold the paths of the temporary folder they ran in.
