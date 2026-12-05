# PREREG (FROZEN 2026-12-04): does a ranking body order conflict cells better than a count body? (exploratory)

Status: FROZEN 2026-12-04, approved by Simon ("yes", 2026-12-04). Written 2026-12-02. No result from the ten
models exists yet. Any change after this point is an amendment, dated and stated as one.

**This is our first ranking experiment, and it is exploratory** (Simon, 2026-12-02). No single number decides
it: not the 0.05 margin, and not whether a body beats its own gate. The numbers are read together, with an
open mind.

Experiment: views-platform/views-models#729. Models: views-models `development` at `6946609d` (2026-12-04: rankers on
`listwise_loggain_softplus_point`, both arms on `loss_normalization: 'initial'`/10, floor views-hydranet 0.1.16).
Package: views-hydranet 0.1.16 (0.1.15: a ranker's forecast is its raw score, not `expm1` of it; 0.1.16: the run's
manifest labels that output `"score"`).

Where each decision comes from:
- **Simon, in this session:** the word "ranker", the gate as a baseline, the result table, not fixing #679 now.
- **Simon, relayed by the views-models session:** everything else under §2. Simon should confirm those lines
  when he approves this draft.

## 1 · The question

Does the **ranking body** (trained with the listwise ranking loss) put cells with conflict in a better order of
size than the **count body** (trained with mean squared error)? Everything else in the two models is the same.

## 2 · Decided

| item | decision | source |
|---|---|---|
| Arms | 5 **count** models and 5 **ranker** models, paired by seed 42–46. No distribution (NB) models in this run. | Simon, relayed |
| The pair differs in | `body` only (`mse_softplus_point` vs `listwise_softplus_point`), plus the ranker's `loss_reg_y_max`, which the count body cannot read. Checked in the files on 2026-12-02. | checked |
| Names | "count model" and "ranker". The views-models folders are `*_counter` and `*_ranker` (renamed in views-models PR #776, merged as 481d3956; no setting changed). | Simon |
| Partition | Official **calibration** partition: train 121–456, test 457–504. Not open to discussion. | Simon, relayed |
| Steps read | **Step 1 only**, at each of the **13** rolling origins: months **457–469**. Steps 2–36 are not part of the test, because from step 2 on the ranker is fed its own score. | Simon, relayed |
| Primary metric | **Harrell's C** between the model's score and the observed count, among cells with **observed y > 0** only. The set of cells is fixed by the truth and the same for every model. | Simon, relayed |
| Averaging | Score first, then average: C per month (all active cells of that month), then the mean over the 13 months. Predictions are never averaged across months, origins or seeds. Within one model, the scored value per cell is the mean of 16 MC-dropout draws (confirmed by Simon, 2026-12-04). | Simon, relayed |
| Targets | **sb, ns and os each get their own verdict.** No combined verdict. | Simon, relayed; applied from his standing rule |
| Margin | **0.05 in C**, ranker body minus count body, per target: a reference size for a difference worth attention. **Not enough on its own** to decide anything. | Simon, relayed; "not enough on its own": Simon, in this session |
| Gate | The gate (probability of conflict, in [0,1]) is scored exactly like the body, in both models. | Simon, relayed and in this session |
| Gate as baseline | The gate was never trained on size. Some correlation with size is expected; a high one would be a surprise. A body that cannot order active cells better than its own gate would point to a problem. **Not enough on its own** to decide anything. | Simon, in this session |
| Character | **Exploratory.** No verdict rule; no single number decides. | Simon, in this session |
| No rework | No change to how a forecast is fed back, no teacher forcing, no gate composition. | Simon |
| Ranker loss weighting | The ranker uses `body: listwise_loggain_softplus_point`: rating level r is weighted r (about log2 of deaths), not 2^r − 1. Built in views-hydranet 0.1.14; smoke run 4 (2026-12-03). This replaces `listwise_softplus_point` in §2 row 2. | Simon, 2026-12-04 |
| Loss normalization | **Both arms** use `loss_normalization: 'initial'` with `loss_normalization_lessons: 10`: each of the six losses is divided by its own mean over 10 forward-only lessons before training, and that divisor stays fixed (RotoGrad, App. C.1). Reason: without it the ranker's body loss is 42–60 times its gate loss (run 4, computed from its log), against 0.26 for the count model. A moving-average divisor was considered and not built. | Simon, 2026-12-04 |
| Remaining imbalance | Kept, not corrected: stated as a limit (§6, "Loss balance"). A burn-in divisor and GradNorm were considered and not built. | Simon, 2026-12-04 |
| How the difference is described | The 95% Welch t-interval of ranker body − count body on the 5 + 5 seed means (metriclab's amendment A2), description only. Beside it, the 5 per-seed differences (seed 42 ranker − seed 42 count model, ...). Script: `compare_arms.py`. | Simon, 2026-12-04 |
| Failed seeds, thin months | A failed seed is named and the table is reported with the seeds that finished. No month is flagged; the number of cells with y > 0 per month is shown beside the table. | Simon, 2026-12-04 |
| Larger events | No extra column: Harrell's C only. | Simon, 2026-12-04 |
| Session-made settings | Confirmed: the scored value is the mean of 16 MC-dropout draws (`n_posterior_samples: 16`, `evaluation_mode: 'stochastic'`); ranker `loss_reg_y_max: 262143`; 300 lessons; hyperparameters shared with the MSE family. | Simon, 2026-12-04 |
| Truth and cell set | The truth is each run's own data pull (`step1_truth.parquet`, global land PRIO-GRID, 64,818 cells per month); its sha256 is recorded per run, and the pulls are compared across runs before scoring. | factual (views-models' run plan) |

## 3 · Known defect, stated before the run

**These models have no gate in their forecast** (views-platform/views-hydranet#679). The forecast is the body
alone (`forecast_composition: 'self_zeroed'`). The body learns from all cells, active or not
(`body_supervision: 'all'`). The gate is trained but never combined with the forecast. So:

- this is **not** the occurrence → rank → magnitude design;
- "full forecast" and "body" are the same array for both arms, so only **two** numbers per model and target
  are distinct: body and gate;
- Simon decided not to fix this now (2026-12-02).
- The comments in all ten configs say "gated forecast (gate x body)", right above
  `forecast_composition: 'self_zeroed'`, and the `gate_threshold: None` comment talks about τ 0.26. Both are
  wrong for these models (opponent review, 2026-12-02). The views-models session has been asked to correct them.

## 4 · The result table (layout fixed now; numbers come from the run)

Harrell's C among cells with y > 0, step 1, mean over the 13 calibration months; mean ± SD over the 5 seeds.

| Target | Count model: gate | Count model: body | Ranker: gate | Ranker: body | Ranker body − count body |
|---|---|---|---|---|---|
| sb | · | · | · | · | · |
| ns | · | · | · | · | · |
| os | · | · | · | · | · |

Reported beside the table, per target and month: the number of cells with y > 0 (so a thin month is visible).

How it is read:
- **The main comparison:** the last column, set against 0.05 and against the seed spread. Read, not decided.
- **Baseline check:** each body against its own model's gate.
- **The two gate columns are not a clean consistency check.** The gate is trained with the same loss in both
  models, but it shares the network with a different body loss (§6, "Loss balance"). A gap between the gate
  columns may come from that.
- C = 0.5 means the order is no better than chance.

## 5 · OPEN: not decided, not to be filled in by a session

Items 2–5 were raised by the library session's review (2026-12-02). They are choices, so they wait for Simon.

2. **How the difference is described.** *Decided 2026-12-04, see §2.* The library suggests metriclab's amendment A2: a 95% Welch t-interval
   of the difference in C from the 5 + 5 seed means, reported as description only. It also asks whether the
   seed pairing (42–46) is used: A2 treats the arms as independent, and a paired analysis is a different test.
3. **Truth and cell set.** *Decided 2026-12-04, see §2.* Name the truth file and its hash, and the cell set (metriclab's battery used the
   global PRIO-GRID, 64,742 cells per month), so the y > 0 set is reproducible.
4. **Failures and thin months.** *Decided 2026-12-04, see §2.* What is reported if a seed fails (report with n seeds), and below what count
   of y > 0 cells a month is shown but flagged.
5. **Larger events (optional).** *Decided 2026-12-04, see §2.* One descriptive column of chance-corrected average precision at y ≥ 25,
   which metriclab found valid on sb. Only if larger events matter to the question.
6. **Session-made settings, never confirmed by Simon** *Decided 2026-12-04, see §2.* (opponent review). Each needs his yes or a change:
   `n_posterior_samples: 16` with `evaluation_mode: 'stochastic'` (MC dropout at forecast; which array is
   scored, the 16-draw mean or something else, must be stated); `loss_reg_y_max: 262143` (ranker only);
   `rollout_feedback: 'mean'` (does not affect step 1); 300 lessons; hyperparameters shared with the MSE family.
7. **Logging the loss balance** (opponent proposal). *Done, 2026-12-04:* all ten configs write
   `trajectory_log_path` (per-lesson body and gate loss, and the shared-gradient probe), views-models `6946609d`.
8. **Ties** (opponent proposal). *Done in the script:* it reports the number of distinct score values among
   y > 0 cells, per month and per column. C counts a tie as ½, so a body with many equal outputs loses to the
   gate for that reason alone; the earlier ρ_event control explained the gate's win partly that way.
1. **How the gate output comes home.** *Done, 2026-12-04:* the step-1 extract carries `by_*` beside `lr_*`
   (checked on the test forecast: 13 months × 64,818 cells × 6 outputs).

## 6 · Limits, stated before the run

- **Months already seen.** On months 463–469 (inside 457–469), a ranking number was already computed:
  ρ_event (Spearman on midranks over the event cells of the gate's firing set, `open & truth > 0`, sb, step 1),
  body +0.3127, gate +0.4418. It is not the same statistic or cell set as the planned C, so it is not comparable. It came from an earlier
  distribution-model control (calm_lander / v20261012), not from these models.
  Source: `reports/2026-11-10_ranking_head_dossier/results/rho_event_control.out`.
- **Hyperparameter tuning.** It is not known whether this model family's hyperparameters were tuned on the
  calibration test window.
- **Five seeds.** The seed-to-seed spread of C has not been measured for these models. In metriclab's
  simulation (sb, validation window, simulated scores), the Welch test on 5 seed means detected differences of
  about 0.017–0.026 at 80% power (catalogue l.126). 0.05 is well above that if the real spread is similar.
  That is unverified for these models.
- **The metric's evidence comes from another window and target.** metriclab's main evidence for C is on sb in
  the validation window (505–517). This run reads the calibration window, where metriclab ranks C as secondary
  (catalogue l.13, l.15). On ns and os, C fails one of metriclab's criteria (T9): its value varies when tied
  predictions are broken at random. It fails in 23 of 260 cells for ns and 75 of 260 for os (catalogue l.123).
  metriclab treats this as not disqualifying: C scores ties with a fixed ½ rule (logged deviation D-R2).
  **On ns in this calibration window, C also failed T5 (planted faults)** (catalogue l.123, end of the line;
  `experiments/ranking_metric_battery/results/VERDICTS.md:109`: "ns, calibration: C valid=False
  failed=['T5', 'T9']"). On the noisy stand-in scores (S2), the expected ordering of two planted faults was
  confirmed in 4 of 13 months, inconclusive in 8 and contradicted in 1 (`results/battery_T5.json`, as reported
  by the library session; not opened here). **The ns column is read with that caveat.**
  The false-positive and power runs (T8) covered sb only (catalogue l.145). So the ns and os columns carry less
  evidence than sb.
- **Loss balance between the arms** (measured in smoke runs 5–6, seed 42, 300 lessons, 2026-12-04). Both arms
  divide each loss by its mean over 10 dry lessons (§2). The shared encoder, bottleneck and ConvLSTM (about 11%
  of the weights) still get a different mix: from lesson 50 to 300 the body's gradient on the shared weights is
  about 0.03 of the gate's in the count model and about 0.22 in the ranker, about 7 times apart and steady.
  Likely cause (checked for sb only): the count model's early MSE is mostly a near-constant offset, which is
  gone by lesson ~45, so the frozen divisor makes its later body loss small; the listwise loss is unchanged by
  a constant shift and has no such offset. The gate's fixed-window loss fell by the same amount in both arms
  (sb −77%, ns −60%, os −66%), so the gate learned the same despite the imbalance. A gap between the bodies
  may still partly come from this. Simon decided (2026-12-04) to keep the setting and state it as a limit;
  the shared-gradient ratio is reported beside the results for both arms.
- **Hyperparameters were set for the count body.** The ten share hyperparameters with the MSE family; the
  sweep config optimises MSE (opponent review, not checked here). Any tuning favours the count arm.
- **What C does not measure.** C uses order only. It ignores the distances between values and says nothing
  about the sizes predicted (Somers 1962, C-7119; Harrell 1996, C-7131). Harrell et al. also warn that rank
  indexes such as C "are not sensitive for detecting small differences in discrimination ability between two
  models" (Harrell 1996, C-7135).
- **One test forecast already read.** On 2026-12-04 one ranker (seed 42, smoke run 6, 300 lessons, trained on
  0.1.14) was forecast on 0.1.15 to check that the forecast is finite. It was, and its step-1 C was computed and
  shown to Simon: body sb 0.68, ns 0.68, os 0.60; gate sb 0.68, ns 0.67, os 0.60. It is not one of the ten models
  and is not part of the result. It is stated here because those numbers were seen before the run. No count model
  has completed a forecast.
- **The ranker scores near its own training objective.** It was trained to order cells, and it is scored on
  ordering. That is the question, but a win means only that.

## 7 · Scoring code

One script beside this file. It reads `predictions_calibration_<ts>/origin_<i>/<target>/` and the truth, and
copies metriclab's tested Harrell's C function (views-lab00,
`experiments/ranking_metric_battery/battery_lib.py`) rather than rewriting it. It also copies the aggregation
that metriclab tested: C per month and per target, then an **unweighted** mean over the 13 months, never pooled
across months or targets (catalogue l.143). A thin month counts the same as a full one.

Written: `harrell_c_step1.py` beside this file, with `test_harrell_c_step1.py` (9 tests: a hand example,
perfect/reversed/constant scores, a brute-force match with ties, refusal of non-finite scores, end to end on
synthetic files). It is not a copy of metriclab's function but agrees with it: on the 78 month × target × column
values of the 2026-12-04 test forecast, the largest difference from metriclab's `battery_lib.harrell_c` was
1.1e-16 (checked 2026-12-04). It reads views-models' step-1 extract (`step1_predictions.parquet`,
`step1_truth.parquet`), not the predictions directory. Frozen in views-hydranet commit `8f883813` (branch `research/baseline-scorecard`).
sha256 at freeze: `harrell_c_step1.py` a4d65aba6130c3d8…, `compare_arms.py` e623591492347cfe….

## Outcome link (added 2026-12-05; a cross-link only, not an amendment)

The result is logged as **E-1** in `reports/2026-11-10_ranking_head_dossier/07_experiment_log.md`. The post-hoc battery Simon asked for afterwards is logged as **E-1 post-hoc**, in the same file.
