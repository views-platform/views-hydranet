# PREREG (FROZEN 2026-12-06, exploratory, soft): does a distributional (NB) body order conflict cells better or worse than the count body and the ranker? (exploratory)

**Status:** FROZEN 2026-12-06 by Simon, as an EXPLORATORY plan, "frozen the same way as soft ice is frozen". It exists to choose which road to go down, and it will not be reported anywhere. It may still change if the exploration needs it, but every change is recorded below with its date and reason. If these results are ever to be reported, the experiment is run again under a strict, fully frozen prereg.

**Changes after freezing:** none.

**Result:** logged as E-2 in `reports/2026-11-10_ranking_head_dossier/07_experiment_log.md` (2026-12-07). Scorer `scoring/nb_arm.py`, results `scoring/results_2026-12-07/`.

**Character:** exploratory, like the first comparison (`reports/2026-12-02_ranking_pair_prereg/PREREG.md`, frozen 2026-12-04; result logged as E-1 in `reports/2026-11-10_ranking_head_dossier/07_experiment_log.md`). No single number decides it.

**Where each line comes from:**
- **Simon** = said by Simon in the hydranet session, 2026-12-05/06.
- **session** = proposed by this session. Each of these lines needs Simon's yes before freezing.

## 1 · The question

Is the NB body, collapsed to its mean, better, worse or the same at ordering conflict cells than the count body and the ranking body of E-1? Everything else in the models is the same. (Simon)

## 2 · Decided or proposed

| Item | Decision | Source |
|---|---|---|
| Arm | 5 NB models, seeds 42–46, `body: nll_softplus_nb` (the plain NB, not truncated or mixture). | Simon (5 runs, NB); session (which NB value) |
| Matched to | the E-1 count models, line for line. Three lines differ (views-models, Checked on the v0.1.16 tag, 2026-12-06): `body: nll_softplus_nb`; `forecast_composition: 'soft_gate'` (the package refuses an NB body with `self_zeroed`, ADR-069); `rollout_feedback: 'sample'` (the count configs say `'mean'` because a point body has nothing to draw; an NB model fed back its mean blooms over the horizon, C-113/ADR-070). Plus `dump_body_mean: True` (below). | session; feedback line Simon 2026-12-06 |
| Everything else as E-1 | calibration partition (train 121–456, test 457–504), 300 lessons, normalisation `'initial'`/10, `forecast_composition` as above, `body_supervision: 'all'`, views-hydranet 0.1.17 (0.1.16 plus `dump_body_mean`, views-hydranet#688; nothing else in it touches training), `n_posterior_samples: 16`, `evaluation_mode: 'stochastic'`. | session, following E-1 |
| What is scored per cell | **The exact NB mean, not draws.** In each of the 16 MC-dropout passes, the NB mean follows exactly from the head's parameters. The scored value is the average of those 16 means, the same treatment as the other two arms (one number per pass, averaged over 16). **No head draws are used.** | Simon, 2026-12-06, after discussion |
| Why not the delivered "mean" column | For NB, that column averages the forecast's random draws, which adds noise. Noise reorders cells, and ordering is what is scored. | session (Checked in `hydranet_inference.py`: the body-mean dump exists for exactly this reason) |
| How the exact mean is obtained | views-hydranet's body-mean dump (`HydraNetInference._dump_body_mean`), switched on by the new config setting `dump_body_mean: True` (views-hydranet#688, release 0.1.17). ⚠️ That setting is EXPERIMENTAL and may be removed after this experiment (views-hydranet#690): Simon accepted it on that condition, because it widens the config without deepening the code. The normal evaluate stage writes the un-composed NB mean, averaged over all 16 passes, one npz per origin, to `data/generated/body_mean_calibration_{timestamp}/`. No second forecast pass. It only reads the head's parameters; what is fed back stays a sample (test: forecast byte-identical with it on and off). *(Changed 2026-12-06: the first draft said a forecast-only re-run by an entry script; Simon chose the config setting.)* | Simon (route A), 2026-12-06 |
| Gate | The NB model's gate is scored like the body, exactly as in E-1. | session, following E-1 |
| Steps, months, averaging | Step 1 only, origins 457–469. C per month among cells with observed y > 0, then the unweighted mean over the 13 months. sb, ns and os separately. | following E-1 |
| What is read | **Option B** (Simon, 2026-12-06). **Primary:** Harrell's C among cells with y > 0, as in E-1. **Declared secondary measures**, computed with the E-1 scripts in `reports/2026-12-02_ranking_pair_prereg/posthoc/`, unchanged except for adding the NB arm: (1) occurrence, chance-corrected AP for y ≥ 1 over all cells (`deep_battery.py`); (2) seed-to-seed stability, Spearman between the score maps of two seeds of the same arm, all cells (`deep_battery.py`); (3) resolution, the share of y > 0 pairs ordered correctly by the true gap in log2 deaths, with the 12-month-mean reference (`resolution_curves.py`); (4) chance-corrected AP at the 50/80/95th percentile of non-zero events, all cells and among y > 0 (`ap_percentiles.py`). Every other measure in those scripts stays post-hoc. A difference counts as consistent only when every seed pair agrees in sign (as E-1). C is the main reading; the four are secondary, and with many numbers one may look interesting by luck. | Simon (B), 2026-12-06; list from the E-1 post-hoc battery |
| Comparisons | NB body against the count body and against the ranker body. The E-1 models are reused as they are; they are not retrained. | session |
| Failed seeds | named, and the table is reported with the seeds that finished (as E-1). | following E-1 |

## 3 · Checks before scoring

1. **The dump was written.** Each model's `body_mean_calibration_*` folder holds one file per origin, 13 or more, and the run's config records `dump_body_mean: True`. A model without them is not scored. *(Changed 2026-12-06 from the entry-script potency check, which route A no longer needs.)*
2. **Grid to cell.** The dump is a grid in the model's north-up orientation, so a cell's grid row is `h = 360 − row` and its column `w = col − 1`, with row/col from the pulled frame (`volume_handler.py:339` flips the volume; Checked 2026-12-06). *(Changed 2026-12-06: the first draft said `h = row − 1`, which is wrong.)*
   - Check: the dumped gate at step 1 must equal the delivered `by_*` draw mean cell by cell (same 16-pass average), and the matching origin must beat its neighbour clearly. Smoke run, month 457: r 1.000000, max difference 3e-08; neighbour origin r 0.918 (Checked by views-models).
   - The dumped NB mean is NOT compared with the delivered draw-based "mean" column. In the smoke model the NB draws are almost all zero with rare huge ones (views-hydranet#691), so 16 draws cannot track the mean.
3. **The truth** is identical to E-1's (same sha256 or same per-target maxima and row counts).
4. **No non-finite values** in the dumped means.

## 4 · What this cannot show

- Anything about the NB model's spread (calibration, CRPS): no draws are scored.
- Anything beyond step 1.
- Anything about the gate-composed design (#679, same defect as E-1).
- The NB models are trained later than E-1's, on a new data pull. Any change in the data between the pulls is caught by check 3.

## 5 · Cost

Measured on the 30-lesson smoke run (2026-12-06, RTX PRO 4500 SE, 16 vCPU, $0.75/h; Read from views-models' report): training 21 min for 30 lessons; forecast stage 106 min (about 8 min per origin, 13 origins); memory peak 31 GiB of the pod's 87.5 GiB; smoke cost about $1.70. Estimated for a full 300-lesson model: about 4.5–5 h, about $3.50–4; all five about $18–20. The money and the timing are Simon's.
