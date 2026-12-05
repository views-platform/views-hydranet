# PREREG (DRAFT 2026-12-06, not frozen): does a distributional (NB) body order conflict cells better or worse than the count body and the ranker? (exploratory)

**Status:** DRAFT, written 2026-12-06. It is not frozen until Simon says yes. No NB model for this comparison exists yet.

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
| Matched to | the E-1 count models, line for line. Only `body` changes, plus whatever setting the count body has and the NB body cannot read. views-models lists every differing line before launch. | session |
| Everything else as E-1 | calibration partition (train 121–456, test 457–504), 300 lessons, normalisation `'initial'`/10, `forecast_composition: 'self_zeroed'`, `body_supervision: 'all'`, the same views-hydranet version as E-1 (0.1.16) unless a newer one is needed, `n_posterior_samples: 16`, `evaluation_mode: 'stochastic'`. | session, following E-1 |
| What is scored per cell | **The exact NB mean, not draws.** In each of the 16 MC-dropout passes, the NB mean follows exactly from the head's parameters. The scored value is the average of those 16 means, the same treatment as the other two arms (one number per pass, averaged over 16). **No head draws are used.** | Simon, 2026-12-06, after discussion |
| Why not the delivered "mean" column | For NB, that column averages the forecast's random draws, which adds noise. Noise reorders cells, and ordering is what is scored. | session (Checked in `hydranet_inference.py`: the body-mean dump exists for exactly this reason) |
| How the exact mean is obtained | views-hydranet's body-mean dump (`HydraNetInference._dump_body_mean`). It writes the un-composed NB mean averaged over all passes, one file per origin. It is not a config setting. It is turned on in a forecast-only re-run from the saved model by a small entry script, like `reports/2026-09-06_ensemble_roster_dossier/tools/roster_arm_entry.py` (Read: written 2026-09, not yet tested on the current package). | session |
| Gate | The NB model's gate is scored like the body, exactly as in E-1. | session, following E-1 |
| Steps, months, averaging | Step 1 only, origins 457–469. C per month among cells with observed y > 0, then the unweighted mean over the 13 months. sb, ns and os separately. | following E-1 |
| What is read | **OPEN, for Simon.** Option A: Harrell's C only, as in E-1. Option B: Harrell's C plus a named list from the E-1 post-hoc battery, now declared before the run (for example occurrence AP over all cells, the resolution curve, seed-to-seed Spearman, and AP at the 50/80/95th percentile). | open |
| Comparisons | NB body against the count body and against the ranker body. The E-1 models are reused as they are; they are not retrained. | session |
| Failed seeds | named, and the table is reported with the seeds that finished (as E-1). | following E-1 |

## 3 · Checks before scoring

1. **The override reached inference.** The entry script must refuse to run if the dump directory is not set on the object inference uses. The 2026-09 script already does this ("POTENCY" check).
2. **Grid to cell.** The dump is a grid (rows × columns), and the scorer maps it to PRIO-GRID ids.
   - Check: the dumped mean must agree with the delivered draw-based "mean" column, cell by cell, up to sampling noise (high correlation, no systematic offset).
   - A wrong orientation would show up as near-zero correlation.
3. **The truth** is identical to E-1's (same sha256 or same per-target maxima and row counts).
4. **No non-finite values** in the dumped means.

## 4 · What this cannot show

- Anything about the NB model's spread (calibration, CRPS): no draws are scored.
- Anything beyond step 1.
- Anything about the gate-composed design (#679, same defect as E-1).
- The NB models are trained later than E-1's, on a new data pull. Any change in the data between the pulls is caught by check 3.

## 5 · Cost

Estimated: the training cost of E-1's count models, five pods, plus one forecast-only pass per model with the dump on. The money and the timing are Simon's.
