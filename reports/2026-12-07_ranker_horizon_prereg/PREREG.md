# PREREG (FROZEN 2026-12-07, exploratory, soft): does the ranker's step-1 advantage hold 18 and 36 months ahead?

**Status:** FROZEN 2026-12-07 by Simon (yes to each of points 1–4), as an EXPLORATORY plan, "the same way as soft ice is frozen" (as E-2): it chooses a road, is not reported anywhere, and every change after freezing is recorded below with its date and reason.

**Changes after freezing:**
- 2026-12-07, before any result: check 2 extended. The history file has no rows for 76 of the 64,818 cells. Those cells are now compared with a complete pull (the NB run's `calibration_datafactory_df.parquet`, months 121–504): zero deaths there in every scored month, so they are scored as zero. The history file also has to equal that pull exactly in every other cell. Both held (Checked). Reason: the plan did not foresee the missing cells.

**Where each line comes from:**
- **Simon** = said by Simon in the hydranet session, 2026-12-07.
- **session → Simon** = proposed by this session, then approved by Simon one point at a time on 2026-12-07 (NB out; steps 1/18/36; references at the origin; the E-2 measures).

## 1 · The question

At step 1 the ranker body found where conflict happens better than the count body (occurrence AP, 4/4 seeds, every target) and its map was far more reproducible across seeds (Spearman 0.79 vs 0.12–0.31). It did not order sizes better (E-1 and E-1 post-hoc, `reports/2026-11-10_ranking_head_dossier/07_experiment_log.md`). Do those differences still hold 18 and 36 months into the forecast? (Simon: yes to this check, 2026-12-07.)

## 2 · Decided or proposed

| Item | Decision | Source |
|---|---|---|
| Models | The E-1 models as delivered, not retrained: count body seeds 42–46, ranker seeds 42, 44, 45, 46 (seed 43 failed in E-1). | session → Simon |
| NB arm | **Not included.** Its forecast feeds back a sample whose draws are mostly zero (views-hydranet#691), so beyond step 1 it is a different question. | session → Simon |
| Forecasts | The delivered 36-month forecasts: `pod_deliverables/ranking_realrun_729/<name>/<name>_<arm>/parquet/predictions_calibration_*_NN.parquet`, one file per origin (13 origins, first forecast months 457–469). The value per cell is the delivered point value (the mean over the 16 passes; see check 1). | session → Simon |
| Steps | Step 1, 18 and 36 (t0, t17, t35). Step k of an origin whose first forecast month is f is month f + k − 1. So step 18 scores months 474–486 and step 36 months 492–504. sb, ns and os separately; never pooled over steps or targets. | session → Simon; horizons from the standing rule |
| Truth | Observed deaths from the history file used in E-1 (`deep_battery.HIST`, months 121–563). | session → Simon |
| References | Last month's deaths (`persist1`) and the mean of the last 12 months (`mean12`), both **taken at the origin**: the 1 or 12 months before the first forecast month f, not before the scored month. Using the months before the scored month would give the reference information the model never had. | session → Simon |
| What is read | The same as E-2: **primary** Harrell's C among cells with y > 0 (C per month, mean over the 13 months, then mean ± SD over seeds); **declared secondary** (1) occurrence AP for y ≥ 1 over all cells, (2) seed-to-seed Spearman over all cells, (3) resolution by true gap in log2 deaths, (4) AP at the 50/80/95th percentile of non-zero events. Same E-1 scripts, run per step. Everything else stays post-hoc. A difference counts as consistent only when every seed pair agrees in sign. No verdict rule. | session → Simon, following E-1/E-2 |
| Comparison | Ranker body against count body, paired by seed (42, 44, 45, 46), at each step. Each also against the two references. | session → Simon |

## 3 · Checks before scoring

1. **The parquet value is the E-1 value.** At step 1, the parquet value must equal the `mean` column E-1 scored from `step1/step1_predictions.parquet`, cell by cell, for every model (max difference < 1e-5). If not, the parquet is not used.
2. **The truth matches.** At the step-1 months, the history file's deaths must equal E-1's truth (`step1_truth.parquet`) exactly.
3. **Months line up.** Each parquet file holds exactly 36 months, f to f + 35, and the 13 files give first months 457–469.
4. **Step-1 reproduction.** Run through the new scorer, step 1 must reproduce E-1's C table exactly. This shows the new code reads the data the same way before it reads steps 18 and 36.
5. **No non-finite values.**

## 4 · What this cannot show

- Anything about the gate-composed design: neither forecast has the gate (#679, as E-1).
- Anything about the NB body beyond step 1.
- Any step other than 1, 18 and 36.
- Fewer cells have deaths far ahead in some months; each month's C uses only the cells with y > 0 in that month, as at step 1.

## 5 · Cost

No pods, no money. Local scoring only. Estimated: a few hours of CPU, about three times the E-2 scoring run (about 1.5 h for one step).
