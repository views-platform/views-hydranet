# Two-step correction of the NB forecast: the written plan

Epic #847, story #848. Written 2026-12-24, before any correction code exists.

**The question.** copper_kettle (NB body, gate threshold 0.20, 300 lessons) forecasts too few
deaths. Can a correction applied to the finished forecast fix that, on months it has not seen?

**The two steps.** First correct the chance of any deaths in a cell. Then correct how many.
Nothing is retrained and nothing is fed back into the forecast. Every fit is separate for each type
(sb, ns, os) and each forecast step, with one exception, marked in section 3.

Choices marked **[S]** were made by the session, not by Simon.

## 1. What is saved, per origin, type and step

- 16 draws `x_1..x_16` per cell, after the 0.20 threshold;
- the gate's probability `g`, averaged over the forecast's passes. Origins 335-343 only; the files
  of 344-347 were lost with the pod;
- the recorded deaths `y`.

`M` is the last month known at the forecast date. A forecast for step `h` has outcome month `M + h`.

## 2. Step 1: the chance

    p = sigmoid(A + B * logit(g))        A, B by maximum likelihood on (g, y > 0)

This is Platt scaling, used on a hurdle model of conflict fatalities by Fritz et al. 2024
(section 2). `p` is fitted directly to "any deaths", so it already includes the zeros the NB body
itself draws; no separate term for them is needed.

`p` replaces the threshold: each of the 16 draws is non-zero with probability `p`, independently.
**[S]** Independent draws are the simplest choice. They ignore that conflict clusters in space, so
country totals may look too certain. Country totals are therefore scored.

Platt scaling keeps the order of cells. It cannot improve which cells the gate ranks highest.

## 3. Step 2: the size of a non-zero draw

**Cells with their own non-zero draws.** The size is one of the cell's own non-zero draws, picked
with replacement, then corrected by one of three methods. All three are fitted on the same pairs:
cells that had deaths and have at least one non-zero draw. The fit is conditional on deaths having
happened, so it does not depend on step 1 and is the same with or without it.

- **a, regression on log size** (Gneiting et al. 2005, sections 2b-2c): `x' = exp(a + b log x)`,
  `b > 0`, minimising the mean fair CRPS over the fit cells. Fair CRPS needs two draws, so cells
  with one non-zero draw are left out of this fit and counted **[S]**.
- **b, quantile mapping** (Bremnes 2007, sections 2-3): `x' = G^-1(F(x))`, where `F` is the
  distribution of the fit cells' own non-zero draws (each cell weighs the same) and `G` that of
  their recorded sizes. Both use mid-ranks because counts have ties, and are joined by straight
  lines in log size **[S]**. Above the largest size in the fit, the ratio at that size is used
  **[S]**: nothing is cut off.
- **c, recalibrating the distribution** (Kuleshov et al. 2018, section 3.2): for each fit cell take
  `u`, the randomised rank of `y` among the cell's own `n` non-zero draws, on (0, 1) with `n + 1`
  slots. If the forecast is calibrated, `u` is uniform. A corrected draw picks one of the observed
  `u` at random and returns the cell's own quantile at that level. It cannot exceed the cell's
  largest draw; Henzi et al. 2021 (section 6) state the same limit for a related method.

**Cells with only zero draws.** There is nothing to correct. The size is picked at random from the
recorded sizes of past cells that also had deaths and only zero draws. **One list per type, shared
by all steps, each cell and month counted once.** This is the exception to fitting per step; Simon
agreed to it on 2026-12-24.

- Why not the body mean: in these cells its rank correlation with the recorded size is at most 0.18
  (sb), 0.05 (ns) and 0.21 (os), median over 9 origins at each of six steps.
- Why shared: the median recorded size is 3 (sb), 3-4 (ns) and 1-2 (os) at all six steps. A list per
  step would give one event too much weight: for sb at step 36, 1 of 1,370 sizes is 113,395 deaths.
- What to report: the list's length, median, mean and largest value, and the largest value's share.

## 4. Pseudocode

    pairs(M, v, h):  origins o with  M_o + h <= M  and  M_o >= last training month of the model

    correct(origin with last known month M, type v, step h, size method m):
        P  = pairs(M, v, h);        stop if fewer than 100 cells with deaths in P
        A, B = platt(g, y > 0 in P)
        fm   = fit_size(m, own non-zero draws and y, cells with y > 0 in P)
        L    = sizes(all steps k, pairs(M, v, k); y > 0, only zero draws; one per cell-month)
        for each cell, for s in 1..16:
            if uniform() < sigmoid(A + B logit g):
                out[s] = fm(pick(own non-zero draws))  if it has any  else  pick(L)
            else: out[s] = 0

**[S]** At least 100 cells with deaths: quantile mapping reads the 99th percentile, which needs
about that many. An arm without enough pairs is not scored, and is listed.

## 5. Leakage

A fit for a forecast made at `M` uses only pairs whose outcome month is `<= M`, and only forecasts
of months the model was not trained on. The code raises an error otherwise.

| scored | fitted on | reach |
|---|---|---|
| calibration, 457-504 | earlier origins of the same run | step `h` needs an origin `h` months earlier; with 9 gate files, step 8 at most |
| validation, 505-552 | all calibration pairs, outcomes <= 504 | all 36 steps, 13 origins |

Leaving one origin out is not used: it fits on months after the forecast date.
The validation model is a new fit on 48 more months. A correction carries over only if its errors
resemble the calibration model's. Validation tests that; it is not assumed.

## 6. Arms

1. uncorrected
2. chance only
3. size only: a, b, c
4. chance and size: a, b, c

References: persistence; conflictology, 16 draws from the cell's own last 36 months (the window most
of the grid-level conflictology models in views-models use); Matryoshka from views-baseline, if it
runs on the laptop.

Removing the threshold without any correction is not an arm. The gate times the body mean, summed
over all cells, is 0.21-0.46 (sb), 0.20-0.45 (ns) and 0.08-0.38 (os) of recorded deaths, so that
alone does not close the gap.

## 7. Scores

Per type, step and origin, with the existing `score_origin`: CRPS over all cells and over cells with
deaths, average precision, world total, the 10 largest cells, the next 90, quiet cells, cells above
100 deaths. New: fair CRPS of country totals. The number of pairs behind each fit is reported.
The origins share outcome months, so they are not independent samples.

## 8. How one arm per type is chosen, before validation is scored **[S]**

On the calibration check, per type, using steps with at least 3 scored origins:

1. At each step, take each arm's median CRPS over all cells, over the origins.
2. The winner has the lowest median at most steps. On a tie, the earlier arm in section 6 wins.
3. If the uncorrected forecast is the winner, no correction is recommended for that type.

All arms are still scored and reported on validation. The choice only decides which one is judged.

## 9. Predictions

- **T-1** Chance only brings the os world total closer to recorded than any size-only arm does, at
  every step scored.
- **T-2** Size only helps sb more than chance only does, on the world total.
- **T-3** No arm raises average precision above the gate's own.
- **T-4** Method c corrects the 10 largest cells least of the three, because it cannot exceed a
  cell's own largest draw.
- **T-5** Chance and size together improve the world total for all three types. CRPS over all cells
  improves by less than 5%, or not at all, because the cells and sizes remain hard to predict.

**What would count as failure:** the chosen arm has a higher CRPS than the uncorrected forecast on
validation at more than half of the steps for its type.

## 10. Changes after the first calibration check (2026-12-24)

The first version was run on calibration and its scores were seen before these changes were made.
No validation outcome has been read. The changes come from an independent review of the code, which
found no leak but found that picking a cell's own draws with repeats costs up to 4% in fair CRPS on
a forecast that is already right. That is as large as the differences between the arms.

- **Sizes are corrected where they stand.** Every method now corrects each non-zero draw in place.
  Method c moves a draw from its rank level in the cell, `k / (n + 1)`, to the level that recorded
  sizes take there. It no longer picks levels at random.
- **The chance arms repeat a draw only when they must.** The number of non-zero draws is still 16
  independent draws with chance `p`. A cell uses each of its own sizes once before any is repeated.
- **What remains.** On a forecast that is already right (`handicap.py`), the size arms cost 0.0%.
  The chance arms cost 1% to 3%, partly because a cell without own draws gets a size that knows
  nothing about that cell. The chance arms' CRPS must be read with this in mind.
- Below the smallest size in the fit, method b keeps the ratio at that size, as it does above the
  largest.
- The minimum of 100 cells applies to the cells each fit can use: for method a, cells with at least
  two own draws.
- **Section 8** compares arms only on origins where every arm is scored.

The choice rule and the predictions are unchanged.

## 11. Repairs after three independent reviews (2026-12-26)

Three reviewers read and ran this code without my reasoning. No validation outcome had been read
with this code. Each repair has a test that failed before it (`test_sizes.py`, last section).

- **The chance arms put a cell's non-zero draws in the first columns.** Section 2 says each draw is
  non-zero independently. Every total over cells (country, world) was wrong for the four chance
  arms; scores of single cells were not. Now the non-zero draws stand where the independent draws
  fall. Any earlier country or world number of a chance arm is void.
- **Method b, the ends of the mapping [S].** The ratio kept outside the fit was read at the single
  smallest and largest draw. One recorded size of 113,395 moved the ratio above the largest draw
  from 0.2 to 159, and for a forecast that was already right the largest draws were pulled down to
  about half. The ratio is now read at the 1st and 99th percentile of the draws in the fit and kept
  beyond them (Boe et al. 2007; Themessl et al. 2012: constant correction beyond the last
  percentile; cited from memory, the papers were not reopened). Nothing is cut off.
- **A missing draw (NaN) is refused.** It was read as a zero.

Not changed, and to be kept in mind when reading results:

- Method a is one power law for every draw. Gneiting et al. 2005 fit the spread with its own two
  terms; here the stretch `b` moves level and spread together. A reviewer measured that a forecast
  whose spread alone is too narrow is left as it is.
- With about 150 fit cells and a very heavy tail, methods a and b are noisy: on a forecast that was
  already right the corrected total was 0.67 to 2.55 (a) and 0.73 to 1.48 (b) of the uncorrected one
  over 40 fits. The number of fit cells is in `pairs.csv`.
- Method c cannot raise a cell above its own largest draw (section 3).
