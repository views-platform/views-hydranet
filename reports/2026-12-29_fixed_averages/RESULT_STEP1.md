# Step 1: the result, read 31 December 2026

**Is HydraNet's batch normalisation implemented in a suboptimal or destructive way? For the size
of the largest cells: yes. The pre-registered rule says "supported" in both classes.** With a
plain squared-error body, the same network gives clearly larger estimates in cells with 100 or
more deaths when batch normalisation is replaced by normalisation with fixed averages.

It is not the whole fault. With fixed averages the largest cells still get 11% to 29% of the
recorded deaths.

Eight runs of 300 lessons, forecast month 1 only. Data:
`views-models/reports/2026-12-29_normalisation_battery/phase1b/`. Read by `reading/read_step1.py`
and `reading/read_log.py`, written before any run was finished. Full output: `step1/`.

## The deciding numbers (state-based violence, 13 test start months)

C is the average of (estimate of the arm minus estimate of arm B) on the log scale, same seed and
cells, with its 90% interval. In brackets: how many times larger that is.

| class (deaths last month) | arm | seed 42 | seed 43 | label |
|---|---|---|---|---|
| 100-999 | F, fixed averages | +0.69 (0.60 to 0.77) [2.0] | +0.62 (0.53 to 0.71) [1.9] | larger |
| 100-999 | X, no normalisation | +0.91 (0.81 to 0.99) [2.5] | +0.16 (0.06 to 0.25) [1.2] | between |
| 1,000+ | F | +1.10 (0.96 to 1.26) [3.0] | +1.24 (0.98 to 1.56) [3.5] | larger |
| 1,000+ | X | +1.56 (1.43 to 1.70) [4.8] | +0.48 (0.28 to 0.69) [1.6] | larger |

Arm B is short on its own training months in both classes and on both seeds: E-fit -1.39 and -0.92
(100-999), -3.29 and -2.57 (1,000+). So "larger" is a step towards the record, and no replacement
overshoots.

Typical estimate as a share of the recorded deaths (exponential of the average difference on the
log scale), test start months:

| class | B 42 | B 43 | F 42 | F 43 | X 42 | X 43 |
|---|---|---|---|---|---|---|
| 100-999 | 13% | 24% | 27% | 45% | 33% | 28% |
| 1,000+ | 4% | 9% | 11% | 29% | 17% | 14% |

**The two replacements disagree in the class 100-999:** F is "larger" (+0.65 on average), X is
"between" (+0.53). Fixed averages gain about the same on both seeds. Without normalisation the
gain depends strongly on the seed.

## The other arms

- **Trap M2 (softplus on a log-scale output): confirmed.** Tx, softplus without normalisation, gives
  about zero everywhere (signs 4, 5 and 6). X, the same without the softplus, trained. T, softplus
  with batch normalisation, trained too. One seed.
- **Arm B' (saved averages recomputed, no training).** Averages from late windows, and today's own
  routine drawn again: no difference (all four C between -0.00 and +0.04 per class). So a better
  choice of windows for the saved averages does not repair a trained model. Averages from the whole
  map: much too high, and on seed 43 the estimates explode (E +16.5 on the training months in
  100-999). The infinite values in its log are gate chances of exactly 0 or 1. Not usable.
- **Together:** the harm sits in what the network learns while batch normalisation is on. It is not
  removed afterwards by changing the saved averages in the ways tried here.

## Non-state and one-sided violence (deciding nothing)

Class 100-999, C: non-state F +1.22 and +0.50, X +1.00 and +0.28 (32 cell-start-months in 13
cells). One-sided F +0.59 and -0.02, X +0.62 and -0.16 (17 in 17 cells). Same direction in
non-state violence; seed 43 shows nothing in one-sided violence. Few cells.

## What this does not show

- **Point 3 of section 7 is not done:** one new model each of B, F and X, reader against the
  package's own forecast. It was to come before any arm was read. I did not ask for it before the
  pods were ended. What stands in for it: the reader reproduced three December records
  (`PHASE0_READER_CHECK.md`), and a test with a small network finds the reader's month 1 equal to
  the package's forecast for all three normalisations. The real check needs a pod.
- Nothing about months 2 to 36, and nothing about the NB bodies HydraNet delivers with. Step 2 is
  for the NB.
- Not which of the four design points of `STEP0A_AUDIT.md` does the harm.
- The class 1,000+ is 41 cell-start-months in 20 cells.
- Two seeds. Arm B's own two seeds differ by 0.58 and 0.85.
- The ten-times test on the new models is not yet run. It decides nothing.

## Every prediction

| prediction | outcome |
|---|---|
| First: C(X) in 1,000+ between 0.0 and 0.6 | **wrong**: +1.56 and +0.48 |
| Changed after step 0b: C(X) in 1,000+ between 0.3 and 3; "larger" two in three | right |
| C(F) and C(X) differ by less than 0.2 on the same seed | **wrong**: 0.22 to 0.76 |
| The two seeds of a contrast differ by less than 0.25 | right for F (0.07, 0.14), **wrong** for X (0.75, 1.08) |
| B is short on its training months in 1,000+ | right |
| No arm of B, F, X shows a sign | right on 300 lessons; **wrong** in the rehearsal (B, sign 2) |
| T trains, Tx does not | right |
| C(B') below 0.2 in both classes | right for two variants, **wrong** for the whole-map variant |
| Classes 0 and 1-9: C within -0.2 to 0.2 for F and X | right |
| The gate's exact Brier score moves by less than 10% | right for B, F, X (largest 7.5%, both directions) |

`read_log.py` marks Tx also by sign 2, which was dropped for every arm after the rehearsal. The
label does not depend on it: signs 3 to 6 all hold.
