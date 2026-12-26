# Size corrections a and b on the validation run, 2026-12-26

**What was run.** The repaired code (PLAN.md section 11). Model: copper_kettle configuration, NB body,
gate threshold 0.20, 300 lessons, the two runs of 2026-12-24 (calibration origins 335-347,
validation origins 383-395). The fits were made once on the calibration run, from outcomes up to
month 504 (`fits_from_run_A.json`), and applied unchanged to the validation run, outcomes 505-552.
Recorded deaths are from the file each run downloaded.

- a: regression on log size, `x' = exp(a + b log x)`, by minimum fair CRPS (Gneiting et al. 2005,
  without the paper's own terms for the spread).
- b: quantile mapping (Bremnes 2007), read between the 1st and 99th percentile of the draws.
- Only non-zero draws are changed. The chance arms were not run: this run has no gate file in the
  form the runner reads. Method c was scored as well (`rows.csv`) and is not read here.

**Checks.** 468 rows per arm and type (13 origins x 36 months), none missing. Recorded totals and
the number of cells with deaths in the rows equal the recorded-deaths file in 9 of 9 places looked
at. What I expected was written before any score existed (`prediction_before_scoring.txt`).

## Result

Forecast in % of recorded deaths (100 is right), in cells with more than 100 deaths in the last
known month. Median over the start months; the range over start months is wide and is in
`size_arms.txt`.

| type | forecast month | uncorrected | a | b | start months with such cells |
|---|---|---|---|---|---|
| sb | 1 | 7 | 18 | 10 | 13 |
| sb | 18 | 2 | 4 | 4 | 13 |
| sb | 36 | 2 | 4 | 6 | 13 |
| ns | 1 | 10 | 12 | 10 | 12 |
| ns | 18 | 7 | 16 | 11 | 12 |
| ns | 36 | 13 | 23 | 15 | 12 |
| os | 1 | 32 | 20 | 30 | 6 |
| os | 18 | 46 | 32 | 31 | 3 |
| os | 36 | 78 | 55 | 54 | 4 |

Fair CRPS on cells with deaths, in % of the uncorrected forecast's (below 100 is better), median
over 13 start months, and in how many of the 13 it is lower:

| type | forecast month | a | b |
|---|---|---|---|
| sb | 1 | 99, lower in 12 | 99, lower in 12 |
| sb | 18 | 99, lower in 13 | 99, lower in 13 |
| sb | 36 | 98, lower in 13 | 97, lower in 13 |
| ns | 1 | 101, lower in 0 | 102, lower in 0 |
| ns | 18 | 98, lower in 13 | 99, lower in 13 |
| ns | 36 | 99, lower in 13 | 100, lower in 11 |
| os | 1 | 102, lower in 0 | 102, lower in 0 |
| os | 18 | 102, lower in 0 | 101, lower in 0 |
| os | 36 | 101, lower in 0 | 101, lower in 0 |

The 13 start months share outcome months, so "13 of 13" is not 13 independent confirmations.

## What it shows

- **sb:** both corrections move sizes the right way at all three months, and the score improves by
  1 to 3%. The cells with many deaths stay far too low: 18% (a) and 10% (b) of recorded at month 1,
  4% at month 18.
- **ns:** worse at month 1 by 1 to 2%, better at months 18 and 36 by 0 to 2%.
- **os:** worse at all three months. The fit lowered sizes; on the validation run they were already
  too low. The size error of os does not have the same direction in the two periods.

## What I expected, and what came

- P-1 (sb, cells with many deaths: rises by less than a factor 4, median stays below 60%): held.
- P-2 (sb month 1: CRPS on cells with deaths lower in more than half of the origins): held, 12 of 13.
- P-3 (os: not lower in more than half of the origins at all three months): held.

## Why the rise is small (read from the fit, not a new test)

On the calibration run the non-zero draws as a whole are not ten times too small. For sb their
99th percentile is 71 to 97 deaths and that of the recorded sizes is 121 to 315. So the fitted
corrections are modest: a multiplies a draw of 100 by 1.4 to 2.5. Both methods look only at the
size of a draw. They are the same for every cell, so they cannot give more to the cells that have
many deaths than to any other cell with the same draw.

## Not shown here

- Months other than 1, 18 and 36, the other cell groups and the world total: `size_arms.txt` and
  `rows.csv` (not committed, 5 MB).
- Nothing was refitted after scoring, and no setting was chosen on the validation run.
