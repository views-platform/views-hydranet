# The December probability column, tested on known outcomes (2026-12-26)

Exploratory, not pre-registered. Written the evening the 12 December models were training, to answer one question
before the forecast is uploaded: is the share of draws with deaths, under the December rule, nearer to recorded
outcomes than the model's own chance of deaths is?

## What was done

The December forecast pools 12 models: NB body, `threshold_gate`, three models at each of the thresholds 0.02, 0.04, 0.08
and 0.16. Its probability column is the share of pooled draws above 0.

`december_rule.py` applies that rule to the two saved runs of one model of the same configuration (NB body, 300 lessons,
views-hydranet 0.3.1, trained with threshold 0.20): run A with outcomes from month 457, run B from month 505, 13 start months
each (the records under views-models `reports/2026-12-24_scaling_runs/`, each scored against the recorded-deaths file its own
run downloaded). For every trajectory a draw counts as above 0 when the gate's chance is at or above the threshold and the
body draws above 0; the chance is the mean over the 16 trajectories and the four thresholds. Scored at "any deaths" with
Brier scores from stated chances. `read.py` writes `RESULT.txt`. Four known-answer tests in `test_december_rule.py`.

    python december_rule.py <record> <deaths.parquet> A
    python read.py A B > RESULT.txt

## Result (`RESULT.txt`; median over the 13 start months, forecast months 1 / 18 / 36)

Cells with deaths expected, in % of recorded:

| | December rule | threshold 0.20 alone | the gate's chance itself |
|---|---|---|---|
| sb, run A | 84 / 65 / 66 | 71 / 54 / 55 | 172 / 139 / 142 |
| sb, run B | 88 / 82 / 69 | 69 / 65 / 54 | 148 / 134 / 114 |
| ns, run A | 34 / 23 / 19 | 25 / 14 / 12 | 85 / 65 / 54 |
| ns, run B | 40 / 27 / 35 | 33 / 19 / 25 | 85 / 67 / 83 |
| os, run A | 61 / 34 / 30 | 31 / 14 / 13 | 161 / 118 / 108 |
| os, run B | 58 / 35 / 32 | 40 / 23 / 21 | 180 / 130 / 120 |

Brier score at any deaths of the December rule, in % of the gate's (below 100 is better than the gate), and the number of
start months of 13 in which it is better:

| | month 1 | month 18 | month 36 |
|---|---|---|---|
| sb, run A | 92.4 (11) | 100.6 (5) | 97.1 (9) |
| sb, run B | 100.1 (5) | 98.0 (10) | 98.3 (11) |
| ns, run A | 117.7 (0) | 110.1 (0) | 111.9 (0) |
| ns, run B | 117.2 (0) | 109.4 (0) | 101.4 (1) |
| os, run A | 97.9 (9) | 101.2 (3) | 100.7 (5) |
| os, run B | 98.3 (9) | 103.7 (3) | 101.4 (4) |

- The December rule has a better Brier score than threshold 0.20 alone in 466 of 468 comparisons (3 types, 2 runs,
  13 start months, 6 forecast months).
- For sb and os the December rule and the gate's own chance score about the same. They err in opposite directions: the rule
  expects too few cells with deaths, the gate too many.
- For ns the December rule is worse than the gate in 78 of 78 comparisons in run A and 77 of 78 in run B, and expects a fifth to two fifths of the
  recorded cells.
- The gate with one shift of all log-odds per type and month (`base36`, expected cells = the average recorded in the last
  36 known months) scores best most often. It is not what the December forecast delivers.
- By band of the stated chance (in `RESULT.txt`): the rule's stated chance is below the recorded share in nearly every band
  for all three types, most at months 18 and 36 and for ns (stated 0.06, recorded 0.15 to 0.23). The sb gate is above the
  recorded share in nearly every band at month 1 (stated 0.06, recorded 0.02 to 0.03).

## What this does not show

- One model and one seed stands in for twelve. The December models are newly trained on data up to month 563.
- The saved paths were made with threshold 0.20. With a lower threshold more draws are fed back, so the later months of a
  real December model differ from this recomposition.
- "Any deaths" only. Nothing here is about sizes.
- The band tables sum the 13 start months. The other tables keep them apart (`A_rows.csv`, `B_rows.csv`).
- The tests were written together with the code and were not first shown to fail.
