# Validation result (run B, origins 383-395, months 505 onward), scored once, 2026-12-25

> **VERDICTS WITHDRAWN 2026-12-25.** The calibration measure (MCB from 16 draws) prefers a forecast
> of no deaths anywhere over a right one, and the rule used it. Every MCB statement below is void.
> See `../ruler_exam/README.md`.

One model (copper_kettle configuration, NB body, 300 lessons). Fits, ranking and rule were committed
before scoring (e1bccc9; edge-case fix 923d1ff). Nothing was refitted.

## Verdict of the frozen rule (`verdict.txt`)

| type | CRPS lower, p50 | CRPS lower, p80 | AP not lower | MCB any lower | verdict |
|---|---|---|---|---|---|
| sb | 21 | 34 | 28 | 36 | worked |
| ns | 34 | 34 | 36 | 25 | worked |
| os | 19 | 18 | 22 | 0 | did not work |

Months out of 36; more than 18 needed in every column. This is what PLAN.md section 12 predicted.

## What the rule does not show

- **sb passes narrowly.** Its CRPS at p50 is lower on average in 21 months, but beyond the noise in
  only 3 (31 the same, 2 worse).
- **sb sizes got worse.** Share of recorded events above the middle of the forecast's size
  distribution (50% is right), delivered to scaled: month 1 35 to 32, month 18 40 to 35, month 36
  43 to 30. Further from 50% in all 36 months. The body scaling fitted on run A raises sb sizes;
  in run B the events are already smaller than the delivered sizes. The size error of sb changed
  direction between the two runs at month 36, so that part of the fit did not carry over.
- **Chances of the higher levels are less well calibrated** (MCB) after scaling: sb p50, p80 and p95
  worse on average in 36/36 months; ns p80 and p95 in 36/36; os at every level in 36/36. The rule
  only looked at any deaths.
- **Cells ranked by the mean of the draws** (`ap_*`), sb gets worse in 15 to 17 months, mostly the
  late ones (month 36, any deaths: 0.24 to 0.11). A user of the scaled forecast's mean would see this.
- **Most of the AP gain is from dropping the 0.20 threshold, not from the scaling** (`parts.txt`).
  For any deaths, recomposed beats delivered in 36/36 months for all three types; the gate scaling
  then adds for ns (36/36) and takes away for sb (36/36 worse) and os (20/36 worse). The body scaling
  adds AP at p50 to p95 for sb and ns, and lowers it at p50 and p80 for os.
- **ns still loses to conflictology** (own last 36 months): AP in 33 to 36 of 36 months at every
  level, CRPS in 26 to 27 months at any, p50 and p80. The 12-month mean beats the scaled forecast in
  AP at p80 and p95 in 35 to 36 months for sb and ns, 31 to 34 for os.

Better/same/worse uses a 95% interval from resampling 13 origins that overlap in time: read as rough.

Files: `compare.txt` and `summary.txt` (per type, level and month), `parts.txt` (each part's
contribution), `exact_ap.csv`. The per-event size places (37 MB) are not committed.
