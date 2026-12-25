# Why the FAO numbers are too low, and what can be done (2026-12-25)

Exploratory, not pre-registered. It scores the same forecasts that part 3 of `../2026-12-25_evaluation_foundation/PLAN.md` was
going to score, so part 3 can no longer claim that nobody had seen these numbers.

## 1. FAO is right (`delivered.py`, `delivered.txt`)

December delivery, `rusty_bucket_forecasting_20261218_203926`, average of months 563, 580, 598. Cells with any deaths, per month:

| | the networks' own expectation (gate) | in the delivered draws | recorded, average of months 551-562 |
|---|---|---|---|
| sb | 664 | 247 | 566 |
| ns | 229 | 44 | 195 |
| os | 274 | 52 | 221 |

Deaths per month, delivered against recorded: sb 3,186 / 11,869; ns 488 / 1,051; os 428 / 2,574.
Recent history is a yardstick, not the outcome: the forecast months are not known yet.

**The networks expect about the right number of cells. The step that combines gate and body removes 63% (sb) and 81% (ns, os).**
- Five of the eight models use `soft_gate`: a cell gets deaths with the gate's chance, and then the body may draw 0 again.
  Zeros are counted twice. The code names it: v0.3.1 `distributions/truncated_negative_binomial.py`, "suppresses activation TWICE" (#258).
- Three use `threshold_gate` (0.14, 0.16, 0.20): every cell below the threshold gets exactly 0.

## 2. Test on known outcomes (`levels.py`, `read.py`, `A_to_B.txt`, `B_to_A.txt`)

One model (copper_kettle configuration, NB body, threshold 0.20). Run A: outcomes up to 504. Run B: from 505. 13 start months each.
Correction applied after the forecast is made, never fed back. Fitted on one run, scored on the other, both directions.
Brier scores from stated chances.

Cells with any deaths, expected in % of recorded, months 1 / 18 / 36:

| | delivered | gate's chance used directly, zeros once | same, gate also scaled |
|---|---|---|---|
| sb, run B | 70 / 63 / 54 | 151 / 131 / 111 | 85 / 87 / 87 |
| sb, run A | 68 / 55 / 53 | 168 / 140 / 134 | 124 / 110 / 116 |
| ns, run B | 31 / 20 / 25 | 87 / 67 / 84 | 115 / 100 / 141 |
| ns, run A | 25 / 15 / 12 | 89 / 66 / 55 | 109 / 100 / 66 |
| os, run B | 37 / 23 / 21 | 169 / 130 / 118 | 120 / 110 / 111 |
| os, run A | 31 / 15 / 13 | 162 / 122 / 102 | 99 / 90 / 83 |

**Gate: yes.** With the scaled gate the Brier score at any deaths is better than delivered in all 18 comparisons (3 types, 3 months, 2
directions), by 2 to 20%. Without scaling it is better in 16 of 18; worse for sb in run A at months 1 and 36.
At the 50th percentile the scaled gate is also better in all 18, at the 80th in 12 of 18, at the 95th in 13 of 18.

**Body: no scaling that can be used.**
- Typical sizes are not too small. In cells with deaths, sizes at the 50th percentile are reached in 94 to 135% of the recorded number.
- sb has too few of the largest events late in the forecast (95th percentile, month 36: 52% and 16%). ns and os have too many (115 to 376%).
- The fitted body correction does not carry over for sb and os: at the 50th and 80th percentile it is mostly no better or worse than
  scaling the gate alone. For ns it mostly helps, but not at month 36 in run B.

**Side effect.** Repairing the gate lets the body's too large events through. Expected deaths with the gate scaled, in % of recorded, months 1 / 18 / 36:
sb 80 / 35 / 44 (B), 152 / 209 / 104 (A); ns 244 / 241 / 484, 159 / 172 / 144; **os 323 / 413 / 118, 835 / 1202 / 982**. For os the mean number of deaths would go
from far too low to far too high, and in run A its Brier score at the 80th and 95th percentile gets worse.

## 3. What this does not show

- The test model uses a threshold. No FAO model with `soft_gate`, and none of the five with a mixture body, was tested this way.
- Totals hang on a few very large events; read them as rough.
- FAO's headline column is the single most likely value (`map`). It is 0 wherever the chance of any deaths is small, also for a right forecast.

## 4. How it could reach the next forecast

- **Zeros counted once:** 0.3.1 already has the switch for NB bodies, `emit_distribution='truncated_nb'` with `soft_gate`, no retraining
  (`config_initializer.py`, ADR-073). It covers three of the eight models. The five mixture bodies need new code: only the pair nb / truncated_nb
  is allowed. The switch also changes the months fed back into the forecast, which section 2 did not test.
- **Scaling the gate:** needs past forecasts with known outcomes from each of the eight models, so test runs on pods.
