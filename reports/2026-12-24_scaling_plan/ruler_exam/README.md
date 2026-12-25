# Do the measures recognise a right forecast? (2026-12-25)

`exam.py` draws "reality" from the scaled forecast itself, so that forecast is right by construction.
It then scores it beside forecasts with a known error. Three origins (383, 389, 395), months 1, 18, 36,
16 draws; medians in `exam.txt`. Exploratory: written after run B was scored.

| measure | result |
|---|---|
| MCB from 16 draws | FAILS. "Never any deaths" gets a better (lower) MCB than the right forecast, at every level and type. |
| size ratio (median of forecast mean / recorded, cells with deaths) | FAILS. The right forecast reads 0.06 to 0.33; for sb, sizes three times too large read 0.99. |
| CRPS from the 95th percentile up | FAILS. For each type at least one wrong forecast has a lower median than the right one. |
| CRPS at any, 50th, 80th | the right forecast has the lowest median |
| expected / recorded number of cells reaching a level | near 1 when right, moves with every error tried; blind to where the cells are |
| place of the size given deaths (origin 389, month 1) | near one half when right, moves the right way when sizes are 3x off |
| AP | not examined yet |

Why MCB fails: for a rare event, always saying 0 costs only (share of events) squared, while a
chance read from 16 draws carries noise of about chance x (1 - chance) / 16, which is larger.

Consequence: condition 3 of the frozen rule used this MCB, so the verdicts in `../run_B/RESULT.md`
are withdrawn for all three types. They are not replaced by the opposite verdicts.

`counts.py` gives expected and recorded cells for both runs, also split by deaths in the last 12
known months (`counts_A.csv`, `counts_B.csv`). For run A the scaling was fitted on the same run.

**Note 2026-12-25, after the full exam (`../../2026-12-25_evaluation_foundation/part1/RESULT.md`):** the CRPS row for the 95th percentile
is too strong. Those numbers counted from one death too high and rest on one reality per case. In the full exam CRPS is never
misleading there, but mostly too weak to see an error. The MCB row is confirmed, and holds from exact chances too.
