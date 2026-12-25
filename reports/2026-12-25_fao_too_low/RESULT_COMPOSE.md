# Ten ways of combining gate and body, on two periods with known outcomes (2026-12-25)

One model: the violet_visitor configuration (NB body, threshold 0.20) on views-hydranet 0.3.1, runs A (outcomes from 457) and
B (from 505), 13 start months each, forecast months 1, 6, 12, 18, 24, 36. Code `compose.py`; tables `compose_on_A.txt`,
`compose_on_B.txt`; rule `CHOICE_RULE.md`, committed before the full result was read (6a9ab49); its outcome `choice.txt`.
Brier scores from stated chances. An independent audit of the code was still running when this was written.

## Outcome of the rule: no way is eligible

Every way breaks at least one limit (`choice.txt`). The limits on the number of cells can be met. The limits on the number of
deaths cannot: with the body's own mean, expected deaths are 18 to 78% of recorded for sb, 42 to 80% for ns and 15 to 238% for os.
The cell's own last 36 months, the reference, breaks the deaths limit twice too (42%, 14%): single very large recorded events
decide those months. The limits are not relaxed.

## What the comparison shows

| | wins against `delivered` (of 96) | wins against `soft` (of 96) |
|---|---|---|
| soft (the rule of five FAO models) | 6 | |
| body alone | 84 | 90 |
| hurdle, gate as it is | 76 | 83 |
| hurdle, gate fitted on the other run | 92 | 96 |
| anchored, gate odds halved (no fit) | 89 | 96 |
| anchored, gate fitted on the other run | 90 | 96 |
| the cell's last 36 months | 49 | 61 |

1. **`soft` is the worst way.** It loses to the threshold rule in 90 of 96 comparisons, and to every repaired way with a corrected gate in 96 of 96.
2. **Cells with deaths can be put right.** Expected in % of recorded: delivered 12 to 70; soft 7 to 49; gate fitted on the other run 66 to 141.
3. **The plain hurdle (sizes = the body given that it is above zero) makes deaths far too many for os** (up to 22 times recorded), and too many for
   sb in run A (2.6 times). This agrees with the October finding that it puts the largest sizes in the quietest cells (ADR-073, M67).
4. **Anchored sizes do not do that.** The mean number of deaths is then the body's own mean (law of total expectation: chance of deaths x mean size given
   deaths = the body's mean). Deaths rise against delivered by about 1.5 times (sb), 2 to 3 times (ns), 3 to 7 times (os), and stay below 2.4 times recorded.
5. **The largest events are not repaired by any way.** Cells with deaths that reach the 95th percentile, anchored with fitted gate: sb 4 to 111% of recorded,
   ns 18 to 59%, os 37 to 244%.
6. sb at the 80th percentile: anchored is slightly worse than delivered in run A (0.2 to 0.9%), the hurdle with fitted gate slightly better.

## Added after reading the result (`base_rate.py`, level any deaths only)

The gate can be corrected with nothing fitted on past forecasts: one shift of all log-odds per type and forecast month, so that the expected
number of cells equals the average number recorded per month in the last 36 (or 12) known months.

- Cells with deaths, expected in % of recorded: 67 to 118 (36 months), 74 to 131 (12 months), in both runs, all types and months.
- Brier score at any deaths better than delivered in all 36 mean comparisons (1.4 to 20%), level with the gate fitted on the other run.
- The shift it finds for sb is -0.59 to -0.85 in both runs; halving the odds is -0.69. For ns it is +0.4 after month 1: the ns gate is too low.

This was thought of after the result was read, so it is a proposal, not a tested choice. Its Brier scores above "any deaths" are not computed yet.

## Not shown by this

- One model, one seed. No soft_gate model and no mixture body.
- Months of one trajectory are drawn independently after the forecast: only single months may be read, not paths.
- `compose.py` leaves the sizes out in cells with a gate chance below 1e-5; `compose2.py` does not. They differ by at most 0.5% in the composed chances;
  the anchored "sizes only" rows of ns are up to 19% too low in `compose.py`.
