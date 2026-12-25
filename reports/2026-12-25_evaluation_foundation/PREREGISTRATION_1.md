# Pre-registration, part 1: which measures recognise a right forecast?

Written 2026-12-25, before the exam code has produced any result. Belongs to `PLAN.md` part 1. The
commit that freezes it is named in `LOG.md`. After that commit it changes only by a dated amendment at
the bottom, and never once the exam has been read.

## 1. Question and hypothesis

**Question.** Given recorded deaths and a forecast, which measures give the right forecast a better
score than a forecast with a known error, often enough to be trusted, with the amount of data we have?

**Hypothesis H.** For each type, at any deaths, the 50th and the 80th percentile, there is a small set
of already used measures in which every strong error is seen by at least one, and no measure prefers a
wrong forecast. For the 95th percentile I expect that there is no such set.

**What the answer would look like if H were false:** some error that no measure sees, or only measures
that sometimes prefer the wrong forecast. Then that type and level is declared not judgeable.

## 2. What is known already, and is therefore not a finding

Seen on 2026-12-25 (`../2026-12-24_scaling_plan/ruler_exam/`; three start months, months 1, 18, 36, one
reality each): MCB from 16 draws prefers "no deaths anywhere"; the size ratio does not read 1 for a
right forecast; CRPS from the 95th percentile can prefer a wrong forecast; expected against recorded
counts move with every error tried. The exam must reproduce the first. The size ratio is not examined
again: it is dropped.

## 3. How reality is made

**Known forecasts, two sources.** In each, every cell has a chance of any deaths `p` and a distribution
of sizes given deaths. Reality is drawn from exactly these, so this forecast is right by construction.

- **S1, model-like:** the scaled forecast of run A. `p` is the scaled chance averaged over the 16
  passes. Sizes are a negative binomial above zero with the 16-pass averages of log mu and log theta.
- **S2, history-like:** each cell's own last 36 months. `p` is the share of months with deaths, the
  sizes are the recorded non-zero months. Cells without deaths have `p = 0`.

**Unit.** One type, one forecast month (1, 6, 12, 18, 24, 36), all 13 start months of run A (last known
months 456-468), 64,742 cells. A score is the mean over the 13 start months, as in our real tables.
This is the only averaging. Types, forecast months and levels stay apart.

**Two kinds of reality.** In both, each cell's own chance and size distribution are exactly as stated.

- **Independent:** cells do not influence each other. Easier than reality.
- **Clustered:** neighbouring cells and successive months share luck. Gaussian copula: each block of
  10 x 10 cells has a shock that stays the same over the 13 start months; one shock for whether there
  are deaths, one for the size. Strength `rho` per type, chosen by the rule in section 6.

**Repeats:** 200 realities for every unit, source and kind. The random draws a forecast is scored
from are renewed each time and are independent between forecasts.

**Levels:** any deaths, and the 50th, 80th, 95th percentile for run A as already fixed in
`../2026-12-24_scaling_plan/run_A/levels.json`.

## 4. The forecasts with a known error

One error at a time, applied to the right forecast.

| name | construction | weak | strong |
|---|---|---|---|
| too rare | the same shift to every cell's log-odds, solved so that the expected number of cells is k times the right one | k = 0.8 | k = 0.5 |
| too often | same | k = 1.25 | k = 2 |
| too small | each size times k, rounded, at least 1 | k = 0.67 | k = 0.33 |
| too large | same | k = 1.5 | k = 3 |
| wrong place | the whole forecast moved east by n cells; a cell whose source is not land keeps its own; expected number of cells restored | n = 1 | n = 3 |
| wrong cells | the forecasts of a random share of all cells are exchanged among themselves | 10% | 50% |
| too flat | log-odds multiplied by b around their event-weighted mean, expected number restored: too many in quiet cells, too few in active ones | b = 0.85 | b = 0.6 |
| wrong sizes | the size distributions of a random share of the cells that can have deaths are exchanged; chances untouched | 10% | 50% |
| no deaths | zero everywhere | | one version |

"Wrong sizes" is new compared with `PLAN.md`. Without it, nothing tests whether a measure sees that
the large events are put in the right cells.

**Known ranking.** Only: the right forecast is better than each wrong one. Nothing else is claimed.

## 5. The measures

Better is lower unless stated. S = 16 and S = 128 are random draws; "exact" uses the stated chances.

| id | measure | per level | from | role |
|---|---|---|---|---|
| AP | chance-corrected average precision, cells ranked by the chance of reaching the level (higher is better) | yes | 16, 128, exact | may pick a winner |
| CRPS | fair threshold-weighted CRPS: whether, and how far, the level is reached. Deaths are whole numbers, so the scale is counted from level - 1; at any deaths this is the ordinary CRPS | yes | 16, 128 | may pick a winner |
| BRIER | mean squared error of the chance of reaching the level | yes | 16, 128, exact | may pick a winner |
| QS99 | quantile score at the 99th percentile, as in views-evaluation | no | 16, 128 | reported per type, never in a set |
| COUNT | abs log of expected / recorded number of cells reaching the level | yes | 16, 128, exact | tells if numbers are honest |
| COUNT-A | the same, only cells with deaths in the last 12 known months | yes | 16, 128, exact | same |
| COUNT-Q | the same, only cells without | yes | 16, 128, exact | same |
| MCB | miscalibration part of the Brier score, isotonic refit | yes | 16, 128, exact | same |
| MCR | abs of (mean forecast / mean recorded - 1), as in the FAO specification | no | 16, 128 | reported per type, never in a set |
| PLACE | largest gap between the places of recorded sizes in the forecast's size distribution and an even spread; cells with deaths only | no | exact | diagnostic, never picks a winner |
| RESOLUTION | smallest size ratio at which 70% of pairs are ordered rightly, ranked by the forecast mean; median over start months | no | 128 | diagnostic, never picks a winner |

COUNT, COUNT-A, COUNT-Q and MCR take expected and recorded numbers summed over the 13 start months
before the ratio, because single months can have no event. In part 2 the numbers
expected and recorded are always printed beside them.

Details that change numbers: AP is the mean over the start months that have an event at that level.
Any score without a value counts as a loss for the right forecast, also when both lack it. PLACE and
RESOLUTION have no meaning for "no deaths" and are not scored on it.

COUNT, COUNT-A, COUNT-Q and MCB cannot pick a winner: a forecast can have honest numbers in useless places.
QS99 and MCR have no level, so they cannot say whether a level can be judged. They are examined because the FAO
specification uses them, and their win shares are shown per type.

## 6. Steps before the exam

1. **Strength of clustering.** Per type: in run A, forecast month 1, in every 10 x 10 block, recorded minus
   expected number of cells with deaths, summed over the 13 start months; its squares summed over blocks and
   divided by the sum of p(1-p). The same number is simulated from S1 for rho in 0, 0.01,
   0.02, 0.03, 0.05, 0.1, 0.2, 0.5 (50 realities each). The smallest rho whose median is at least the recorded
   number is used. S1 is not exactly right about real months, and the choice is rounded up, so the noise is
   probably too large rather than too small. If even 0.5 is not enough, the exam stops.
2. **Controls. If one fails, the exam is VOID and nothing is read from it:**
   - C1: the recorded values themselves as forecast beat the right forecast in AP, CRPS and BRIER from draws in 100%.
   - C2: a second, independent copy of the right forecast wins between 30% and 70% on every measure from
     draws, and on PLACE. (On the other exact measures a copy is identical, so there is nothing to check.)
   - C3: every wrong forecast has its stated property: expected number of cells within 0.1% of what is
     stated; chances of deaths identical for the size errors; totals at every level identical for exchanged cells.
   - C4: in both kinds of reality, the mean number of cells reaching each level is within five standard
     errors of the expected number.

   C2 and C4 are looked at thousands of times, so their limits are wide enough not to fail by chance. C1 and C2
   leave out realities in which the measure has no value.
3. If a control fails, the code writes no table and the decision code stops. A new run starts in an empty folder;
   scores made by other code are refused.

The exchanged cells are picked once per start month and stay the same in all 200 realities.

## 7. Classes, fixed now

The win share is the share of 200 realities in which the right forecast scores strictly better, exact ties
counting one half.

| win share | word used |
|---|---|
| 95% or more | **sees it** |
| 65 to 95% | **sees it sometimes** |
| 35 to 65% | **blind** |
| 35% or less | **misleading** |

Why 35%: with 200 realities a truly blind measure falls to it about once in 75,000 looks. Over all looks that
is less than one expected false alarm. Shares are rounded to nine decimals, and scores that differ by less than one
part in 10^9 are a tie. A share that comes from missing values is marked as such in the table.

## 8. Decision rule for stop 1

For each type and level, reading the **clustered** reality, all six forecast months and both sources:

1. **Out:** a measure that is misleading for any error, weak or strong, or for "no deaths", in any month or source,
   is not used for that type and level, also when the error is one of size and the level is "any deaths". One
   exception: COUNT knows only totals, so it is not judged on wrong place, wrong cells, too flat and wrong sizes. It cannot
   cover them either.
2. **Covered:** a strong error is covered if one remaining measure sees it (95%) in at least 5 of the 6
   forecast months in both sources.
3. **Judgeable:** a type and level is judgeable if too rare, too often, too small, too large, wrong place, wrong cells,
   too flat, wrong sizes and no deaths are all covered, and at least one measure that may pick a winner covers
   "no deaths" and at least one of wrong place, wrong cells, too flat. At the level "any deaths" the three errors of
   size are not required, because they do not change whether there are deaths.
4. **The set:** the smallest set of measures that covers everything. Between equals, in this order: more measures
   from the FAO specification (CRPS, Brier); the fewest draws (16 before 128 before exact chances); the highest lowest
   win share; the alphabet. The number of draws each measure needs is part of its name in the set.
5. If a level is not judgeable, it is reported which errors nobody sees. No measure is added to repair it.

## 9. Predictions

"Seen" means: clustered reality, strong error, at least 5 of 6 forecast months in both sources.

| # | prediction | what it is sensitive to | wrong if |
|---|---|---|---|
| P1 | MCB from 16 draws is misleading for "no deaths" at any deaths, p50 and p80, all types, S1, all months | draw noise | a share above 35% anywhere there |
| P2 | CRPS from 16 draws at any deaths sees "no deaths" and the three strong errors of place, all types | place | one is not seen |
| P3 | exact COUNT at any deaths sees strong too rare and too often, all types | total | one is not seen |
| P4 | exact COUNT-A at any deaths sees strong wrong cells, all types | place | it is not seen |
| P5 | MCR from 128 draws fails to see strong too rare in at least one type | largest events | it is seen for all types |
| P6 | the 95th percentile is not judgeable for os | rare events | it is judgeable |
| P7 | sb, ns and os are judgeable at any deaths | the hypothesis | one is not |
| P8 | the smallest set at any deaths needs more than one measure, all types | | one measure is enough |

True by construction, so not predictions: exact AP at any deaths ties for too rare, too often and the size errors;
exact COUNT cannot tell exchanged cells. I have no prediction for QS99, PLACE and RESOLUTION, and say so.

## 10. Ways this could mislead us

1. The right forecast is a model of reality, not reality. A measure that passes can still fail on real data for
   a reason not built in. Passing is necessary, not sufficient.
2. 13 start months overlap. The clustered reality imitates that with a simple rule. If real dependence is longer
   or wider than 10 cells, the exam is too kind.
3. The strong errors are factors of 2 and 3. "Sees it" says nothing about smaller errors; the weak column does.
4. S1 comes from the scaling this work is meant to judge. S2 is there so that no measure passes only because it
   suits S1.
5. The exam does not compare two wrong forecasts with each other. In real life both forecasts are wrong. A
   measure that recognises the right one may still order two wrong ones strangely.
6. I wrote the measures, the errors and the rule. An independent reader without my reasoning checks this
   document and the code before the freeze.

## 11. What happens after

- H holds: the sets become the measures of parts 2 and 3. The list is closed.
- H fails for a type and level: no verdict is given there in parts 2 and 3. That is a result.
- A control fails: VOID. The fault is found, the amendment is dated, and the exam is run again from the start.
- Simon sees the table in every case, also if it goes against what I expected.
