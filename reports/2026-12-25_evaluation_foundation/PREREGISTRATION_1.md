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
| CRPS | fair threshold-weighted CRPS from the level up | yes | 16, 128 | may pick a winner |
| BRIER | mean squared error of the chance of reaching the level | yes | 16, 128, exact | may pick a winner |
| QS99 | quantile score at the 99th percentile, as in views-evaluation | no | 16, 128 | may pick a winner |
| COUNT | abs log of expected / recorded number of cells reaching the level | yes | 16, 128, exact | tells if numbers are honest |
| COUNT-A | the same, only cells with deaths in the last 12 known months | yes | 16, 128, exact | same |
| COUNT-Q | the same, only cells without | yes | 16, 128, exact | same |
| MCB | miscalibration part of the Brier score, isotonic refit | yes | 16, 128, exact | same |
| MCR | abs of (mean forecast / mean recorded - 1), as in the FAO specification | no | 16, 128 | same |
| PLACE | largest gap between the places of recorded sizes in the forecast's size distribution and an even spread; cells with deaths only | no | exact | diagnostic, never picks a winner |
| RESOLUTION | smallest size ratio at which 70% of pairs are ordered rightly, ranked by the forecast mean; median over start months | no | 128 | diagnostic, never picks a winner |

COUNT, COUNT-A, COUNT-Q and MCR take expected and recorded numbers summed over the 13 start months
before the ratio, because single months can have no event. The numbers expected and recorded are
always printed beside them.

Details that change numbers: AP is the mean over the start months that have an event at that level.
Any score without a value counts as a loss for the right forecast, also when both lack it. PLACE and
RESOLUTION have no meaning for "no deaths" and are not scored on it.

COUNT, MCB and MCR cannot pick a winner: a forecast can have honest numbers in useless places.

## 6. Steps before the exam

1. **Strength of clustering.** Per type: in run A, forecast month 1, in every 10 x 10 block, recorded minus
   expected number of cells with deaths, summed over the 13 start months; its squares summed over blocks and
   divided by the sum of p(1-p). The same number is simulated from S1 for rho in 0, 0.05, 0.1, 0.2, 0.3,
   0.5 (50 realities each). The rho whose median is closest is used. Because S1 is not exactly right about
   real months, this makes the noise too large rather than too small.
2. **Controls. If one fails, the exam is VOID and nothing is read from it:**
   - C1: the recorded values themselves as forecast beat the right forecast in AP, CRPS and BRIER from draws in 100%.
   - C2: a second, independent copy of the right forecast wins between 30% and 70% on every measure from
     draws, and ties on every exact measure.
   - C3: every wrong forecast has its stated property: expected number of cells within 0.1% of what is
     stated (for size errors and exchanges: chances identical, or total identical).
   - C4: in both kinds of reality, the mean number of cells reaching each level is within five standard
     errors of the expected number.
   - C5: MCB from 16 draws prefers "no deaths" more often than not at any deaths, p50 and p80, in S1.

   C2 and C4 are looked at thousands of times, so their limits are wide enough not to fail by chance.

## 7. Classes, fixed now

The win share is the share of 200 realities in which the right forecast scores strictly better, exact ties
counting one half.

| win share | word used |
|---|---|
| 95% or more | **sees it** |
| 65 to 95% | **sees it sometimes** |
| 35 to 65% | **blind** |
| 35% or less | **misleading** |

Why 35%: with 200 realities a truly blind measure falls below it about once in 100,000 tries, so the
many comparisons cannot create false alarms.

## 8. Decision rule for stop 1

For each type and level, reading the **clustered** reality, all six forecast months and both sources:

1. **Out:** a measure that is misleading for any strong error or for "no deaths", in any month or source, is
   not used for that type and level, also when the error is one of size and the level is "any deaths". QS99, MCR, PLACE and RESOLUTION have no level; for them it holds per type.
   One exception, stated in advance: COUNT, MCB and MCR are not judged on errors of place, because they
   answer another question. COUNT-A and COUNT-Q are.
2. **Covered:** a strong error is covered if one remaining measure sees it (95%) in at least 5 of the 6
   forecast months in both sources.
3. **Judgeable:** a type and level is judgeable if too rare, too often, too small, too large, wrong place, wrong cells,
   too flat, wrong sizes and no deaths are all covered, and at least one measure that may pick a winner covers
   "no deaths" and at least one error of place. At the level "any deaths" the three errors of size are not required,
   because they do not change whether there are deaths.
4. **The set:** the smallest set of measures that covers everything. Between equals: the one with more measures
   from the FAO specification, then the one with the highest lowest win share.
5. If a level is not judgeable, it is reported which errors nobody sees. No measure is added to repair it.

The number of draws needed is read from the same table: the smallest of 16, 128, exact that is in the set.

## 9. Predictions

| # | prediction | what it is sensitive to | wrong if |
|---|---|---|---|
| P1 | MCB from 16 draws is misleading for "no deaths", all types and levels | draw noise | not misleading at one of any, p50, p80 |
| P2 | exact AP at any deaths ties (blind) for too rare, too often and all size errors | order only | any win share other than 50% |
| P3 | CRPS at any deaths sees "no deaths" and the strong errors of place, all types | place | seen in fewer than 5 of 6 months for a type |
| P4 | exact COUNT at any deaths sees strong too rare and too often, all types | level | same |
| P5 | COUNT is blind to wrong cells; COUNT-A sees it (strong) | place | COUNT sees it, or COUNT-A does not |
| P6 | MCR fails to see strong too rare in at least one type | level, largest events | it sees it for all types |
| P7 | the 95th percentile is not judgeable for os | rare events | it is judgeable |
| P8 | sb, ns and os are judgeable at any deaths | the hypothesis | one is not |

I have no prediction for QS99, PLACE and RESOLUTION, and say so.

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
