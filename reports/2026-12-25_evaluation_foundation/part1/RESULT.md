# Result of part 1: which measures recognise a right forecast?

2026-12-25. Rules: `../PREREGISTRATION_1.md`, frozen in dfffac4 before the exam ran; code unchanged since (`git diff`
is empty). Controls C1 to C4 passed. 72 units, 105,120 rows, no gap. Rule applied by `decide.py` -> `decision.json`.
Lowest win share per measure and error: `tables.txt`. Clustered reality throughout.

## Answer

The Brier score sees every strong error, on its own, wherever a level can be judged, except "wrong sizes" for os at the
50th percentile, where CRPS sees it. This holds when it is computed from the forecast's stated chances. From 16 draws
it is misleading everywhere except sb at any deaths.

| type | any deaths | 50th percentile | 80th percentile | 95th percentile |
|---|---|---|---|---|
| sb | judgeable | judgeable | judgeable | **no**: too rare, too flat |
| ns | judgeable | judgeable | judgeable | **no**: too rare, too flat |
| os | judgeable | judgeable (Brier + CRPS) | **no**: too flat | **no**: too rare, too flat |

"No" names the strong errors that no permitted measure sees.

## What the rule chose, and what is proposed for use

The rule prefers the fewest draws that work: Brier from 16 draws for sb any, from 128 draws for the other judgeable parts,
and exact Brier + CRPS from 16 draws for os at the 50th percentile. Our single-model runs have 16 draws, so 128 is not
available there. Exact Brier covers the same errors in every one of those parts, so **the proposal is exact Brier
everywhere**. This is a choice made after reading the exam, and is Simon's to accept.

| role | measures |
|---|---|
| gives the verdict | exact Brier; for os at the 50th percentile also CRPS from 16 draws |
| shown beside it, no verdict alone | CRPS; exact AP; expected against recorded number of cells (all, recently active, quiet) |
| out | AP from draws; Brier from 16 draws; MCB in every form; QS99 |

PLACE (where the recorded size falls in the forecast's own size distribution, cells with deaths only) looks at the body alone. It sees
sizes too small or too large, weak and strong, in at least 99% of realities, and strong wrong sizes in 88% or more. By the
pre-registration it is a diagnosis and never picks a winner.

MCR is never misleading, but blind to several errors; it stays a reported number, as pre-registered.

## How small an error the exact Brier score sees (weak errors, lowest win share)

- sb: 98 to 100% at any deaths, 90 to 100% at p50, 74 to 100% at p80.
- ns: 88 to 100% at any deaths, 82 to 100% at p50, 72 to 100% at p80.
- os: 78 to 100% at any deaths, 75 to 100% at p50.

(Errors of size are left out at any deaths, where they change nothing.) So errors of a factor 2 to 3 are seen; errors of about 20 to 25%
in how often are seen reliably only for sb, at any deaths and at p50.

## Why the sessions contradicted each other

- MCB prefers "no deaths anywhere" to the right forecast, in 100% of realities from 16 draws (P1). It also fails from exact chances.
- AP from 16 draws prefers a forecast with twice too many cells with deaths to the right one, at any deaths: in nearly every
  reality for os, and for ns in S1; in most for ns in S2 and sb in S1; **not** for sb in S2.
- QS99 from 16 draws prefers "too often" to the right forecast for all three types in S2, and in S1 for ns and in most months for sb,
  not for os. It prefers "no deaths" in S1 in some months for sb and most for os.

(Corrected 2026-12-25, same day: the first version said "in nearly every reality" and "for all three types" without naming the source.)

## Predictions

| | | |
|---|---|---|
| P1 | right | MCB from 16 draws misleading for "no deaths": win share 0% in all 54 looks |
| P2 | **wrong** | CRPS from 16 draws does not see "too flat", in any type |
| P3 | right | |
| P4 | right | |
| P5 | right | MCR misses strong "too rare" for sb and os |
| P6 | right | |
| P7 | right | |
| P8 | **wrong** | one measure, Brier, is enough at any deaths for all types |

Hypothesis H also expected no judgeable 95th percentile: right. It expected the 80th percentile to be judgeable for all types: wrong for os.

## What this does not show

- "Right" here is a model of reality. A measure that passes can still fail on real data (section 10 of the pre-registration).
- The exact Brier score judges the stated chances. If users receive only 16 draws, it does not judge the noise those draws add.
- Two wrong forecasts were never compared with each other. In practice both are wrong.
