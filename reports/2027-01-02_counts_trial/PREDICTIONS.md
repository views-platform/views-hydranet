# Counts trial: predictions and reading rules

Written on 2 January 2027, before the runs, for views-hydranet#868 (story #872). Model
`pale_orchard` on views-models branch `exp/849-counts-trial` (views-models#849). One config, run twice on one pod:
40 lessons (run 1), then 300 lessons (run 2). Random start 42. Counts in, counts out (`identity`),
body `mse_identity_point`, fixed averages, all 36 forecast months, 13 start months.

## The question

What does the real HydraNet do when the death counts go in and come out as counts, with fixed
averages? Two things are read: the size of the estimates in the cells with the most deaths, and
whether the forecast stays sane for 36 months. It is a trial with one random start. It decides
nothing by itself.

## What differs from December

The nearest earlier run is the December arm with fixed averages and random start 42
(`frosty_meadow`, views-models#848). Two things differ, so "one variable" is NOT claimed:
1. the transformation: logarithm then, none now;
2. the package commit: 8c58edf then, 0d23bf2 (`development`) now.
December read forecast month 1 only. For forecast months 2 to 36 there is nothing to compare with.

## What is read

The rows of `reader/read_36.py`: per violence type (sb, ns, os), per forecast month 1 to 36, per
start month; for the forecast and for two comparison rows, "copy the last known month" and "zero
everywhere". Nothing is pooled. From the trajectory file: how much of the gradient on the shared
weights each task gets, per lesson.

## Reading rules

1. Run 1 is judged on mechanics only. 40 lessons lie inside the 100-lesson warm-up of the learning
   rate.
2. A squared error on counts estimates a mean. A squared error on logarithms estimates something
   smaller. So "larger than December" alone is not read as better. The summed share and the two
   comparison rows are read beside every typical share.
3. Estimates below zero: in the typical share they count as zero deaths and their number is
   printed beside it (a choice of this session, the same as in the lab's counts arms). The summed
   share, the smallest value and the negative sum use the estimates as they are.
4. December's two random starts gave, state-based, forecast month 1: 27% and 45% in cells with
   100-999 deaths, 11% and 29% in cells with 1,000 or more. A difference from December that lies
   inside that gap is "cannot tell".
5. A stop (the size limit, a loss that is not a number, a refused value) is a result. No setting is
   changed to get past it.

## Predictions (run 2 unless said; each with the chance this session gives it)

P1. Run 1 goes to the end, forecast included, with no stop: 65%.
P2. Run 2 goes to the end with no stop: 60%.
P3. Run 2 has estimates below zero at forecast month 1 in all three violence types: 90%.
P4. From the trajectory file, the gradient on the shared weights. The laptop check (#869, a tiny
    made-up model) gave the three losses for the chance of deaths under 1% together, and
    state-based the largest of the three size losses.
    a. The three losses for the chance of deaths together get less than 2%, as the median over the
       300 lessons: 75%.
    b. Of the three size losses, the largest share in most lessons goes to state-based: 55%; to
       one-sided: 35%; to non-state: 10%.
P5. State-based, forecast month 1, median over start months, typical share:
    in cells with 1,000 or more deaths above 29%: 55%; in cells with 100-999 above 45%: 45%.
P6. State-based, forecast month 1, cells with 1,000 or more deaths: the summed share of "copy the
    last known month" is closer to 100% than the forecast's: 65%.
P7. State-based at forecast month 36, in most start months: the sum of the forecast is below 10%
    of the recorded sum (it fades out): 40%; the largest estimate in size is above 10 times the
    largest recorded value of that month (it grows without limit): 35%; neither: 25%.
P8. If the chance of deaths is saved: for state-based at forecast month 1 its Brier score is worse
    than that of the constant base rate in most start months: 40%.

## What this trial cannot show

One random start. Whether a difference from December comes from counts or from the newer package
commit. Anything about the fading memory.
