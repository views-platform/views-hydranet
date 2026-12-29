# Pre-registration of the battery: is HydraNet's batch normalisation suboptimal or destructive?

Revision 2, 29 December 2026. Written before any code, any pod and any run of step 0.
`PLAN.md` says what is built, why each known fault cannot hide the answer, and the cost.
This file fixes the claims, the readings, the predictions and the rules.

Marks: **Checked**, **Read** (source given), **Estimated**.

## 1. The claim under test

**H-BN. Batch normalisation, as HydraNet uses it in training, keeps the body from learning the
size of the largest cells.** "As HydraNet uses it": the average and spread of one window in one
month during training, saved averages in forecasting.

Step 1 tests H-BN with a body in which nothing else is known to hide the size. Step 2 asks a
second question: **H-mask. With the NB bodies, the other known faults hide whatever batch
normalisation does.**

## 2. The variables

- Step 1, arms B, F, X: one setting differs, `normalisation` (`batch`, `fixed`, `none`). The body
  is `mse_identity_point` in all three. Two seeds each.
- Step 1, arms T, Tx: the body `mse_softplus_point`, with `batch` and with `none`. They test trap
  M2 of `PLAN.md` and nothing else.
- Step 2: within each body (NB with softplus mean, NB with exp mean) one setting differs,
  `normalisation`.

## 3. Choices made by the session, for the owner to accept or change

1. The clean body is "logarithm in, squared error on the logarithm, no activation". Ground: the
   only set-up that the lab showed right in size on five seeds with HydraNet's own input scale.
2. Two replacements for batch normalisation: fixed averages and none. Ground: `PLAN.md` M10.
3. Fixed averages are measured before training on 30 windows with the untrained network, by the
   routine that recomputes them today.
4. All 15 batch normalisations change together, the gate's too.
5. One period: trained on months 121 to 504, start months 504 to 516. Ground: it has the large
   cells. Price: one period only.
6. Seeds 42 and 43 in step 1; seed 42 in step 2.
7. 300 lessons, as the December runs.
8. Forecast month 1 only, read by the reader.
9. The borders in section 5 (0.36 on the log scale; the signs of a run that did not train).
10. Step 2's normalisation is the form that did best in step 1.

## 4. Doubts, written before any run

1. **One period, two seeds.** Two seeds show whether a difference is far larger than the seed. They
   do not give a spread.
2. **Few large cells.** 20 cells carry the class of 1,000 or more state-based deaths. Non-state
   violence has 32 cell-start-months with 100 or more, one-sided has 17. One-sided is reported and
   not judged.
3. **The clean body is not the delivered body.** A result in step 1 says what batch normalisation
   does to the network. Whether it matters for the NB is step 2.
4. **Removing batch normalisation changes more than the statistics.** The weight decay acts
   differently, the noise in training goes away, and the gap between training and forecasting
   closes. Step 1 cannot say which of these does what (`PLAN.md` M13). It answers "is batch
   normalisation as implemented harmful for the size", not "by which route".
5. **The gate shares the first three layers with the body.** A change in the gate can move the
   body. The gate is reported.
6. **The replacement may train badly.** Section 6 says how that is seen.
7. **The reader is new.** Section 7.
8. **The lab is the reason for the design, not evidence for HydraNet.** It has no LSTM.
9. **Forecast month 1 is not the delivery.** A model right at month 1 can still explode later.

## 5. The reading of step 1, fixed now

For each arm, seed, violence type and start month:
- z: the body's output for forecast month 1, averaged over the forecast's dropout passes. It is
  the model's estimate of log(1 + deaths).
- t: log(1 + recorded deaths) of that month.
- The cell's class: its recorded deaths in the last known month (0, 1-9, 10-99, 100-999, 1,000+).

**E** is the average of z - t over the cell-start-months of a class. A perfect model of this kind
has E = 0 in every class. The 90% interval resamples cells; a cell brings all its start months.
Every start month goes to the csv beside the pooled number. Nothing is pooled over violence types.

Label of one arm and seed in one class:
- **right**: E between -0.36 and +0.36 (the typical estimate is 70% to 143% of the typical
  outcome; the band the lab used).
- **too low**: E below -0.36. **too high**: E above +0.36.
- **did not train**: a sign of section 6 is present. Then no other label is given.

Label of an arm, from state-based violence, the classes 100-999 and 1,000+, both seeds:
- **RIGHT**: all four labels are "right".
- **TOO LOW**: on each seed at least one of the two classes is "too low", and none is "too high".
- **DID NOT TRAIN**: both seeds did not train.
- **MIXED**: anything else. All four numbers are shown.

Beside the labels, always shown: the two yardsticks from the record (the forecast "same as last
month", and the class's own average outcome); the slope of z on log(1 + deaths last month); the
difference between the two seeds of each arm; non-state and one-sided violence; the small classes;
the gate's exact Brier score.

**Seed rule.** A difference in E between two arms that is smaller than twice the largest
difference between two seeds of one arm (same class) is reported as "not larger than the seed".

## 6. The signs of a run that did not train

Written now, read from the run's own log and its month-1 output:
- the body's loss for state-based violence, averaged over lessons 291 to 300, is not below its
  average over lessons 11 to 20;
- or the loss is not a number at any lesson (the run then stops: that is the result);
- or z is the same value, within 0.01, in more than 99% of the cells with deaths last month;
- or, for a body with a softplus, z is below 0.01 in every cell with 100 or more deaths last month.

The 40-lesson rehearsal of each arm is read for the first two signs before the 300 lessons start.
A rehearsal with a sign is told to the owner; the arm still runs its 300 lessons unless he says
otherwise, because 40 lessons may be too few to judge.

## 7. The reader's check, before any arm is read

1. On the saved models of today's body (runs A and B of 24 December) and of the exp body (run A of
   26 December), the reader's month-1 output is compared with the record, for every dropout pass:
   the body's mean, the shape and the gate. Required: the same first month of history; in every
   class including 1,000+, summed means within 1% of the record's; correlation over cells of the
   logarithm of the mean at least 0.999.
2. If the dropout passes cannot be reproduced exactly, the reason is written down and the border
   is set from repeated reader runs with different passes, before any new arm is read.
3. On one new model of arm F: the reader against the package's own forecast code for one start
   month.
4. Every arm, new or old, is read by the reader. No number from a record is compared with a number
   from the reader.

If 1 fails and 2 does not explain it, the reader is not used, and the owner is told.

## 8. Supported, refuted, not answered: step 1

| arm B | arms F and X | H-BN |
|---|---|---|
| RIGHT | anything | **refuted**: with a clean body, batch normalisation as implemented does not keep the body from the size |
| TOO LOW | at least one is RIGHT | **supported** |
| TOO LOW | both TOO LOW | **not the cause alone**: something else in HydraNet hides the size from a clean body; named as the next thing to open |
| TOO LOW | none RIGHT, at least one MIXED or DID NOT TRAIN | **not answered**: a third seed, or another replacement; the owner chooses |
| MIXED or DID NOT TRAIN | anything | **not answered**: a third seed of arm B |

Trap M2 (arms T and Tx): **confirmed in HydraNet** if Tx did not train and X did; **not
confirmed** if Tx trained.

## 9. Predictions (Estimated, before any run)

There are two grounds, and they disagree.
- **From the lab:** with batch normalisation the logarithm set-up gave 46% and 26% of the deaths
  in the two largest classes, and 77% to 115% without. That predicts B TOO LOW and F, X RIGHT.
- **From the measurements on saved HydraNet models:** the size of a single cell is passed on
  equally under both kinds of statistics, and the window's statistics are close to the saved ones.
  That predicts a small difference, and B RIGHT.

My own, with numbers:
- Arm B, class 1,000+, E between -0.9 and -0.2 on both seeds. I give "B is TOO LOW" about an even
  chance.
- Arms F and X: RIGHT if they train. I give one chance in four that one of them shows a sign of
  section 6.
- F and X differ from each other by less than the seed rule's border.
- The two seeds of an arm differ by less than 0.25 in E in the class 100-999 (the lab moved by 15
  to 20 points).
- Arm T trains and is TOO LOW (lab: 25% and 15%). Arm Tx does not train (lab: dead).
- The small classes (0 and 1-9 deaths last month): E within 0.36 of arm B's in F and X.
- The gate's exact Brier score moves by less than 10% between arms. I am not sure.

## 10. Step 2: the NB bodies

Read as the December runs were (`reports/2026-12-25_fao_too_low/score_predictions.py`), by the
reader, for each violence type separately:
- P1: the body's mean summed, in % of recorded deaths, cells with 100 or more deaths last month,
  and the classes 100-999 and 1,000+, with the 90% interval from resampling cells.
- P3: the slope of the logarithm of the mean on the logarithm of last month's deaths.
- P5: the median shape in cells with 100 or more deaths last month.
- L: the NB's logarithmic score at month 1, averaged over cells, per class. A proper score.
- The small classes and the gate, as in step 1.

Rules, with nothing between them. "The form" is the normalisation that did best in step 1.
For each body (softplus mean, exp mean), state-based violence, cells with 100 or more deaths:
- **batch normalisation harms this body** if the arm with the form has a P1 at least 1.5 times
  the batch arm's **and** a better L in the class 100-999.
- **no harm seen** if its P1 is below 1.25 times the batch arm's.
- **between**: 1.25 to 1.5 times, or P1 and L disagree. Reported as "between", with what a second
  seed costs.

**H-mask** is supported if step 1 supported H-BN and step 2 gives "no harm seen" for the softplus
body. It is refuted if step 2 gives "batch normalisation harms this body" for the softplus body.
If step 1 refuted H-BN, H-mask has nothing to hide and is not judged.

Predictions for step 2 (Estimated): softplus body "no harm seen" or "between" (the softplus mean
follows the logarithm of last month's deaths whatever the normalisation). Exp body: I don't know.
The models with the exp mean differ most between training statistics and saved averages (12 to 24
times against 1.2 to 2), so this is the arm where I expect the largest change, in either
direction.

The border of 1.5 is a guess until step 1 has measured the difference between seeds. If step 1's
seeds differ by more than the border allows, the border is rewritten before step 2 starts, and
the owner approves it.

## 11. Rules for everything

- A run that stops, dies or gives a value that is not a number is a result. Nothing is changed to
  get past it.
- No result of step 0, and no test on trained weights, cancels a step.
- Every prediction of sections 9 and 10 is marked right or wrong in the report.
- What comes after, by outcome: `PLAN.md` section 5. Any next experiment is the owner's choice.
