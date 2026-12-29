# Pre-registration of the battery: is HydraNet's batch normalisation suboptimal or destructive?

Revision 3, 29 December 2026. Written before any code, any pod and any run of step 0.
Revision 2 was reviewed by two independent reviewers. Both found the arms sound and the reading
rules not; section 12 lists what changed. `PLAN.md` says what is built, why each known fault
cannot hide the answer, and the cost.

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
  is `mse_identity_point` in all three. Two seeds each. A seed sets both the weights' start and
  the windows, so the arms of one seed train on the same windows in the same order.
- Step 1, arms T, Tx: the body `mse_softplus_point`, with `batch` and with `none`. They test trap
  M2 of `PLAN.md` and nothing else.
- Arm B': the trained models of arm B, with their saved averages recomputed on other windows
  (`PLAN.md` section 4). No training.
- Step 2: within each body, one setting differs, `normalisation`.

## 3. Choices made by the session, for the owner to accept or change

1. The clean body is "logarithm in, squared error on the logarithm, no activation". Ground: the
   only set-up that the lab showed right in size on five seeds with HydraNet's own input scale.
2. Two replacements for batch normalisation: fixed averages and none. They are not two
   independent ways: fixed averages are "none" with another starting scale. If they disagree, that
   points to the starting scale or to training speed in 300 steps.
3. Fixed averages are measured before training on 30 windows with the untrained network, layer by
   layer, each layer seeing the layers before it already fixed.
4. All 15 batch normalisations change together, the gate's too.
5. One period: trained on months 121 to 504, start months 504 to 516.
6. Seeds 42 and 43 in step 1.
7. 300 lessons, as the December runs. That is 300 steps of the optimiser.
8. Forecast month 1 only, read by the reader.
9. **The smallest difference that counts: 0.2 on the log scale** (the typical estimate changes by
   about 22%). Ground: it is the size of the lab's movement between seeds, and far below the
   shortfall we are looking for (a factor of 10 is 2.3 on that scale).
10. The config of a body without a distribution cannot be copper_kettle's in five settings that
    the package refuses for such a body: `n_head_samples` (4 becomes 1), `rollout_feedback`
    ('sample' becomes 'mean'), `dump_body_mean` (off), `forecast_composition` ('threshold_gate'
    becomes 'self_zeroed') and `gate_threshold` (removed). **Read** from the helper that built the
    code, who tried each one. **Checked** by me in the training code: these settings act in the
    forecast and in the two feedback paths of training, which are both switched off in this
    configuration. They are the same in arms B, F, X, T and Tx. Step 2's NB arms keep
    copper_kettle's own values.
11. Every arm sets `trajectory_log_path`, so the per-lesson log is written. copper_kettle does not
    set it. It writes a file and changes nothing in training.
12. The fixed averages are the average and spread over all cells, months and windows of the 30
    measuring windows together (with the batch normalisation's own small constant under the
    square root). That is not what today's recomputation saves, which is the average of the
    spreads of single window-months.

## 4. Doubts, written before any run

1. **One period, two seeds.** Two seeds show whether a difference is far larger than the seed. They
   do not give a spread.
2. **Few large cells.** 20 cells carry the class of 1,000 or more state-based deaths. Non-state
   violence has 32 cell-start-months with 100 or more, one-sided has 17. One-sided is reported and
   not judged.
3. **The test year is one year.** The average outcome of its largest cells is itself uncertain by
   0.37 (class 100-999) and 0.50 (class 1,000+) on the log scale (90% interval from resampling
   cells; **Read**, computed by a reviewer on the data file). That luck is the same for every arm.
   So "right" and "too low" against the outcome are not used to decide. The difference between
   arms is, and it does not depend on the outcome at all (section 5).
4. **The clean body is not the delivered body.** Whether a result matters for the NB is step 2.
5. **Removing batch normalisation changes more than the statistics.** The noise in training goes
   away and the gap between training and forecasting closes. The weight decay is small here (it
   shrinks the weights by about 3.5% over 300 steps; **Read**, worked out by both reviewers).
   Gradient clipping may act differently; its use is logged in every arm. Step 1 answers "is batch
   normalisation as implemented harmful for the size", not "by which route".
6. **The gate shares the first three layers with the body.** The gate is reported.
7. **300 steps are few.** A replacement that is only slower would look like "no effect" or
   "harmful". Section 6 is there for that.
8. **The lab is the reason for the design, not evidence for HydraNet.** It has no LSTM. Its
   numbers are shares of summed deaths, not differences on the log scale.
9. **Forecast month 1 is not the delivery.**

## 5. The reading of step 1, fixed now

For each arm, seed, violence type, start month and cell:
- z: the body's output for forecast month 1, averaged over the forecast's dropout passes. It is
  the model's estimate of log(1 + deaths).
- The cell's class: its recorded deaths in the last known month (0, 1-9, 10-99, 100-999, 1,000+).

**The deciding number is the contrast**, per class and per seed:
C(F) = average over the class of (z of arm F minus z of arm B), same seed, same cells, same start
months. C(X) likewise. The recorded outcome is not in it, so the test year's luck is not in it.
Its 90% interval resamples cells; a cell brings all its start months.

For one replacement (F or X) in one class:
- **larger**: on both seeds C is 0.2 or more and its interval lies above 0.
- **no difference**: on both seeds the whole interval of C lies between -0.2 and +0.2.
- **smaller**: on both seeds C is -0.2 or less and its interval lies below 0.
- **between**: anything else. Both numbers are shown, and what a third seed costs.

**The anchor**, which says whether "larger" is a repair: E-fit, the average of (z minus log(1 +
recorded deaths)) over the same classes for the 61 start months 432 to 492, all inside the
training period. A body that has learned the size has E-fit near 0 there. Its 90% interval
resamples cells. Sixty-one start months are used because 13 would leave 7 cell-start-months in 6
cells in the class 1,000+ (**Read**, counted by a reviewer on the data file). With 61 the class
1,000+ still has only 15 cell-start-months in 9 cells, and its outcome is uncertain by about 0.39.
So in that class the anchor will probably be "undecided", and the likely wording there is
"larger; repair not decided" or "no difference". The class 100-999 has 542 cell-start-months in
163 cells. The contrast itself is not affected: it uses the test start months (41
cell-start-months in 20 cells in the class 1,000+).
- Arm B is **short on its own training months** in a class if, on both seeds, the whole interval
  of E-fit lies below -0.2.
- It is **not short** if, on both seeds, the whole interval lies above -0.2.
- Otherwise the anchor is **undecided** in that class, and is reported with its intervals.

Shown beside, and deciding nothing: E on the 13 test start months for every arm, with its
interval; two yardsticks from the record (the forecast "same as last month", and the class's own
average outcome); the slope of z on log(1 + deaths last month); the difference between the two
seeds of each arm; non-state and one-sided violence; the small classes; the gate's exact Brier
score; the ten-times test on the new models.

Nothing is pooled over violence types. Every start month goes to the csv.

## 6. The signs of a run that did not train

The arms of one seed see the same windows, so their losses can be compared lesson by lesson.
Logged at every lesson, per violence type: the body's loss, and the loss that the best single
number for that window would have had.

A run **did not train** if one of these holds:
1. its loss is not a number at any lesson (the run then stops: that is the result);
2. over lessons 291 to 300, its body loss for state-based violence is 0.9 or more of the loss of
   the best single number (it is no better than a constant);
3. for F, X and Tx: over lessons 291 to 300, its body loss for state-based violence is more than
   1.5 times arm B's (arm T's for Tx) on the same lessons;
4. at forecast month 1, over the cells with deaths in the last known month, the spread (standard
   deviation) of z is below 0.05;
5. at forecast month 1, over those cells, the rank correlation of z with the deaths of the last
   known month is below 0.3;
6. for a body with a softplus: z is below 0.01 in every cell with 100 or more deaths last month.

If arm B itself shows sign 2, in its rehearsal or in its 300 lessons, the sign is at fault and
not arm B: late windows are quiet, and the best single number may already be hard to beat there.
Sign 2 is then dropped for every arm, and the owner is told.

A run with a sign is labelled "did not train" and gets no other label. For the 40-lesson
rehearsal the signs 1 to 3 are read on lessons 31 to 40. A rehearsal with a sign is told to the
owner; the arm still runs its 300 lessons unless he says otherwise.

## 7. The reader's check, before any arm is read

The reader is built from the package's own forecast code, stopped after forecast month 1, with
the same seeds for the dropout passes. The memory is built once per model, because the LSTM
layers have no dropout and no batch normalisation (**Read** from a reviewer who checked the code;
to be checked again when the reader is written).

1. On the saved models of today's body (runs A and B of 24 December) and of the exp body (run A of
   26 December), the reader's output is compared with the record, for every dropout pass: the
   body's mean, the shape and the gate. Required: the same first month of history; in every class
   including 1,000+, summed means within 1% of the record's; correlation over cells of the
   logarithm of the mean at least 0.999.
2. If that cannot be reached, the reader is not used until the reason is found and written down.
   A reader compared only with itself is not a check.
3. On one new model each of arms B, F and X: the reader against the package's own forecast for
   one start month.
4. Every arm is read by the reader. No number from a record is compared with one from the reader.

## 8. Supported, refuted, between: step 1

Judged in state-based violence, in each of the two classes 100-999 and 1,000+.

| the best of F and X in the class | arm B on its own training months | H-BN in that class |
|---|---|---|
| larger | short | **supported**: batch normalisation as implemented keeps the body from the size |
| larger | not short | **larger, not a repair**: the replacement gives larger estimates, but B had learned its training months. Reported with the test-month E of all arms |
| larger | undecided | **larger; repair not decided**: the estimates are larger, and the training months cannot say whether B was short. Reported with the intervals |
| no difference (both F and X) | short or not | **refuted**: no effect of batch normalisation larger than 0.2 in a clean body |
| smaller (both F and X), and they trained | short or not | **refuted, and it helps**: without it the estimates are lower |
| between | | **between**: numbers shown, a third seed offered |
| F and X both did not train | | **not answered**: the replacements failed in 300 lessons; the owner chooses between more lessons and another replacement |
| B did not train | | **not answered** |

"The best of F and X": the one with the larger C among those that trained. If only one of them
trained, the table is read with that one alone, and the report says that the other did not
train. If F is "larger" and X
is "no difference" or the reverse, the class is "supported" or "larger, not a repair" as the
table says, and the report states that the two replacements disagree and by how much.

"Supported" also needs the replacement itself not to overshoot: its own E-fit on the training
months must not be above +0.2 on both seeds. If it is, the class is "larger, and too high", and
is reported so.

H-BN over the two classes: **supported** if supported in at least one and not refuted in the
other; **refuted** if refuted in both; otherwise the two class results are reported as they are.

If H-BN is refuted and arm B is short on its own training months: something other than batch
normalisation keeps a clean body from the size. That is named as the next thing to open.

Trap M2 (arms T and Tx): **confirmed in HydraNet** if Tx did not train and X did; **not
confirmed** if Tx trained.

Arm B' (saved averages recomputed): the same contrast against arm B, C(B'), read by the same
rules. "Larger" means the averages that HydraNet saves today lower its estimates.

## 9. Predictions (Estimated, before any run)

There are two grounds, and they disagree.
- **From the lab:** with batch normalisation the logarithm set-up gave 46% and 26% of the summed
  deaths in the two largest classes. Without normalisation it gave 77% to 115% (five seeds). With
  fixed averages it gave 77% and 64% (one seed). On the log scale that is a contrast of roughly
  0.5 to 1.3. That predicts "larger".
- **From the measurements on saved HydraNet models:** the size of a single cell is passed on
  equally under both kinds of statistics (1.12 against 1.14), and the window's statistics are close
  to the saved ones. That predicts "no difference".

My own, with numbers:
- C(X) in the class 1,000+: between 0.0 and 0.6. I give "larger" about one chance in three, "no
  difference" one in three, "between" one in three.
- C(F) and C(X) differ by less than 0.2 on the same seed.
- The two seeds of a contrast differ by less than 0.25.
- Arm B is short on its own training months in the class 1,000+ (E-fit below -0.2). I am not sure.
- No arm of B, F, X shows a sign of section 6. I give one chance in four that X or F does.
- Arm T trains. Arm Tx does not train (the lab's softplus set-up died without normalisation).
- C(B') is below 0.2 in both classes. I don't know its sign.
- The small classes (0 and 1-9 deaths last month): C within -0.2 to 0.2 for F and X.
- The gate's exact Brier score moves by less than 10% between arms. I am not sure.

**Added after step 0b, before any pod run (29 December, evening).** The lab was run with
HydraNet's training regime (the next month as the task, statistics of one window in one month;
`unet-lab/RESULTS.md`). With that normalisation the lab network gave the largest state-based cells
a hundredth or less of their size; without normalisation the contrast on the same cells was +2.5
to +4.5 in the class 1,000+ and +1.75 to +3.0 in 100-999, on two seeds. My prediction for the
lab's contrast (0.3 to 1.2) was wrong by a wide margin. The lab has no LSTM, so this does not
settle anything for HydraNet. I change my own prediction for step 1: C(X) in the class 1,000+
between 0.3 and 3; "larger" two chances in three. The predictions above stay as written, so both
can be marked.

## 10. Step 2: the NB bodies

Read as the December runs were (`reports/2026-12-25_fao_too_low/score_predictions.py`), by the
reader, for each violence type separately. The deciding number is again a contrast with no
outcome in it: the average over a class of (log of the body's mean in the arm with the
replacement, minus the same in the batch arm), with its interval from resampling cells. The same
words as in section 5: larger (0.2 or more, interval above 0), no difference (interval inside
-0.2 to 0.2), smaller, between. Shown beside: P1 (the mean summed, in % of recorded deaths), the
slope, the shape, the NB's logarithmic score per class, the small classes, the gate.

**H-mask** is supported if step 1 supported H-BN and step 2 gives "no difference" for the body
with the softplus mean. It is refuted if step 2 gives "larger" for that body. If step 1 refuted
H-BN, H-mask is not judged.

Step 2 has one seed per arm as planned, so "between" is likely, and a second seed is offered with
its price. Which four runs step 2 is made of is fixed with the owner after step 1 is read. The
plan's set is N, NF, E, EF on seed 42. The reviewers' alternative is the exp pair alone on two
seeds, because the models with the exp mean differ most between training statistics and saved
averages (12 to 24 times against 1.2 to 2).

Predictions for step 2 (Estimated): softplus mean: "no difference" or "between". Exp mean: I don't
know.

## 11. Rules for everything

- A run that stops, dies or gives a value that is not a number is a result. Nothing is changed to
  get past it.
- No result of step 0, and no test on trained weights, cancels a step.
- Every prediction of sections 9 and 10 is marked right or wrong in the report.
- What comes after, by outcome: `PLAN.md` section 5. Any next experiment is the owner's choice.

## 12. What changed from revision 2, after the second pair of reviews

- **The deciding number is now the difference between arms, not a label against the outcome.**
  Both reviewers showed that the fixed border of 0.36 sat inside the test year's own uncertainty,
  so the luck of that year would have decided the verdict for all arms at once. The difference
  between arms on the same cells does not contain the outcome.
- **A smallest difference that counts (0.2) is fixed**, and "no difference" is a result that can
  be reached, not only a failure to see one.
- **An anchor on the training months** says whether a larger estimate is a repair, and separates
  "cannot learn the size" from "does not carry to the test year". After the reviewers' second
  look it uses 61 start months and its interval, not 13 start months and its point.
- **The signs of a run that did not train are rebuilt.** The old first sign could not fire: the
  training windows get quieter over the lessons, so the loss falls for a network that learns
  nothing. The new signs compare with arm B and with the best constant on the same lessons, and
  add the spread and the rank correlation of the output.
- The gaps in the table of section 8 are closed (an arm that is too high, replacements that
  disagree, replacements that do not train).
- Arm B' is new: one reviewer found that today's saved averages are computed on the busiest
  windows only (**Checked** by me afterwards in `training_engine.py` and the model's settings
  file: threshold ratio 0.665).
- The reader is built from the package's own code and is never checked against itself.
- The lab's numbers in section 9 now include the fixed-averages run (64%), which revision 2 left
  out.
- Step 2 decides on a contrast as well, and its four runs are fixed with the owner after step 1.
