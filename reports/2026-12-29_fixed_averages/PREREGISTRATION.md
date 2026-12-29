# Pre-registration: fixed averages in HydraNet's batch normalisation

Written 29 December 2026, before the option is coded, before any pod, and before the reader of
forecast month 1 exists. `PLAN.md` in this folder says what is built and what it costs. This file
fixes what is claimed, what is predicted and what would refute it.

Marks: **Checked** (in this session, on the thing itself), **Read** (from a file or an earlier
session, source given), **Estimated**.

## 1. Hypotheses

- **H1. The batch's own statistics hide the size of a window's largest cells from the body while
  it trains.** With fixed averages the body's mean at forecast month 1 rises in cells with 100 or
  more deaths last month, under both links.
- **H2. Both conditions are needed together.** Fixed averages with today's softplus mean stay far
  below the recorded deaths. Fixed averages with mean = exp(raw) come to the recorded size.
- **H3. Fixed averages do not harm the small cells.** In cells with 0 to 9 deaths last month the
  body's mean stays within a factor of 1.5 of the partner arm's.

H1 and H2 come from the lab (`PLAN.md` section 2.2) and from the measurement on saved HydraNet
models (`PLAN.md` section 2.4). Neither has been tested by training a HydraNet.

## 2. The one variable

`bn_statistics`: `batch` (today) or `fixed` (`PLAN.md` section 3.1). Arm NF is arm N with `fixed`.
Arm EF is arm E with `fixed`. Nothing else differs within a pair: configuration, 300 lessons, seed
42, data files, package versions.

The two pairs differ from each other in the link of the mean (softplus or exp). That difference
was the variable of the experiment of 25 December and is not tested again here.

## 3. Choices made by the session, for the owner to accept or change

1. **Fixed averages, not "no normalisation".** Ground: it keeps the network's layers and saved
   files as they are, and the lab's two forms gave the same picture. Price: the starting scale
   comes from untrained weights.
2. **The averages are measured before training, on 30 windows, with the untrained network.**
   Ground: the same routine and the same number of windows as today's recomputation after
   training. Not varied.
3. **All 15 batch normalisations change, the gate's too.** Ground: one switch is one variable.
   Price: the gate can change; it is reported (section 6) and decides nothing.
4. **Both periods, four training runs.** Ground: run A has complete partners; run B has the large
   cells (223 cell-start-months with 100 or more state-based deaths against 71, and 20 cells with
   1,000 or more against 1; **Read**, `predictions_today_A.txt` and `_B.txt`).
5. **The partners are the runs of 24 and 25 December, not run again.** Ground: cost, and the same
   choice was made and reviewed for arm E. Price: the new code is a later commit. Test 4 of
   `PLAN.md` section 3.2 (bit-for-bit under `batch`) is what stands for it; pods are not checked
   against each other.
6. **Forecast month 1 only, read by a new reader** (`PLAN.md` section 3.3). Ground: the cause is
   tested where nothing is fed back; arm E's run B left no record of its forecast.
7. **One seed (42).** Ground: cost. Price: section 4, doubt 1.
8. **The reading rules and the borders in sections 5 and 7.**

## 4. Doubts, written before the runs

1. **One seed.** Changing how the averages are found changes the whole training path, so the same
   seed pairs nothing. In the lab one run of the logarithm set-up moved by 15 to 20 points around
   100% between seeds (five seeds). For HydraNet the movement between seeds is not known. A
   difference smaller than a factor of 1.5 between partners is not read as an effect.
2. **Few large cells.** Run A: 71 cell-start-months in 41 cells with 100 or more state-based
   deaths, one cell with 1,000 or more. Run B: 223 in 67 cells, 20 cells with 1,000 or more.
   Non-state: 50 and 32 cell-start-months. One-sided: 3 and 17. Sums in these classes hang on a
   few cells. One-sided violence is reported and not tested.
3. **Percent of recorded deaths is not a proper score.** A model that is too high everywhere would
   look good on it. So the small cells (H3), the slope and the shape are read beside it, and
   nothing here is called a test of use.
4. **The measurement behind H1 shows what trained weights do, not what would be learned.** The
   trained model answers a war ten times larger under the saved averages although it never saw
   that in training. So the route from "hidden in training" to "too low at forecast time" is an
   inference, and this experiment is its first test.
5. **Fixed averages may train badly.** Batch normalisation also steadies training. Without the
   batch's statistics the loss can become a value that is not a number, or training can be slower
   in 300 lessons. A stop is a result (section 7). A slow run would look like "no effect".
6. **Another reason for a change.** Fixed averages also change the size of the weight updates. A
   higher mean could come from that and not from the size becoming visible. The ten-times test on
   the new models (section 6, M) is read to tie the two together; it does not prove it.
7. **The exp mean can run away during training.** Training feeds the model's own forecast back in
   some lessons (scheduled sampling). With larger means that can grow. A stop is a result.
8. **The reader is new code.** If it is wrong, every number is wrong the same way. It must
   reproduce three existing records first (section 6).
9. **The lab is not HydraNet.** No LSTM, no forecast, another loss, one window over all months as
   a batch. Its numbers are the reason for the hypotheses, not evidence for them.
10. **Month 1 is not the delivery.** The December delivery is 36 months of fed-back draws. A model
    that is right at month 1 can collapse or explode later (arm E did in run B).

## 5. Predictions (Estimated, written before any run)

Forecast month 1, state-based violence, body's mean summed in % of recorded deaths, by the
cell's deaths last month. The partners' numbers are **Read** from the three existing records;
arm E run B has no record yet and is read with the reader.

| arm | period | 100 or more | 100-999 | 1,000+ | slope on last month | median shape, 100 or more |
|---|---|---|---|---|---|---|
| N (exists) | A | 10.1 | 13.5 | 1.1 (1 cell) | 0.14 | 0.167 |
| N (exists) | B | 5.1 | 10.5 | 1.9 (20 cells) | 0.22 | 0.039 |
| E (exists) | A | 56.6 | 71.1 | 18.9 (1 cell) | 0.65 | 0.312 |
| E (model saved) | B | I don't know | 40 to 110 | below the 100-999 value | 0.5 to 0.8 | I don't know |
| **NF** | A | 20 to 45 | 25 to 55 | not read (1 cell) | 0.25 to 0.5 | above 0.167 |
| **NF** | B | 10 to 30 | 20 to 45 | 4 to 12 | 0.3 to 0.5 | above 0.039 |
| **EF** | A | 75 to 130 | 85 to 130 | not read (1 cell) | 0.8 to 1.05 | 0.3 to 1.0 |
| **EF** | B | 60 to 130 | 80 to 130 | 50 to 120 | 0.8 to 1.05 | 0.3 to 1.0 |

Grounds: for NF, the lab's NB went from 8% and 1% to 26% and 5% with fixed averages, about three
to four times. For EF, the lab has no NB with an exponential mean; the range is the lab's
logarithm set-up without batch statistics (77% to 115% over five seeds), widened. For arm E run B
I have no ground beyond run A.

Other predictions:
- **Non-state violence**, cells with 100 or more deaths last month (N: 6.1% in A, 12.4% in B; E:
  72.1% in A): NF 15% to 45%; EF 80% to 140%.
- **Small cells (H3)**: in cells with 0 deaths and with 1 to 9 deaths last month, the body's mean
  of NF is within a factor of 1.5 of N's, and EF's within a factor of 1.5 of E's, in all three
  types and both periods.
- **M, the ten-times test on the new models** (the whole history of a window times ten, 30
  windows, state-based cells with 100 or more deaths; under fixed averages training and
  forecasting are the same): NF gives a median factor of 1.5 to 2.5; EF gives 4 to 10.
- **Training**: all four runs finish 300 lessons with a loss that is a number. I am less sure for
  EF (doubt 7).
- **The gate**: I don't know. I expect its exact Brier score at month 1 to move by less than 10%
  either way.

## 6. Method

**The reader's check, before any new run is read.** The reader is run on the saved models of arm
N run A, arm N run B and arm E run A. For state-based and non-state violence, the body's mean
summed over cells with 100 or more deaths last month must be within 10% (relative) of the
record's, and the slope on last month within 0.05. For cells with 0 and with 1 to 9 deaths last
month the summed mean must be within 10%. If one of these fails, the reader is not used.
The tolerance is not zero because the reader's dropout passes need not be the recorded ones.

**The runs.** As views-models#842: copper_kettle's configuration, 300 lessons, seed 42, the two
data files of #840 checked by sha256, package versions pinned to the #840 pods, views-hydranet
from one commit (tag v0.3.1, the exp body, the new option). Training only. The models session
runs them; a new model folder per arm is fine if its configuration equals the partner's in
everything but the name and `bn_statistics`. The two configuration files are compared before
launch, by me.

**What is read, by the existing scoring script, for each arm, period and violence type, each
separately:**
- P1: body's mean summed in % of recorded deaths, cells with 100 or more deaths last month, with
  the 90% interval from resampling cells; the classes 100-999 and 1,000+; every start month in the
  csv beside the pooled row.
- P3: slope of the logarithm of the mean on the logarithm of last month's deaths, classes from 10
  upwards; the record's own slope beside it.
- P4: body's mean in cells with 0 and with 1 to 9 deaths last month, as a ratio to the partner's.
- P5: median shape in cells with 100 or more deaths last month.
- G: the gate at month 1: exact Brier score of the chance of deaths, per type, beside the
  partner's. Reported.
- M: the ten-times test of `unet-lab/probes/hydranet_bn/history.py` on the new models.

Nothing is pooled over violence types or periods. Forecast months 2 to 36 are not read.

## 7. What refutes each hypothesis (any one is enough; nothing is explained away afterwards)

- **H1** is refuted if, in state-based violence, NF's P1 (100 or more) is below 1.5 times N's in
  both periods **and** EF's is below 1.5 times E's in run A. If one pair passes and the other
  fails: not settled, and said so.
- **H2** is refuted in its first half if NF's P1 (100 or more) is 70% or more in either period
  (fixed averages alone would be enough). It is refuted in its second half if EF's P1 (100 or
  more) is below 50% in both periods.
- **H3** is refuted if a small-cell ratio is outside a factor of 2 in any type and period.
- **M** fails, and with it the reading of doubt 6, if NF's median factor is below 1.2.

Rules fixed now:
- A run that stops, or whose loss is not a number, is a result. It is reported as "stopped at
  lesson n" and nothing is changed to get past it. If EF stops in training, H2's second half is
  "not tested", not "refuted".
- "Right in size" at month 1 means P1 between 70% and 143% in the class 100-999 and, in run B, in
  the class 1,000+. It is a word for the report, not a claim that the forecast is good.
- A difference between partners below a factor of 1.5 is reported as "not read as an effect on
  one seed".

## 8. What happens after, by outcome

- **EF is right in size in both periods and H3 holds:** the next question is whether it holds on
  more seeds and what happens at months 2 to 36. Both need the owner's yes. Nothing is released.
- **NF and EF are both within a factor of 1.5 of their partners:** conclusion 1 of the lab does
  not carry over to HydraNet's forecast at month 1. That is told first. The batch normalisation
  stays as it is, and the work goes back to the link and the feedback.
- **A run stops in training:** told first, with the lesson and the values. Whether to try the
  form without normalisation is the owner's choice.
- **Mixed (one period, or one pair):** reported as not settled, with what a second seed would
  cost.
- In every case: each prediction of section 5 marked right or wrong, in one table.
