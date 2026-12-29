# Fixed averages in HydraNet's batch normalisation: the experiment plan

Written 29 December 2026, before any code and before any pod. Nothing here is approved yet.
The pre-registration (hypotheses, predictions, what would refute them) is `PREREGISTRATION.md`
in this folder. This file says what is built and run, in which order, and what it costs.

Every claim is marked **Checked** (checked in this session on the thing itself), **Read** (taken
from a file or an earlier session, with the source) or **Estimated**.

## 1. The question

Does HydraNet give the right size in its largest cells at forecast month 1 when its batch
normalisations stop using the statistics of the window at hand during training?

"The largest cells" are cells with 100 or more recorded deaths in the last known month.
"Forecast month 1" is the first forecast month, where no draw has been fed back yet.

## 2. What we know

### 2.1 The problem

**Read** (`reports/2026-12-25_fao_too_low/LOG_LINK.md` section 2, and `predictions_today_A.txt`,
`predictions_today_B.txt` there; re-read today). Today's model (copper_kettle configuration, NB
body, package 0.3.1), forecast month 1, state-based violence, cells with 100 or more deaths last
month: the body's mean summed is 10.1% of the recorded deaths in run A and 5.1% in run B. In the
class of 1,000 or more deaths it is 1.9% in run B (20 cells).

### 2.2 The two lab conditions

**Checked** in the lab on 27 to 29 December (local repository `unet-lab`, file `RESULTS.md`; the
lab is HydraNet's U-Net alone, with no LSTM, no gate and no forecast: it gives a month back from
that same month). A squared-error network is right in size on every seed run only when both hold:

1. **No statistics of the batch at hand in training.** With batch normalisation, counts in and
   counts out gives 4% of the recorded deaths in the largest class; with averages measured once
   before training ("fixed averages"), or with no normalisation, 96% to 105% (six runs, two
   seeds).
2. **Input and loss on the same scale.** Logarithm in and counts out gives 15% and 21% in the
   largest class; logarithm in and logarithm out gives 77% to 115% (five seeds).

With the NB body (logarithm in, mean through a softplus) fixed averages alone gave 26% and 5% in
the two largest classes, against 8% and 1% with batch normalisation (one seed each).

### 2.3 Condition 2 on the real HydraNet

**Read** (`predictions_logE_A.txt`; views-models#842). HydraNet reads log(1 + deaths) and gives its
NB mean through a softplus, so it is a mixed-scale set-up. The run of 25 and 26 December changed
one line: mean = exp(raw) (body `nll_exp_nb`). Run A, month 1, state-based, cells with 100 or more
deaths last month: 56.6% of recorded (90% interval 36.8 to 115.9), against 10.1% today. Class
100-999: 71.1% against 13.5%.

**Checked** today in the pod logs: run B of that body trained, and its forecast stopped at the
first start month, forecast month 17, on the size limit of ADR-082 (a draw of 36 million). It
left no record. Its trained model file is saved.

### 2.4 Condition 1 on the real HydraNet

**Checked** today in HydraNet's code (`train/training_engine.py`): training feeds one window of
32 by 32 cells and one month per call of the network. So each batch normalisation takes its
average and spread over 1,024 cells of one month. The four LSTM layers come before the first batch
normalisation. Forecasting uses saved averages.

**Checked** today on saved, trained models, without training anything (`unet-lab`,
`probes/hydranet_bn/`, results in its `RESULTS.md`). 30 windows, months 121 to 456, fed month by
month with the memory carried. The whole history of a window is made ten times larger, and the
body's mean is compared with the unchanged run. State-based violence, median factor:

| the cell's deaths in the input month | batch's own statistics (as in training) | saved averages (as in forecasting) |
|---|---|---|
| 1-9 | 2.42 | 3.33 |
| 10-99 | 1.37 | 1.99 |
| 100-999 | 1.05 | 1.63 |
| 1,000+ (273 cell-months) | 0.99 | 1.52 |

The model is the copper_kettle calibration model of 23 December (NB body with softplus, 300
lessons; the configuration of arm N). The same test is running on the four saved models of arms N
and E (both periods); its numbers are added here when they are in.

Under the statistics the model trains with, a war ten times as large gets the same mean in its
cells with 100 or more deaths. Under the saved averages the same weights give more. In small cells
the answer is there under both.

What this measurement does not show: that a HydraNet trained with fixed averages gives the right
size. It shows what trained weights do under the two statistics, not what would be learned.

## 3. The experiment

A two-by-two table on the real HydraNet. Two cells exist. Two are new.

| | batch's own statistics (today) | fixed averages (new) |
|---|---|---|
| mean = softplus(raw) (today) | **N**: exists, 24 December (views-models#840) | **NF**: new |
| mean = exp(raw) | **E**: exists, 25 December (views-models#842) | **EF**: new |

Each arm has two periods, as #840 and #842 had: run A (trained on months 121 to 456, start months
456 to 468) and run B (trained on 121 to 504, start months 504 to 516). So there are four new
training runs: NF-A, NF-B, EF-A, EF-B.

Each new run differs from its existing partner in one thing: how the batch normalisations get
their averages. Everything else is that partner's: copper_kettle's configuration, 300 lessons,
seed 42, the same two data files (checked by sha256, no new download), the same package versions.

### 3.1 What "fixed averages" is

- Before the first lesson, the averages and spreads of every batch normalisation are measured with
  the untrained network on 30 windows, by the routine that today recomputes them after training.
- During training every batch normalisation uses these saved numbers. Its own scale and shift are
  still learned.
- After training nothing is recomputed. Forecasting uses the same numbers as training.

A batch normalisation with fixed averages is a learnable scale and shift per channel with a
particular starting value. The lab ran both forms ("fixed" and "none") and both worked there.

All 15 batch normalisations change together, the gate's too. That is one switch.

### 3.2 The code

One new option in HydraNet's configuration, `bn_statistics`, with the values `batch` (default,
today's behaviour) and `fixed`. On a branch from tag v0.3.1 plus the commit of the exp body
(783feaa), installed on the pod from the commit, as #842 did. No release.

Tests, written first and shown to fail:
1. With `fixed`, a window gives the same body output in training mode and in forecasting mode
   (dropout off).
2. With `fixed`, the saved averages are the same before and after a lesson.
3. With `fixed`, the recomputation after training does not run, and the model's settings file says
   `fixed`.
4. With `batch`, a short training run gives the same weights, bit for bit, as the code before
   the change.
5. With `fixed`, the whole history of a window times ten changes the body's mean in training mode
   (the known-answer form of section 2.4).

Then a code review at low or medium and an independent audit of the new tests.

### 3.3 Reading forecast month 1 without the 36-month forecast

The question is about forecast month 1. The 36-month forecast is not needed for it, costs 2 hours
per run, and can stop on the size limit and leave no record (run B of arm E did).

So a small reader is built: for each start month it feeds the recorded history through the trained
network as the forecast does (saved averages, the forecast's dropout passes) and saves the body's
mean, shape and the gate for forecast month 1, in the format of the existing recorder. The existing
scoring script (`reports/2026-12-25_fao_too_low/score_predictions.py`) then reads all arms.

**The reader is not used until it reproduces the three records we have**: arm N run A, arm N run
B and arm E run A. The tolerance is fixed in the pre-registration. If it cannot reproduce them, the
fallback is the full evaluation as in #842, with its cost and its risk of a stop.

The reader also gives arm E run B its first month-1 numbers, from the saved model.

### 3.4 What is read

Fixed in `PREREGISTRATION.md`. In short: the body's mean in % of recorded deaths at forecast month
1, per violence type, per period, per size class of last month's deaths, with every start month
shown beside the pooled number; the slope of the mean on last month's deaths; the shape; the gate;
and the ten-times test of section 2.4 on the new models.

Not read: forecast months 2 to 36, and whether the forecast is usable. That is a later question
and depends on the feedback of draws (`reports/2026-12-25_fao_too_low/PULL_BACK.md`).

## 4. Order of work

1. The owner reads this plan and the pre-registration, with the two reviews. Nothing below starts
   before his yes.
2. Issues: one in views-hydranet for the option, one in views-models asking for the four runs
   (as #842), with the price confirmed first.
3. The option and its tests, on a branch, with the review gate.
4. The reader, checked against the three records. On the laptop if it fits (one forward pass over
   the grid per month, no draws), else on a pod.
5. The four runs: training only, then the reader on the pod before it is shut down.
6. The reading, against the pre-registration. One report, every prediction marked right or wrong.

## 5. Cost

**Checked** in the pod logs of #842: training 300 lessons took 3 hours 35 minutes; the 36-month
evaluation took 2 hours 4 minutes more.

**Read** (views-models#842, a comment of 25 December): $0.75 per pod hour.

**Estimated**: four training runs of 3.6 hours with 20 minutes of set-up each: about 16 pod hours,
about $12. With margin $15. The reader's pod time is not known until it is built; I expect minutes
per run. The 36-month evaluation is not part of this and would add about $1.60 per run.

## 6. What needs the owner's yes

- The design: the two new arms, both periods, the reading at forecast month 1 only.
- The session-made choices listed in `PREREGISTRATION.md` section 3.
- The pods and their price, once the models session has confirmed it.
- Any merge.

## 7. Harm conditions (checked at the end)

- A number is reported pooled over violence types, or over forecast months.
- The reader is used although it did not reproduce the three records.
- A new run differs from its partner in more than the one option.
- A run that stops or gives a value that is not a number is restarted with changed settings.
- A pod starts without the owner's yes for it.
