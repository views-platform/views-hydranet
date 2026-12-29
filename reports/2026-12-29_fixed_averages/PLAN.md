# Is HydraNet's batch normalisation suboptimal or destructive? The battery

Revision 3, 29 December 2026. Revision 1 (one experiment, two new arms) and revision 2 (this
battery) were each reviewed by two independent reviewers; section 8 lists what changed. Nothing here is
approved. No code is written and no pod is asked for.

The pre-registration (what is claimed, predicted and what refutes it) is `PREREGISTRATION.md`.

Marks: **Checked** (in this session, on the thing itself), **Read** (from a file or an earlier
session, source given), **Estimated**.

## 1. The question

The owner, 29 December: "The prime question right now is: is the batch normalisation implemented
in a suboptimal or directly destructive way?" and: the battery must answer that, without the
answer being hidden behind the other faults we have found.

Everything is read at forecast month 1, where no draw has been fed back.

## 2. What exactly is under suspicion

| | suspicion | what we have |
|---|---|---|
| S1 | In training, each batch normalisation uses the average and spread of one window in one month (1,024 cells). A factor common to the window never reaches the body. | **Checked** on five saved models: a window ten times larger gets the same mean in its cells with 100 or more deaths (factor 0.96 to 1.06 in the three softplus models). Twice larger: the same picture. **Checked** on one model: the size of a single cell is passed on equally under both kinds of statistics (1.12 and 1.14). |
| S2 | Training uses the window's own statistics, forecasting uses saved averages. So the model forecasts with a behaviour it was not trained with. | **Checked**: in cells with 1,000 or more deaths the body's mean is 0.78 of the forecasting value when the training statistics are used. In the two models with the exponential mean, a window ten times larger gets 12 to 24 times the mean in forecasting and 1.2 to 2 times with the training statistics. One of those two models is the one whose forecast exploded. |
| S3 | Statistics of 1,024 cells, most of them empty, are noisy. That noise goes into every training step. | **Checked**: in the first layer the window's spread is 0.52 to 1.31 of the saved one (10th to 90th percentile). |
| S4 | A fault in the code that handles the saved averages (which passes update them, the recomputation after training). | **Checked** after a reviewer found it: the saved averages are recomputed after training on 30 windows drawn as in the first lessons, which are the busiest windows (threshold ratio 0.665 in the model's settings file). Late training uses windows down to a ratio of 0.05, and forecasting covers the whole map. The rest of that code is not examined; its own notes record earlier faults of this kind (C-184, C-328). |

All of this was measured on models that were trained the old way. Such a measurement shows what
those weights do. It cannot show what a HydraNet would learn with another normalisation. Only
training shows that, and that is what the battery does.

Sources: `unet-lab/RESULTS.md` (sections of 29 December), `unet-lab/probes/hydranet_bn/`.

## 3. The known faults that could hide the answer, and what stops each one

| | known fault | how it would hide the answer | what the battery does |
|---|---|---|---|
| M1 | HydraNet reads logarithms and gives the NB mean on the count scale. The mean then follows the logarithm of last month's deaths. (**Read**, `LOG_LINK.md`; lab conclusion 2.) | The body stays too low whatever the normalisation. "No effect" would be read as "batch normalisation is fine". | Step 1 uses a body with input and loss on the same scale: logarithm in, squared error on the logarithm. |
| M2 | A softplus on a log-scale output. In the lab that set-up died as soon as batch normalisation was taken out. HydraNet's only squared-error body has it (**Checked**: `mse_softplus_point`). | The network dies without batch normalisation, and that is read as "removing it is harmful". | Step 1 adds a body with no activation on the output. The existing body with the softplus runs once beside it, to show the trap in HydraNet itself. |
| M3 | The NB's shape goes very small in large cells; the loss then barely pulls on the mean. (**Read**, lab, 27 December.) | The mean stays low although the size is visible. | No NB in step 1. Step 2 has the NB and reads the shape. |
| M4 | Draws are fed back for 36 months. Forecasts can explode and stop on the size limit. | A stopped forecast leaves no numbers. Later months mix the body with the feedback. | Forecast month 1 only, read from the trained model by a reader. No 36-month forecast. |
| M5 | The gate and the rule that combines it with the body. | A cell set to 0 by the gate looks like a body that is too low. | The body's own output is read, before the gate. The gate is reported beside it. |
| M6 | Runs with different seeds differ, and batch normalisation has made HydraNet's seeds disagree before. | A difference between two arms could be the seed. | Two seeds for every arm of step 1. The movement between seeds is measured, not guessed. |
| M7 | The December runs are on older code and other pods. | A difference could be the code or the pod. | Every arm of a step is new, from one commit, started in one batch. The December runs are shown beside, as information. |
| M8 | A network that trains badly, or only slowly, under a new normalisation. There are only 300 steps of the optimiser. | It would be read as "no effect" or "harmful", when it only did not train. | A 40-lesson rehearsal of every arm first. Six written signs of a run that did not train (pre-registration, section 6): against arm B and against the best constant on the same lessons, and on the spread and rank of the output. Every arm is also scored on months it trained on. |
| M9 | Percent of recorded deaths is the wrong reading for a squared error on the logarithm. And the test year is one year: the average outcome of its largest cells is uncertain by 0.37 to 0.50 on the log scale, the same for every arm (**Read**, computed by a reviewer). | A perfect model would look too low, or the luck of the year would decide the verdict for all arms at once. | Step 1 decides on the difference between arms on the same cells. The outcome is not in that number. An anchor on months inside the training period says whether a larger estimate is a repair. |
| M10 | "Fixed averages" is one way to remove the window's statistics. | If that one way fails, nothing is learned about batch normalisation. | Two forms run side by side: fixed averages, and no normalisation (a learned scale and shift per channel). They are not independent: fixed averages are "none" with another starting scale. If they disagree, that points to the starting scale or to training speed. |
| M11 | The training code switches the network to training mode on every window. | A "fixed" setting made by switching the layers' mode would be undone without notice, and the run would train with the window's statistics after all. | The new layer always computes with the saved numbers, whatever the mode. A test proves it, and every run logs a check at its end. |
| M12 | The reader of forecast month 1 is new code. | Every number wrong in the same way. | The reader must reproduce three existing records closely, and all arms are read by the reader, never one by a record and one by the reader. |
| M13 | Weight decay acts differently once the normalisation is gone. | An effect could come from that and not from the size becoming visible. | Small here: the decay shrinks the weights by about 3.5% over the 300 steps (**Read**, worked out by both reviewers). Gradient clipping at 1.0 may act differently without the normalisation, so the gradient's size before clipping and the share of clipped lessons are logged in every arm. |

## 4. The battery

### Step 0. Free, on the laptop, before any pod

- **0a. An audit of the code that handles batch normalisation (S4).** Which passes change the
  saved averages, what the recomputation after training does, and whether forecasting on the whole
  map uses them as training's windows did. Read-only. An independent agent does it with a clean
  context.
- **0b. The lab made to look like HydraNet's training.** One window and one month per batch
  (today the lab uses one window over all months), and the task "give next month" (today: the same
  month). Logarithm in, squared error on the logarithm, no softplus. With batch normalisation and
  without. This is the simulation that the project's rules ask for before a design decision.

**Step 0 informs the predictions. It does not decide whether step 1 runs.** A lab without an LSTM
cannot say what HydraNet learns.

### Step 1. The clean test bed, in the real HydraNet (pods)

One body in which nothing else is known to hide the size: logarithm in, squared error on the
logarithm, no activation on the output (new body, working name `mse_identity_point`).

| arm | normalisation | seeds |
|---|---|---|
| B | batch normalisation as today | 42, 43 |
| F | fixed averages (measured once before training, never from the window) | 42, 43 |
| X | none (a learned scale and shift per channel) | 42, 43 |
| T | batch normalisation as today, with HydraNet's existing body `mse_softplus_point` | 42 |
| Tx | no normalisation, with `mse_softplus_point` | 42 |
| B' | the trained models of arm B, saved averages recomputed (a) on windows drawn as in the last lessons and (b) on the whole map; no training | 42, 43 |

Arms B, F and X answer the question. Arms T and Tx show whether trap M2 is real in HydraNet: the
lab says Tx dies. Arm B' asks about S4: do the averages that HydraNet saves today, taken from the
busiest windows, lower its estimates? It costs reader time only.

All arms: copper_kettle's configuration except `body` and the normalisation; 300 lessons; trained
on months 121 to 504 (the period of run B, which has the large cells: 223 cell-start-months with
100 or more state-based deaths in 67 cells, 20 cells with 1,000 or more; **Read**,
`predictions_today_B.txt`); the data file of views-models#840 checked by sha256. Training only.
Then the reader for the 13 test start months 504 to 516 and for the 61 start months 432 to 492
inside the training period (the anchor).

Eight training runs.

### Step 2. The NB bodies (pods), after step 1 is read

The bodies that HydraNet delivers with. Here faults M1 and M3 are present on purpose: the step
shows whether they hide what step 1 found.

| arm | body | normalisation |
|---|---|---|
| N | NB, mean = softplus(raw) (today's model) | batch |
| NF | the same | the form that did best in step 1 |
| E | NB, mean = exp(raw) | batch |
| EF | the same | the form that did best in step 1 |

Seed 42, the same period and data as step 1, all four new from one commit. Four training runs.

**Step 2 runs whatever step 1 shows.** Which four runs it is made of is fixed with the owner
after step 1 is read. The set above is the plan's. The reviewers' alternative is the exp pair
alone on two seeds: they expect little from the softplus pair, and the models with the exp mean
differ most between training statistics and saved averages. If no form does better than batch
normalisation in step 1, step 2 uses fixed averages.

## 5. What every outcome of step 1 says

The deciding number is the difference between arms on the same cells: the estimate of F (or X)
minus the estimate of B, on the log scale, per size class. The outcome is not in it. "Larger" is
0.2 or more on both seeds; "no difference" is within 0.2 on both seeds; the exact rules are in the
pre-registration (sections 5 and 8). For the classes of 100 to 999 and of 1,000 or more deaths
last month, state-based violence:

| F or X against B | B on months it trained on | what it says about batch normalisation |
|---|---|---|
| larger | too low | As implemented it keeps the body from the size. It is destructive for the size. |
| larger | not too low | The replacement gives larger estimates, but B had learned its training months. Not a repair; reported with all numbers. |
| no difference | too low | Batch normalisation is not the cause. Something else in HydraNet keeps even a clean body from the size: the LSTM, the windows, the 300 steps or the balance between the body's and the gate's loss. That is the next thing to open. |
| no difference | not too low | Batch normalisation is not what hides the size, and a clean body learns it. The fault is in the NB bodies (M1, M3). Step 2 shows whether it adds to it. |
| smaller | | It helps. Without it the estimates are lower. |
| between | | Numbers shown, a third seed offered. |
| the replacements did not train | | Not answered by 300 lessons. More lessons or another replacement; the owner chooses. |

Beside it, for S2: the gap between training statistics and saved averages on the new models of arm
B. In arms F and X that gap is zero by construction. And for S4: arm B'.

Only the last two rows leave the question open, and each says what closes it.

## 6. Code

On a branch from tag v0.3.1 plus the commit of the exp body. No release. Tests first.

1. **The normalisation setting** `normalisation`: `batch` (default, today), `fixed`, `none`.
   - A layer that computes with saved numbers whatever the mode (M11). It is not a kind of
     PyTorch batch normalisation, because the recomputation after training resets every layer of
     that kind and would overwrite the fixed numbers. The numbers are stored with the model and
     are not trained. A very small spread measured on the untrained network gets a floor.
   - The fixed numbers are measured layer by layer, each layer seeing the layers before it
     already fixed.
   - Tests: same output in training and forecasting mode; saved numbers identical, bit for bit,
     before and after a whole training run including its end; the model's settings file names the
     value; with `batch`, a short training run gives the same weights as the code before the
     change; with `fixed` and `none`, a window ten times larger changes the body's output in
     training mode.
2. **The body** `mse_identity_point`: squared error on log(1 + deaths), output used as it is. This
   is not a small change (**Read** from both reviewers, who checked the code): the network, the
   body classes, the config check and the check at the first training step all assume a softplus
   for a body without a distribution, and only distribution bodies get a starting value. About
   seven files, and the list of bodies says a new entry is the owner's decision (ADR-081). Two
   settings of copper_kettle are refused for such a body and must differ (pre-registration,
   section 3, choice 10). Tests: far below zero it still has a gradient; the head's bias starts at log(1.5). The output
   itself does not start at exactly that value: the random starting weights add to it, more under
   `batch` and `fixed` than under `none` (**Read** from the code review, which measured it). So
   the arms begin at slightly different outputs. That belongs to what the normalisation is.
3. **The reader** of forecast month 1 (M12). A script built from the package's own forecast code,
   stopped after month 1, with the memory built once per model.
4. **Logged at every lesson**, per violence type: the body's loss, the loss of the best single
   number for that window, the gradient's size before clipping and whether it was clipped (M8,
   M13). Per run: the distance between each layer's live statistics and its saved ones.
5. A seed sets the weights' start and the windows together, so the arms of one seed see the same
   windows.

Review at low or medium and an independent audit of the new tests, as always.

**State on 29 December, late evening.** The code of items 1, 2 and the lesson log is on branch
`experiment/normalisation-battery` (head 8c58edf; issue #863), reviewed, its tests audited. The
reader is in `reader/`. Written before any run had finished: `reading/read_step1.py` (section 5, 8
and signs 4 to 6), `reading/read_log.py` (signs 1 to 3), `recompute/recompute_averages.py` (arm
B'). Each was tested against known answers and against planted faults. The choices that the
pre-registration left open are listed at the top of `read_step1.py`.

Arm B' has a third variant, `first`: today's own recomputation with new draws of windows and
dropout. It shows how much the averages move by the draw alone, so that `late` can be told from
that. It decides nothing by itself. The runs' script does not log the distance between live and
saved statistics (item 4); it is not built, and no rule uses it.

## 7. Cost and order

**Checked** (pod logs of views-models#842): 300 lessons take 3 hours 35 minutes. **Read**
(views-models#842): $0.75 per pod hour.

| | runs | pod hours (Estimated) | cost (Estimated) |
|---|---|---|---|
| rehearsals, 40 lessons, every arm of step 1 | 5 short | 4 | $3 |
| step 1 | 8 | 32 | $24 |
| step 2 | 4 | 16 | $12 |
| the reader on the pods (if the memory is built once per model) | | 2 | $2 |
| **all** | | **54** | **$41** |

The earlier estimate of $21 to $25 was for revision 1. The battery costs more because every arm
is new (M7) and step 1 has two seeds (M6).

Order: the owner's yes to the design; step 0; the code with its tests; the reader checked on the
three December records; rehearsals; step 1; its reading; step 2; its reading. A pod starts only
with the owner's yes for that step and its price, confirmed by the models session.

## 8. What changed after the reviews

After the reviews of revision 2 (both: the arms are sound, the reading rules are not): the
result is now decided on the difference between arms and not on a label against the outcome; the
signs of a run that did not train are rebuilt; arm B' is added; the size of the code change is
stated honestly. Details: `PREREGISTRATION.md` section 12.

After the reviews of revision 1:

- The two planned measurements that speak for a small effect are now in section 2, beside the
  one that speaks for a large one.
- The claim "both conditions are needed together" is gone. The record of 26 December already
  contradicted it.
- No December run is used as a partner (M7). Two seeds in step 1 (M6).
- Rehearsals and written signs of a run that did not train (M8).
- Every hypothesis has a "supported if" and a "refuted if" with nothing between them.
- The reader is checked more tightly, and reads every arm (M12).
- The wrong statement about scheduled sampling is removed (it is switched off in this
  configuration; **Checked**).
- The check that could not fail (the ten-times test with a border of 1.2) is now reported only.
- New: the clean test bed (step 1), because revision 1 tested batch normalisation only through
  the NB bodies, where M1 and M3 could hide it.

## 9. Harm conditions (checked at the end)

- A number pooled over violence types, or over forecast months.
- Arms of one step that differ in more than the stated setting.
- A run that stops, dies or gives a value that is not a number is restarted with changed settings.
- A cheap test on trained weights is used to cancel a step.
- The reader used without having passed its check.
- A pod started without the owner's yes for it.
