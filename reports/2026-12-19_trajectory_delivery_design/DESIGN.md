# Design: deliver the trajectory that was fed back

Story #786 of epic #780. Draft 1, 2026-12-19. Decided by the owner on 2026-12-19 (section 9).
No package code is changed by this page. It settles issues #723, #728 and #730.

Every number below is marked: **measured** (run for this page, script in this folder),
**read** (taken from the code on `development` at `22de2c9`), or **estimated**.

## 1. What is wrong today

For a distribution body, one forecast of 36 months is made in two steps (read,
`utils/hydranet_inference.py`, `predict` and `generate_posterior_samples`):

```
for each pass d (there are n_posterior_samples of them):
    draw a new dropout mask and hold it for the whole pass
    read the history, month by month                      # about 440 network runs
    for month 1 .. 36:
        numbers[month] = network(input, state)            # the numbers of the distribution
        y = one draw from numbers[month], put through the gate
        input for the next month = log1p(y)               # y is fed back ...
    # ... and y is thrown away. Only numbers[1..36] are kept.
    for month 1 .. 36:
        delivered[d, 1..K, month] = K NEW draws from numbers[month], put through the gate
```

So the months of one delivered draw never belonged to one trajectory. The value that the next
month was forecast from is not the value that was delivered. ADR-059 says of the delivered draws
that "each sample is a real joint draw over the trajectory". For a distribution body that is not
true today.

Three more faults sit on the same lines:

- **Seeds (#728).** The feedback draws of pass d are seeded with `torch_seed + d`. Models whose
  seed differs by 1 therefore share all but one of their streams. The dropout mask is drawn from
  torch's global generator and has no seed of its own.
- **Whole numbers (#730).** The delivered draws are stored as float32 `log1p` and converted back
  with `expm1`. A drawn 25 is delivered as 24.999998.
- **The size limit (ADR-082)** and the check for values that are not finite look at the
  delivered values only, after all passes of an origin. A value that was fed back is checked for
  being negative or not finite (since #782), but never against the size limit.

## 2. The design in one paragraph

One trajectory is one draw per month, each month forecast from the draw of the month before. The
value drawn is checked, stored and fed back: one value, used three times. Nothing is drawn a
second time. A pass reads the history once and then gives K trajectories, one after the other,
each starting from a copy of the state the history left behind. A run gives
`n_posterior_samples x n_head_samples` trajectories per origin, as it gives that many delivered
draws today. No new setting.

## 3. Pseudocode

```
def forecast_one_origin(history, origin):
    for d in range(D):                                   # D = n_posterior_samples
        set the dropout mask from stream(seed, origin, d, "dropout")
        state = read the history                          # once per pass, as today
        first = network(history[origin], state)           # the same for all K trajectories
        for k in range(K):                                # K = n_head_samples
            numbers, gate, state_k = first.numbers, first.gate, copy(first.state)
            for month in 1 .. 36:
                g = stream(seed, origin, d, k, month, "draw")
                y = draw(numbers, g) put through the gate(gate, g)      # in deaths, not log1p
                refuse(y)          # negative, not finite, or above the size limit: stop the run
                delivered[month, :, :, :, d*K + k] = y    # the value itself
                kept_numbers[month, d*K + k] = numbers    # for readers of the numbers
                if month < 36:
                    numbers, gate, state_k = network(log1p(y), state_k)
```

What changes against today, line by line:

| Today | Design |
|---|---|
| One feedback draw per pass, thrown away | K feedback draws per pass, each one delivered |
| K delivered draws per month, drawn afterwards | No second draw |
| 36 network runs per pass after the history | 36 x K network runs per pass after the history |
| Delivered values stored as float32 log1p | Delivered values stored as float32 deaths |
| The gate's probability of a pass is copied K times | Each trajectory has its own, from month 2 on |
| Size limit looks after all passes | Size limit looks at every draw before it is fed back |

## 4. Why the K trajectories run one after the other and not as a batch

The plan of the epic expected that several trajectories carried as one batch would cost little.
Measured on the laptop GPU at production size (360 x 720 cells, 32 hidden channels, mixture NB
body, threshold gate; `cost_per_month.py`, output in `cost_output.txt`):

| Trajectories in the batch | Network, per month | Network, per trajectory | Draw on the CPU, per month | GPU memory |
|---|---|---|---|---|
| 1 | 0.071 s | 0.071 s | 0.175 s | 0.95 GiB |
| 2 | 0.174 s | 0.087 s | 0.355 s | 1.89 GiB |
| 4 | 0.423 s | 0.106 s | 0.704 s | 3.77 GiB |
| 8 | does not fit in 8 GiB | | | |

A batch saves nothing here: the network costs more per trajectory, not less, the draw costs the
same, and memory grows by 0.95 GiB per trajectory. Not measured on a pod's GPU, where a batch may
do better.

Running them one after the other also needs less new code. The dropout mask is stored per input
shape (read, `architectures/locked_dropout.py`); with one trajectory at a time the shape never
changes, so the history and all K trajectories of a pass use one mask without any change to that
module's logic. In a batch, each trajectory would silently get its own mask, different from the
one the history was read with.

To solve in the implementation: the saving is in the history, which is read once per pass
instead of once per trajectory. That holds only if the state after the history is copied and not
shared.

## 5. What it costs

Per-month timings are measured (table above; `cost_of_todays_delivery_step.py` for today's
second step: 28.1 s per pass at K = 4). The totals are estimated from them, for a history of
about 440 months, on the laptop GPU, with untrained weights. A pod will give other numbers; the
ratios are what to read.

| | Trajectories per origin | Time per origin | Against today |
|---|---|---|---|
| Today: 4 passes x 4 delivered draws (not trajectories) | 0 | 4.6 min | 1.0 |
| 4 passes x 4 trajectories | 16 | 4.5 min | 1.0 |
| 4 passes x 16 trajectories | 64 | 11.6 min | 2.5 |
| 8 passes x 8 trajectories | 64 | 13.7 min | 3.0 |
| 16 passes x 1 trajectory | 16 | 10.8 min | 2.4 |

Sixteen real trajectories cost about what sixteen delivered draws cost today, because the 36
extra network runs per trajectory replace the second drawing step. A new pass costs about 40 s; a
further trajectory in a pass costs about 9 s.

**Correction of 2026-12-19, measured after the build (story #787).** The estimate above (4.5
minutes against 4.6 for 4 x 4 trajectories) is too kind to the new design by a little, and by
more on a slow GPU. What the build shows:

- The amount of drawing is the same as before: 144 single draws per pass, against 36 single and
  36 four-fold draws. Measured: a single draw 0.20 s, a four-fold draw 0.65 s.
- The network is called 144 times per pass in the forecast months, against 36 before. That is
  108 more calls per pass, and their cost depends on the GPU: 0.07 s per call on this laptop's
  GPU when it is cool, 0.41 s on the same GPU when it throttles (both measured 2026-12-19).
- Whole runs of the same code on this laptop took between 197 s and 345 s depending on the state
  of the GPU, so whole runs of the old and the new code cannot be compared here. A comparison
  quoted earlier in the pull request (231 s against 232 s) was taken on a throttling GPU and is
  withdrawn.
- Estimated from the parts, per origin with a history of 440 months: 4.7 minutes against 4.3 at
  0.07 s per call (9% more). With 64 trajectories (4 x 16): about 12.6 minutes.
- GPU memory peak, measured: 1.15 GiB, against 2.08 GiB for the code before.

Not measured: a pod. A faster GPU makes the 108 extra calls cheaper, so the difference there
should be smaller than on the laptop.

## 6. What the two numbers mean

- `n_posterior_samples` (D): how many dropout masks. Trajectories of different passes come from
  different thinned networks.
- `n_head_samples` (K): how many trajectories per mask. Until now: how many draws per month.

Trajectories of one pass share a mask, so they are less independent than trajectories of
different passes. How much less is not known: nobody has measured how much of the spread between
trajectories comes from the mask. To watch in evaluation; the first forecast made with the new
code can answer it, because both numbers are in the delivered cube (tracked on #786).

A point body (the mean-squared-error body and the ranking bodies) has no distribution. Nothing
changes for it: one pass gives one trajectory of means, as today.

## 7. The other things this settles

**Random streams (#728).** One function gives every stream:
`stream(seed, origin, pass, trajectory, month, purpose)`, with the purposes "dropout", "draw"
and one per diagnostic mode. It is built on numpy's `SeedSequence` with those numbers as its
key, which is made for exactly this: streams with different keys do not overlap, so seed 42 and
seed 43 share nothing. The dropout mask gets a stream of its own instead of the global generator.
One stream per month keeps the property ADR-070 asks for: the draw of month 1 does not depend on
how many months follow.

Changed on purpose and to be said in the release notes: the origin becomes part of the key. Today
every origin of an evaluation uses the same random numbers (accepted earlier for the delivered
draws). With the origin in the key, forecasts from different origins are independent draws.

**Correction of 2026-12-19, found while building (story #787).** The paragraph on random
streams above is not enough as it stands. torch's CPU generator reads only the low 32 bits of a
seed (measured on torch 2.6.0: the seeds 1, 1 + 2^32 and 1 + 2^40 give the same numbers). A
`SeedSequence` key turned into one seed for `manual_seed` therefore names one of 2^32 streams,
and among the 113,100 streams of an experiment (15 models, 13 origins, 16 trajectories, 36
months) about 1.5 pairs would be one and the same stream. A test with 35,520 names found such a
pair. The build instead lets `SeedSequence` give the generator's full state (624 words) and
writes it into the torch generator. torch documents the calls that read and write a generator's
state but not what the state looks like inside, so the code finds the words by looking for those
torch wrote for a known seed, proves the route on a second known seed, and stops if either step
fails.

Two more things the build found that this page did not name:

- The number of forecast months was read in two places (`time_steps` and the length of `steps`).
  Where they disagree, the old code copied month 1 into every month without an error. A pass now
  takes the number from the array it fills.
- About 30 test files pinned the two-step delivery, the old seed formula or a fallback, not
  about ten.

**Whole numbers (#730).** The delivered cube of a distribution body holds deaths, not log1p of
deaths, and is not converted afterwards. A drawn 25 is delivered as 25. float32 holds every whole
number up to 16,777,216 exactly, and above that every float32 is still a whole number. The value
is turned into the cube's number type once, and that one value is delivered and fed back. For the
lognormal bodies the draw is continuous and the same rule holds. Which bodies deliver deaths
directly is stated per body in the vocabulary (ADR-081), next to the existing statement of
whether the output estimates the target.

**The size limit (ADR-082)** looks at every draw before it is fed back, and so at every delivered
value, since they are the same. The run stops at the first value above the limit, with the
origin, pass, trajectory, month and cell in the message. The limit is unchanged.

**Diagnostic modes** that feed back something else on purpose (a real month, a shuffled month,
a spatially correlated gate, a rolled input). Delivered is always the model's own draw of that
month. Fed back is what the mode makes of it. In such a mode the delivered values are not the
trajectory that was fed back, and the run's log says so in one line. No model config uses one.

**The default composition (#748).** The lines that fall back to `'self_zeroed'` and to one head
draw are rewritten anyway; they then read the config's value and refuse a missing one.

**Readers of the distribution's numbers** (the body-mean dump, and the monitoring of #770) get
the numbers of every trajectory. From month 2 on the numbers depend on the trajectory, so there
are D x K sets per month, not D. Their mean over the trajectories of a run is an estimate, not
an exact value; story C1 shows how large its error is.

## 8. How many trajectories the evaluation needs

A made-up world with a known answer (`how_many_trajectories.py`; all its numbers are invented):
1,000 cells in three groups, 13 months, deaths drawn from a lognormal. Three made-up forecasts:
the right one, one that gives a tenth in the 10 largest cells (the fault of #722), and one whose
spread is 0.6 of the right spread. 200 repetitions for each number of trajectories S.

| Measure | S = 4 | S = 16 | S = 64 | S = 256 |
|---|---|---|---|---|
| Forecast total / recorded total, 10 largest cells, right forecast (middle 90%) | 0.66 to 1.58 | 0.65 to 1.44 | 0.64 to 1.40 | 0.68 to 1.47 |
| The same, the "tenth" forecast | 0.07 to 0.16 | 0.07 to 0.15 | 0.07 to 0.14 | 0.07 to 0.15 |
| "Tenth" is told from right by the level | 100% | 100% | 100% | 100% |
| "Too narrow" is told from right by a score of the size alone, all groups | 99 to 100% | 100% | 100% | 100% |
| "Too narrow" is told from right by the rank of the recorded value, next 90 cells | 92% | 100% | 100% | 100% |
| The same, other 900 cells | 48% | 62% | 100% | 100% |

What it shows:

1. The fault this work is about, a level that is a tenth, is seen with 4 trajectories.
2. More trajectories do not make the level in the largest cells more certain. Its width comes
   from the 130 recorded cell-months, which no number of trajectories changes.
3. A wrong spread is seen with 16 trajectories by a score, and in the quiet cells by ranks only
   from 64 on.
4. Two things for story C1, found by the check itself. A score computed on all draws but only on
   the cells where deaths were recorded preferred the too-narrow forecast (the right forecast won
   in 0% to 25% of repetitions in the middle group): choosing cells by the outcome breaks the
   score. And "the recorded value is above every draw" stops working when S is large against the
   number of cell-months (10 largest cells, S = 256: 38%). Both are solved in the evaluation, not
   here.

## 9. The decision

How many passes and how many trajectories per pass for the experiment and for production.

Recommendation: 4 passes x 4 trajectories, the numbers every FAO model already sets. It gives 16
trajectories per origin at about today's cost, and the made-up check says 16 is enough for the
level and for the spread by score. For the experiment of part C, one arm can be run once with 64
(4 x 16, about 2.5 times the forecast time) to see whether any conclusion moves.

Not known and not decided here: whether 4 masks are enough (section 6).

**Decided by the owner, 2026-12-19:** 16 trajectories for now (4 passes x 4 trajectories), as
recommended. The owner expects to go higher later. The number is never fixed in the package: it
is the product of the two config settings `n_posterior_samples` and `n_head_samples`, each set in
a model's `config_hyperparameters.py`, and neither has an upper limit. Story #787 builds this.

## 10. Records that change when this is built (story #787)

- ADR-059: its sentence about a joint draw becomes true for distribution bodies; say since when.
- ADR-067: S = D x K stays; K means trajectories per pass.
- ADR-069: the gate is applied once, at the draw.
- ADR-070: the fed-back draw is the delivered draw; one stream per month.
- ADR-073: a draw under another emitted distribution is fed back and delivered alike.
- ADR-081: the vocabulary states which bodies deliver deaths directly.
- ADR-082: the limit looks at every draw before it is fed back.
- Contract documents: HydraNetInference, InferenceOrchestrator, DistributionFamily, FeatureScaler,
  LockedDropout, HydraNetConfig (the text of `n_head_samples`), and the two of the manager.

## 11. How the build is checked (story #787)

- With hand-set distributions and at least two passes and two trajectories: for months 1 to 35
  the input of the next month equals log1p of the delivered value in every cell, exactly. Month
  36 is never fed back.
- A required number of non-zero values, so that the test cannot pass on a cube of zeros.
- No stream of one seed equals any stream of another seed, over seeds 42 to 46, all passes,
  trajectories and months.
- Two trajectories of one pass used the same dropout mask as the history; two passes did not.
- The size limit stops the run on a fed-back value, and the message names the month and cell.
- Every delivered value of a count body is a whole number, and a drawn 25 is delivered as 25.
- About ten test files pin today's two-step delivery or today's seed formula. Each is named in
  the commit that changes it.

## 12. What this page does not show

- Costs on a pod. All timings are from one laptop GPU with untrained weights.
- That delivered trajectories change any score. They change what a 12-month total or an
  escalation computed within one draw means; step-by-step scores of single months should be
  close to today's, and the release checks (story #788) compare them.
