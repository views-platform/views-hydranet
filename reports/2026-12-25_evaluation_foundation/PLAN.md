# Plan: a foundation for evaluation, then a verdict on the scaling

Draft 1, 2026-12-25. For Simon's approval. Nothing below has started.

## The two questions

1. **Which measures can we trust, and what do they say about the forecasts?**
2. **Is the scaling worth continuing, or is it a dead end?**

Question 1 comes first. Question 2 is answered only with measures that passed question 1.

## Why the sessions contradict each other

"Calibrated" has been used for different things. Ratio of expected to recorded cells with any deaths,
validation run, median of 13 start months (Checked 2026-12-25, `../2026-12-24_scaling_plan/run_B/`):

| type | the network's own chance of deaths, months 1 / 18 / 36 | the delivered forecast, after the 0.20 threshold |
|---|---|---|
| sb | 1.48 / 1.34 / 1.14 | 0.70 / 0.65 / 0.54 |
| ns | 0.85 / 0.67 / 0.83 | 0.32 / 0.19 / 0.25 |
| os | 1.80 / 1.30 / 1.20 | 0.39 / 0.22 / 0.21 |

The same model expects too many cells before the threshold (sb, os) and far too few after it. A
sentence about "the forecast" that does not say which one is meant can be right and wrong at once.
On top of that, one of the calibration measures was broken (`../2026-12-24_scaling_plan/ruler_exam/`).

## Rules for the whole plan

- Laptop only, on forecasts that already exist. No training, no pods, no money before stop 3.
- No edits in other repos. Their sessions get the page and are asked to quote it.
- Every number names: what is measured (network chance, delivered forecast, or a named variant), type,
  month, level, test period. Types, months and levels are never averaged together.
- No new measure is invented. Candidates are those already in use or in the evaluation document.
- Every threshold for a verdict is written down before the numbers it judges are computed.
- Three stops. At each one Simon decides, and nothing continues without a yes.

---

## Part 1. Examine the measures

**What exists.** The October set of eleven synthetic forecasts (`../2026-10-27_metric_redteam/`). Its
"perfect" forecast is the recorded deaths themselves. It holds no chances, so that exam could not show
that a calibration measure punishes a forecast whose chances are right. That is the gap found today.

**What is added.** Reality drawn from a known forecast, so the right chances are known. Then the same
forecast with one error at a time, each in a weak and a strong version:

| error | weak | strong |
|---|---|---|
| fires too rarely / too often | x 0.8 / x 1.25 | x 0.5 / x 2 |
| sizes too small / too large | x 0.67 / x 1.5 | x 0.33 / x 3 |
| right numbers, wrong places | moved 1 cell | moved 3 cells |
| right total, order of cells shuffled | 10% of cells | 50% |
| too many cells in quiet places, too few in active ones | mild | strong |
| no deaths anywhere | | one version |

The "known forecast" is built twice, from two different sources (the scaled model, and each cell's own
last 36 months), so that a measure does not pass by suiting one of them.

**The known ranking.** Only what construction guarantees: right beats weak error, weak beats strong
error of the same kind. No ranking between different kinds of error is claimed. This avoids the
missing ranking recorded in the evaluation document, section 9.3.

**Measures examined:**

- AP, with cells ranked by the chance of reaching the level
- CRPS from each level up
- expected against recorded number of cells, by level, and split by recent deaths in the cell
- place of the recorded size in the forecast's size distribution, in cells with deaths
- MCB computed from exact chances instead of 16 draws
- the resolution curve
- the four in the FAO specification: CRPS, Brier, the 99th percentile score, total ratio (MCR)

Each for sb, ns, os; months 1, 6, 12, 18, 24, 36; any deaths and the 50th, 80th, 95th percentile;
16 draws, 128 draws and exact chances.

**Pass rule (my proposal, for Simon to accept or change).** Reality is drawn 200 times. A measure
passes for one error, type, month and level if the right forecast wins in at least 95% of the draws
against the strong error. The weak errors tell how small an error it can see. A measure that fails for
a rare level is not used at that level. A measure that never notices some error keeps that written
next to its name.

A measure may be a diagnostic without being allowed to pick a winner. Those looking only at cells with
deaths (size place, resolution curve) can never pick a winner, whatever they score here (evaluation
document, section 8.3).

**Output:** one table, measure by error, saying sees it / sees only strong / blind.

### Stop 1. Simon sees that table and settles the measures. The list is then closed.

If no set of measures covers "how often", "how large" and "where" for a type and level, we say that we
cannot judge that type at that level with 13 overlapping start months, and it stays out of any verdict.

---

## Part 2. One page with the numbers

**Contents:** the settled measures, one line on what each cannot see, and the values for sb, ns, os at
months 1, 18 and 36 for: the network's own chance, the delivered forecast, each cell's last 36 months,
the 12-month mean. Both test periods beside each other.

**Also:** a list of statements about calibration made by this session, the FAO session and the models
session that people still rely on. Each gets: what it was about, and still holds / wrong / cannot tell.
Includes ADR-073's "the gate is calibrated" (issue #426 already questions it).

**Scope of the numbers:** one model configuration, 300 lessons. The eight FAO models are listed as "not
measured here" unless their saved draws can be scored with the settled measures on the laptop.

### Stop 2. Simon reads the page. On his yes it goes to the other two sessions.

---

## Part 3. Is the scaling fruitful?

**What scaling cannot do (algebra, no test needed).** One scaling per type and month never changes the
order of cells by the network's chance of any deaths. It can make the numbers honest. It cannot make
the model find places it does not already find. AP gains came from dropping the threshold for any
deaths, and today's results agree.

**The comparison.** Four forecasts, for each of the six parts (chance and size, for sb, ns, os):

| | forecast | what it shows |
|---|---|---|
| 1 | delivered | where we are |
| 2 | threshold dropped, nothing fitted | what is free |
| 3 | scaling fitted on the other period | what we would really get |
| 4 | scaling fitted on the same period | the best this scaling could ever do (it has seen the answers) |

Done in both directions: fitted on calibration and tried on validation, and the reverse. The reverse
direction uses later data to correct earlier forecasts. It is not a real forecast; it only asks whether
the needed correction stays the same over time.

**Verdict per part, fixed now:**

| finding | verdict |
|---|---|
| 4 is not clearly better than 2 | **Dead end: not needed.** Drop the threshold and stop. |
| 4 is clearly better than 2, but 3 is not | **Dead end in this form.** The needed correction changes over time. |
| 3 is clearly better than 2, in both directions | **Fruitful.** Go to stop 3. |
| anything else | **Cannot tell** with these data. Counted as not fruitful for now. |

"Clearly better" is set in numbers after part 1 and before this comparison is run, from the noise the
exam measured. First a simulation: scalings that are truly stable, and truly changing, are planted in
synthetic data. If the comparison cannot tell them apart with 13 overlapping start months, that is
reported and no verdict is given.

**A second question, for any part that is fruitful:** does the scaled forecast beat each cell's own
last 36 months and the 12-month mean? If not, scaling gives honest numbers on a forecast that a simple
reference still beats, and Simon should see that before spending more.

**What this cannot prove.** Validation has been read. So part 3 can stop the work, or justify a proper
test. It cannot be the proper test. It also concerns one model: issue #426 found that the sb chance
needed a different correction for two seeds of one model (Read, October, another body), so the
correction probably has to be fitted per model.

### Stop 3. Simon gets one of: stop / drop the threshold only / pay for a proper test.

---

## Part 4. Only after a yes at stop 3

A proper test needs a period not used so far, and more than one model. Options to be costed then:

- **An earlier period** (months 409-456, trained up to 408): all 36 months can be tested. Needs pods.
- **The newest months** (after 552): the real use, but less than a year of outcomes exists, so months
  12 to 36 cannot be tested. Needs pods.

The same frozen measures and the same verdict table are used. If the threshold should go, that is also
decided here. Dropping it in the finished forecast is what was tested. Dropping it inside the model
changes what is fed back each month, and is a separate experiment.

---

## What I expect (Estimated, written down so it can be wrong)

- Dropping the threshold gives a large part of the gain, for free.
- Scaling the chance of deaths carries over between periods, for all three types.
- Scaling the sizes does not carry over for sb. For ns and os I don't know.
- At the 95th percentile, no measure can give a verdict for os, and perhaps for none of the types.

## Bookkeeping

- Epic #847 and its stories #851-#854 describe the old two-step design. On approval: a new epic for this
  plan, and the old ones closed with a pointer to it. PR #859 stays on hold until stop 3.
- Code: scripts in this folder, tests first, reviews at low or medium. The exam extends the October
  forecasts and today's `ruler_exam/exam.py`; no package code.
- Findings go into the evaluation document when they arrive. Part 1 is also material for the paper
  (evaluation document, section 9).

## When this plan has failed

- A measure is used for a verdict without having passed part 1.
- A verdict threshold is changed after its numbers were seen.
- A fourth part, a new measure or a new scaling design is added without a stop.
- Any session says "calibrated" without naming what was counted.
