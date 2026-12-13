# 07 — Experiment log (append-only)

**Serves:** the record half — every run against the ranking body, its outcome, and its verdict
against the falsifiers that were pre-committed before it ran.

⛔ **Negatives are first-class here.** This log is a Popperian record and a meta-evaluation corpus,
not a highlight reel. Every entry links its pre-registration and states the verdict **against the
pre-registered falsifiers**. Nothing is softened or omitted. A falsified entry gets the fuller
postmortem, linked, at the same prominence as a win.

---

## Status: **NO ENTRIES YET**

⚠️ Stated as a fact rather than left ambiguous. **Nothing has been run against the ranking body.**
The dossier was opened 2026-11-10. `04_roadmap` phase 1 — the loss and its numerics — was built and
gated the same day (`04` phase 1, *Phase 1 is DONE*), but **no gradient step has been taken with it
and no arm exists**, so there is nothing here to log: a loss with 20 green tests is not an
experiment. The first entry will be phase 3's patch→global ordering probe.

⛔ This line exists because the precedent is bad: `reports/2026-11-04_delivered_gate_lookup/`
is fully pre-registered with a measured baseline and its log reads *"No entries yet"* — and a reader
cannot tell from that whether the experiment ran and failed or never ran at all. Here it is said
plainly: **it never ran.**

---

## Entry format

Newest at the bottom. ⛔ Never edit a past entry except to add a cross-link.

```markdown
## E-N · <date> · <what was run> · <⭐ CONFIRMS | ⛔ FALSIFIED | ⚠️ INCONCLUSIVE | VOID>

**Pre-registration:** <link + section refs>. Committed before the script existed.
**The one variable:** <what changed from the control, and nothing else>
**Driver / artifacts:** <script · artifact timestamp · results path · runtime and device>
**Read-out:** <the fast probe> → <the full table, estimator named on every line>
**Verdict against the pre-registered falsifiers:** <which fired / none> ⇒ <verdict>
**Decision:** <the next step, citing the pre-committed rule that selects it>
**⛔ What this does NOT establish**, stated here rather than left to be discovered:
```

**Status vocabulary:** `planned` · `running` · `⭐ CONFIRMS` · `⛔ FALSIFIED` ·
`⚠️ INCONCLUSIVE` · `VOID` (a pre-registered potency control failed ⇒ the instrument is refused,
and the arm is neither credited nor blamed).

⭐ **The `VOID` distinction is load-bearing** and was earned in #579: the `soft_gate` row was
correctly declared void by its own potency control rather than reported as a loss for B. Scoring
either way would credit the base rate to an instrument demonstrated not to work. Predictions voided
this way take a `V-` id in `reports/PREDICTION_LEDGER.md` and count in **neither** tally.

**Process failures get their own entry**, with the same prominence:
`## ⛔⛔ POSTMORTEM · <date> · A PROCESS FAILURE — <what was bypassed>`. No experiment need have run.
The log's value depends on it being honest about process.

---

## Linkage rule

Every entry links **both** directions: to the pre-registration it tests, and from that
pre-registration's decision rules back to here. ⚠️ `/rnd-dossier status` reports a log-integrity
failure for any pre-registration without a logged outcome, any outcome lacking a pre-registration
link, and any success-only drift.

⛔ **No entry may be written for a run whose criterion was declared after the run.** The correct
record in that case is a process-failure entry naming the omission — not a verdict.

---

## ⛔⛔ POSTMORTEM · 2026-12-02 · A PROCESS FAILURE: the occurrence step was removed from the ranking pair without the owner

**What was bypassed:** the owner's design decision.
- On 2026-11-11 a views-hydranet session derived the first ranking arm from the gated `calm_lander`. views-hydranet refused a gate composition on a point body (`config_initializer.py`, the `self_zeroed`-only rule since ADR-069).
- The session removed the gate from the forecast and recorded that as a change "forced" by the code, in one table row of views-platform/views-models#723.
- It never put the decision to the owner. The matched counters were then built the same way.
- So the ten `*_counter` / `*_ranker` models forecast with the body alone. The gate is trained but never composed. This is not the owner's occurrence → rank → magnitude design.

**How it was found:** the owner asked on 2026-12-02 whether the full forecast equals the body for the pair. It does.

**State:**
- The limit is filed as views-platform/views-hydranet#679 (not fixed now, by owner decision).
- The config comments were corrected in views-platform/views-models#776.
- The draft pre-registration (`reports/2026-12-02_ranking_pair_prereg/PREREG.md` §3) states it.

**Rule taken from it:** a refusal by this package that blocks the owner's design is brought to the owner as a decision. It is never worked around and recorded as "forced".

---

## Machinery runs · 2026-12-02 → 2026-12-03 · smoke runs 1–3 (not experiment outcomes)

These three runs had **no pre-registered criterion**. They tested whether the pair trains and what the training dynamics are. Per the rule above, they carry **no verdict**. The facts are recorded on views-platform/views-models#729 (comment 7381966552), with a copy at `pod_deliverables/2026-12-03_ranking_smoke3/SMOKE_RUNS_1-3_LOG.md`. What they changed, all CHECKED from the trajectory CSVs:

1. **Run 1 (300 lessons, both arms, 0.1.11): the weighted balance 0.5 × body / gate is 0.26 for the counter and 456 for the ranker.** Every lesson was clipped. The two arms train their shared trunk under opposite balances. The ranker's stored forecast is 37–44% +inf, because expm1 overflows on a listwise score.
2. **Run 2 (ranker, 30 lessons, 0.1.12, `loss_normalization: 'initial'`, 10 dry lessons): the shared-trunk body/gate gradient-norm ratio is 0.43 → 0.74 → 1.18** (medians of lessons 0–9, 10–19, 20–29). The balance is within a factor of about 2 of even.
3. **Run 3 (ranker, 30 lessons, 0.1.13, `trajectory_fixed_windows: 6`): the fixed-window body loss falls in every lesson for sb (283 → 175, −38%) and os (22.4 → 17.2, −23%), and in 24 of 29 for ns (20.6 → 13.1, −37%).** The ranker fits. These are training windows, so this is not generalisation.

**⛔ What these do NOT establish:**
- Any ranking skill.
- Any counter-vs-ranker difference.
- The floor of the listwise loss.
- Whether loss normalisation is the right balance fix for the real run. That is still the owner's choice.

---

## Machinery runs · 2026-12-03 → 2026-12-04 · smoke runs 4–6 (not experiment outcomes)

These runs had **no pre-registered criterion**, like runs 1–3, so they carry **no verdict**. The facts are on views-platform/views-models#729. What each one changed:

4. **Run 4 (ranker, 30 lessons, 0.1.14, `body: listwise_loggain_softplus_point`).** In this body, rating level r is weighted r, not 2^r − 1.
   - The fixed-window body loss fell in every one of the 29 steps, for all three violence types.
   - The swings in the window loss were smaller than in the deaths-weighted runs: about 3,500–13,000, against 15,000–200,000.
   - Simon chose this weighting for the real run (prereg §2, 2026-12-04).
5. **Run 5 (count model, seed 42, 30 lessons, 0.1.14, normalisation `'initial'`/10).** The question was whether normalisation also keeps the count model's body/gate balance near even.
   - It does.
   - ⚠️ **A correction found with it:** the earlier comparison set the count model's run-1 balance of 0.26 against the ranker's 42–60. But the 0.26 is from late lessons (100–300). Over the same first 30 lessons, the count model's balance is 4.8, falling to 2.0. So without normalisation the ranker is about 9–27 times heavier, not about 200.
   - Simon put normalisation on both arms (prereg §2).
6. **Run 6 (`calm_counter` then `calm_ranker`, each 300 lessons, 0.1.14, smoke branch @ b0cdea93).** Both trained to the end. Its ranker forecast carried the problem fixed in 0.1.15: a ranker's forecast is now its raw score, not `expm1` of it, which overflowed to +inf (run 1). Run 6's data pull was lost with the pod. Its run log records:
   - 64,818 cells;
   - 384 months (1990-01 to 2021-12);
   - 24,890,112 rows.

**What these do NOT establish:** any ranking skill, or any difference between the count model and the ranker.

---

## E-1 · 2026-12-05 · ranking pair, step-1 Harrell's C, 9 of 10 models · EXPLORATORY — READ, NOT DECIDED

⚠️ **Status word.** The pre-registration has **no verdict rule**: "No single number decides it" (Simon). So none of CONFIRMS, FALSIFIED or INCONCLUSIVE applies. The entry records the reading.

**Pre-registration:** `reports/2026-12-02_ranking_pair_prereg/PREREG.md`.
- Frozen 2026-12-04 with Simon's "yes", in commit 8f883813.
- Script hashes are recorded in commit c738335, before any result existed.

**The one variable:** `body`, plus the ranker's `loss_reg_y_max`, which the count body cannot read.
- Count model: `mse_softplus_point`.
- Ranker: `listwise_loggain_softplus_point`.
- Both arms use normalisation `'initial'`/10, views-hydranet 0.1.16 and 300 lessons.
- The seeds are paired, 42–46.
- Known defect, stated before the run: there is no gate in either forecast (views-hydranet#679, prereg §3).

**Driver / artifacts:**
- views-models `development` @ 6946609d.
- Deliveries in `pod_deliverables/ranking_realrun_729/`.
- Scored with the frozen `harrell_c_step1.py` and `compare_arms.py`.
- Results in `reports/2026-12-02_ranking_pair_prereg/results_2026-12-05/` (`TABLE.txt`; commit df18e66).
- Checks made before scoring, listed in that folder's README:
  - sha256 of every file;
  - body and seeds per sidecar;
  - 300/300 lessons;
  - no non-finite values;
  - identical truth in all nine.

**Failed seed:** ranker seed 43 (`keen_ranker`) stopped at lesson 119/300 because the RunPod balance ran out. It was not rerun, per the prereg (Simon: "Let's go ahead. If it's inconclusive we'll talk.").

**Read-out:**
- Harrell's C among cells with y > 0.
- Step 1, months 457–469: C per month, then the mean over the 13 months.
- Mean of 16 MC draws per cell.
- Mean ± SD over seeds, 5 count models and 4 rankers.

| target | count gate | count body | ranker gate | ranker body | ranker body − count body | 95% Welch | per-seed differences (42, 44, 45, 46) |
|---|---|---|---|---|---|---|---|
| sb | 0.682 | 0.687 ± 0.003 | 0.680 | 0.687 ± 0.003 | +0.0005 | −0.005 to +0.006 | −0.005, +0.005, −0.005, +0.004 |
| ns | 0.661 | 0.673 ± 0.005 | 0.666 | 0.681 ± 0.004 | +0.0086 | +0.001 to +0.016 | +0.007, +0.008, +0.005, +0.010 |
| os | 0.594 | 0.598 ± 0.005 | 0.598 | 0.597 ± 0.002 | −0.0009 | −0.007 to +0.005 | −0.004, +0.004, −0.002, −0.008 |

**Reading against the pre-registered reference points (not a verdict):**
- **Against the 0.05 margin:** every difference is at least 5 times smaller. sb and os show no difference.
- **ns:** the ranker is ahead by about 0.009, in 4 of 4 seed pairs. That is real in sign but small next to 0.05.
- **Against the gate baseline:** both bodies sit slightly above their own gates on sb and ns. On os, body and gate are level.

**Decision:** the question was not "which model wins", but whether to keep building on the ranker (Simon, 2026-12-05). C alone could not answer it. Simon asked for the post-hoc battery below. The decision on what to build next is **open, and it is Simon's**.

**⛔ What this does NOT establish:**
- Anything beyond step 1.
- Anything about the gate-composed design: the gate was not in the forecast.
- Anything about the deaths-weighted ranking body (`listwise_softplus_point`), which was not run.
- What C means here: it is mostly about small events. In 64% (sb), 74% (ns) and 84% (os) of its pairs, the smaller cell has 1 or 2 deaths (evaluation report §9e X1). A null on C is a null on ordering small events.

---

## E-1 post-hoc · 2026-12-05 · the battery Simon asked for after E-1 · NOT PRE-REGISTERED, NO VERDICT

⛔ Recorded under the linkage rule as **post-hoc**. None of it was declared before the run, so none of it is a verdict. About 20 measures × 3 targets were computed. A difference counts as consistent only when all 4 seed pairs agree in sign.

**Where it lives:**
- Scripts and outputs: `reports/2026-12-02_ranking_pair_prereg/posthoc/`, with the summary in `FINDINGS.md`.
- Commits: 6e8ec0f, 6be6d32, aad8b3f, 728c8b1.
- What it taught about evaluating: `reports/2026-09-30_evaluation_learning_report.md` §9e (commit 613eafc).

**What it found, in short** (body columns, ranker vs count model):

| Question | Result |
|---|---|
| Finding where deaths occur (chance-corrected AP, all cells) | **ranker better, 4/4, every target** (+0.011 to +0.027). The count body is worse than its own gate; the ranker body is level with its gate. |
| Onset (no deaths in the past 12 months) | ranker +0.005 to +0.011, 4/4, but every model is weak |
| Seed-to-seed reproducibility of the map (Spearman, all cells) | **ranker 0.79 vs count model 0.12–0.31**, the largest difference anywhere |
| AP at the 50/80/95th percentile of non-zero events | ranker ahead at 9 of 9 points over all cells (+0.002 to +0.021), but 4/4 only at 3 of them |
| Resolution: share of event pairs ordered correctly, by the gap in true deaths | **same pace for both.** About 3 in 4 right at roughly 8–10× the deaths. ns: ranker +0.01, 4/4. |
| …against the 12-month mean of past deaths | **the 12-month mean orders the pairs as well as both models** (sb) or better (ns, os) |
| Largest events (AP at 100+ deaths) | last month's deaths beats both models |
| Isotonic DSC on the deaths scale | sb favours the count model (0.47 vs 0.44, 4/4) |
| Spatial pattern (FSS, frequency-matched) | ranker slightly better on sb and os |
| Country-months (maximum over cells) | same country order: Spearman 0.95–0.97, C within ±0.003 |

**What it suggests, for Simon's decision (post-hoc, so it suggests and does not establish):**
- The ranking loss changed **where** the model puts conflict and **how reproducible** its map is.
- It did not change **how finely it orders sizes**.
- Neither body orders sizes better than the 12-month mean of past deaths. That points to a limit in what the inputs carry, more than in the loss.

**⛔ What this does NOT establish:**
- It is post-hoc, with many measures.
- It covers one 13-month window and step 1 only.
- There are 4 seed pairs.
- Most of these measures have not passed metriclab's validity tests.
- It does not show that the ranker is a better forecast.

---

## Status note · 2026-12-05

The "Status: NO ENTRIES YET" section near the top was true when written (2026-11-10). It is **out of date since 2026-12-05**: E-1 above is the first experiment entry. The section is left as written, because this log is append-only.

---

## Open after E-1 · 2026-12-05 · candidates and the next comparison (planned, nothing run)

- **Literature candidates** for the next ranking loss are recorded in `01_literature.md` §7, with the caveat that the limit may be in the inputs rather than the loss.
- **Proposed by Simon, 2026-12-05:** a third arm, the **distributional (NB) body**, 5 seeds. It would be collapsed to its mean and compared with the count model and the ranker on the same step-1 battery. The question is whether the distributional head is better, worse or the same at ordering.
- Status: **planned**. It needs:
  - matched configs from views-models;
  - pods (money, so Simon's decision);
  - a pre-registration before it runs.

---

## E-2 · 2026-12-07 · NB arm, step-1 Harrell's C plus four declared secondary measures, 5 of 5 models · EXPLORATORY (soft freeze) — READ, NOT DECIDED

⚠️ **Status word.** As in E-1, the pre-registration has no verdict rule, so none of CONFIRMS, FALSIFIED or INCONCLUSIVE applies. It is an exploratory plan, frozen "the same way as soft ice is frozen" (Simon, 2026-12-06): it chooses a road and is not reported anywhere. Reporting it would need a rerun under a strict prereg.

**Pre-registration:** `reports/2026-12-06_nb_arm_prereg/PREREG.md`, frozen 2026-12-06 (commit e2fbde9). Readout option B (commit 5c8b3c7). Changes after freezing: none.

**The one variable:** the body is the NB distribution (`nll_softplus_nb`), scored on its exact mean (the 16-pass average of the NB mean from the body-mean dump, views-hydranet#688). Three config lines differ from E-1's count models, all forced by the NB body: `forecast_composition: 'soft_gate'` (ADR-069), `rollout_feedback: 'sample'` (ADR-070), and `dump_body_mean: True` (experimental, views-hydranet#690). The E-1 count models and rankers were reused, not retrained.

**Driver / artifacts:**
- views-models `feat/729-nb-arm` @ 46ea0e7d, views-hydranet 0.1.17. Seeds 42–46 (calm, keen, mellow, nimble, quiet).
- Pods: RTX PRO 4500, 2026-12-07 00:20Z → 06:14Z. Wall time per model 4.6–5.8 h (Read from the pod logs). Cost about $19 in total at $0.75/h (Estimated from those hours).
- Deliveries: `pod_deliverables/2026-12-06_nb_realrun/`.
- Scorer: `reports/2026-12-06_nb_arm_prereg/scoring/nb_arm.py` (sha256 f9cfa7ed…). It reuses the E-1 scripts unchanged (`harrell_c_step1.py`, `posthoc/deep_battery.py`, `resolution_curves.py`, `ap_percentiles.py`).
- Results: `reports/2026-12-06_nb_arm_prereg/scoring/results_2026-12-07/`.
- Checks before scoring, all passed: the dump has 16 passes and finite values for every model; the truth is identical to E-1's; the dumped gate equals the delivered gate mean (max difference < 1e-5); E-1's 54 C values were reproduced exactly by the new scorer (max difference 0.0).

**Primary read-out:** Harrell's C among cells with y > 0, step 1, months 457–469, C per month then the mean over 13 months; mean ± SD over seeds. Differences are paired by seed (NB minus other, same seed).

| target | NB gate | NB body | count body | ranker body | NB − count, per seed (42–46) | NB − ranker, per seed (42, 44, 45, 46) |
|---|---|---|---|---|---|---|
| sb | 0.680 | 0.684 ± 0.004 | 0.687 | 0.687 | −0.001, +0.002, −0.009, −0.005, −0.000 (mean −0.003) | +0.003, −0.014, +0.000, −0.005 (mean −0.004) |
| ns | 0.662 | 0.672 ± 0.008 | 0.673 | 0.681 | +0.005, −0.008, −0.004, +0.002, −0.001 (mean −0.001) | −0.002, −0.012, −0.003, −0.011 (mean −0.007) |
| os | 0.595 | 0.595 ± 0.003 | 0.598 | 0.597 | −0.004, +0.001, −0.003, +0.002, −0.008 (mean −0.002) | +0.001, −0.007, +0.004, +0.000 (mean −0.001) |

NB vs count: no consistent difference. NB vs ranker: ns is negative in 4/4 seeds, about −0.007; sb and os mixed.

**Declared secondary measures** (body columns; mean over months, then over seeds; consistent = every seed pair agrees in sign):

| Measure | Result |
|---|---|
| (1) Finding where deaths occur: chance-corrected AP for y ≥ 1, all cells | **NB worse than both, every seed, every target.** sb 0.609 vs count 0.664 / ranker 0.674; ns 0.496 vs 0.528 / 0.545; os 0.122 vs 0.237 / 0.270. On os NB is below the 12-month-mean reference (0.145). |
| (2) Seed-to-seed stability: Spearman between two seeds' maps, all cells | NB 0.74 / 0.74 / 0.65 (sb/ns/os), ranker 0.79 / 0.79 / 0.79, count 0.30 / 0.12 / 0.24. One value per arm, so no sign test. |
| (3) Resolution: share of y > 0 pairs ordered correctly, by true gap in log2 deaths | NB vs count: no consistent difference. NB vs ranker: ns worse 4/4 for gaps 0–3 log2, by about 0.01; otherwise mixed. |
| (4) AP at the 50/80/95th percentile of non-zero events, all cells | NB worse at 50th and 80th on every target vs both (all seeds, except ns 80th vs count, 4/5). 95th: os worse vs both (all seeds); sb worse vs ranker 4/4 and vs count 4/5; ns better 4/5 vs count and 3/4 vs ranker, not consistent. Among y > 0 cells the gaps shrink; vs ranker NB stays consistently worse except ns 95th. |

**Reading (not a verdict):** the NB body is worse than both other bodies at finding **where** conflict happens. It is the same as the count body and slightly worse than the ranker at ordering **sizes**. Its map is far more seed-stable than the count body's, close to the ranker's. For Simon's question ("should we continue building on the ranker?"), it gives no reason to switch to the NB body.

**Decision:** Simon's. As read on 2026-12-07: keep building on the ranker.

**⛔ What this does NOT establish:**
- Anything about the NB model's spread (calibration, CRPS): no draws were scored.
- Anything beyond step 1. The NB draws put a large mass at zero (views-hydranet#691), which matters for feedback beyond step 1.
- Why NB loses on occurrence. Not checked. One untested possibility: the scored NB mean is the body alone, without the gate multiplied in (the prereg's choice).
- Anything about the gate-composed design (#679).
- It is exploratory: one 13-month window, 5 NB seeds against 5 count and 4 ranker seeds, and the secondary measures are many numbers.

---

## E-3 · 2026-12-07 · ranker vs count body at steps 1, 18, 36 (E-1 models, delivered forecasts) · EXPLORATORY (soft freeze) — READ, NOT DECIDED

**Pre-registration:** `reports/2026-12-07_ranker_horizon_prereg/PREREG.md`, frozen 2026-12-07 (commit 7890596). One change before any result: check 2 extended to 76 cells missing from the history file (recorded in the file).

**Driver / artifacts:** `reports/2026-12-07_ranker_horizon_prereg/scoring/horizon.py` (commit b40d03f, before any result) → `scoring/results_2026-12-07/`. Local CPU, about 1.5 h. All five checks passed: step-1 parquet values equal E-1's scored values (max difference 0.0, 9 models); truth equal to E-1's and to a complete pull; months line up; no non-finite values; step-1 C reproduces E-1 exactly (max difference 0.0).

**Read-out** (body; mean over 13 months, then over seeds; ranker − count paired by seed 42/44/45/46; "4/4" = every pair same sign):

| measure | target | step 1 | step 18 | step 36 |
|---|---|---|---|---|
| C, y > 0 (count / ranker) | sb | 0.687 / 0.687 | 0.637 / 0.531 (0/4 ranker ahead) | 0.561 / 0.504 (0/4) |
| | ns | 0.673 / 0.681 (4/4) | 0.600 / 0.526 (0/4) | 0.567 / 0.514 (0/4) |
| | os | 0.598 / 0.597 | 0.562 / 0.538 (0/4) | 0.510 / 0.518 (3/4) |
| occurrence AP*(y ≥ 1), all cells | sb | 0.664 / 0.674 (4/4) | 0.428 / 0.109 (0/4) | 0.274 / 0.031 (0/4) |
| | ns | 0.528 / 0.545 (3/4) | 0.288 / 0.023 (0/4) | 0.281 / 0.005 (0/4) |
| | os | 0.237 / 0.269 (4/4) | 0.098 / 0.023 (0/4) | 0.065 / 0.008 (0/4) |
| seed stability (Spearman) | sb | 0.31 / 0.79 | 0.26 / 0.72 | 0.26 / 0.53 |
| | ns | 0.12 / 0.79 | 0.06 / 0.64 | 0.06 / 0.50 |
| | os | 0.24 / 0.79 | 0.20 / 0.68 | 0.20 / 0.45 |

AP at the 50/80/95th percentiles and resolution follow the same pattern: ranker ahead or level at step 1, behind in 0/4 seed pairs at steps 18 and 36 on almost every point. References at the origin: the 12-month mean is level with or above the count body at steps 18 and 36.

**Why, partly checked:** both forecasts explode over the horizon (seed 42, sb, first origin: count body max 2.6 million per cell at step 36; ranker mean 72 million per cell). The ranker explodes far more. Hypothesis, not checked: the ranker's output is a ranking score, not a death count, but the rollout feeds it back as if it were deaths. Tracked as views-hydranet#692.

**Reading (not a verdict):** the ranker's step-1 advantage does not survive the rollout as built. This is most likely a defect in how a ranking body is rolled out, not evidence about ranking itself.

**Decision:** Simon's.

**⛔ What this does NOT establish:** that ranking fails beyond step 1 (the rollout feedback is the likely cause, #692); anything about the gate (#679); any step other than 1, 18, 36.

---

## E-3 post-hoc · 2026-12-11 · NB model over the horizon (steps 1, 18, 36) · NOT PRE-REGISTERED, NO VERDICT

Simon asked: "how much does the NB fall off as we go through the horizon?" Scored with the E-3 scorer (`horizon.score`, split from `horizon.main` after E-3) by `reports/2026-12-07_ranker_horizon_prereg/scoring/nb_horizon.py` → `scoring/results_nb_2026-12-11/`. NB columns from the body-mean dump, all 36 steps: `nb_body` (mu), `nb_gate`, `nb_model` (gate × mu). Checks: NB step 1 equals the E-2 cache exactly; count-body results equal E-3's (max difference 5.6e-17, float rounding; the check's threshold was 0 and was set to 1e-12 afterwards).

Mean over 13 months, then over seeds (count body 5 seeds, NB 5 seeds); references taken at the origin:

| measure | target | count body (1 / 18 / 36) | NB model, gate × mu (1 / 18 / 36) | 12-month mean at origin (1 / 18 / 36) |
|---|---|---|---|---|
| C, y > 0 | sb | 0.687 / 0.637 / 0.561 | 0.685 / 0.643 / 0.560 | 0.688 / 0.643 / 0.566 |
| | ns | 0.673 / 0.600 / 0.567 | 0.674 / 0.610 / 0.591 | 0.694 / 0.633 / 0.609 |
| | os | 0.598 / 0.562 / 0.510 | 0.598 / 0.564 / 0.497 | 0.606 / 0.563 / 0.507 |
| occurrence AP*(y ≥ 1) | sb | 0.664 / 0.428 / 0.274 | 0.659 / 0.580 / 0.387 | 0.599 / 0.528 / 0.329 |
| | ns | 0.528 / 0.288 / 0.281 | 0.528 / 0.343 / 0.340 | 0.442 / 0.298 / 0.286 |
| | os | 0.237 / 0.098 / 0.065 | 0.232 / 0.161 / 0.108 | 0.145 / 0.099 / 0.075 |
| seed stability | sb / ns / os | 0.30→0.26 / 0.12→0.06 / 0.24→0.20 | 0.78 / 0.81 / 0.74, unchanged over steps | — |

Reading (post-hoc, suggests only): both fall off with the horizon. The NB model holds "where" clearly better than the count body at steps 18 and 36 (occurrence AP higher in 4/5 or 5/5 seeds on every target) and stays above the 12-month mean there; on ordering sizes (C) the two are level and neither beats the 12-month mean. The count body's loss at 18–36 includes its rollout explosion (#694).

---

## Notes · 2026-12-07 → 2026-12-11 · decisions and findings between E-2 and the tail test

- **`dump_body_mean` kept for now** (Simon, 2026-12-07). Recorded on views-hydranet#690, which stays open so it is revisited.
- **E-3 is not a fair test of the ranker beyond step 1** (Simon, 2026-12-11): the ranker's output is not a count, so feeding it back as the next month's input cannot resemble the real data-generating process. He had said so before; the session ran it anyway. Tracked as #692.
- **The count body explodes in rollout in 1 of 5 seeds** (`calm`, seed 42: at step 36 the sb mean per cell is a median 47 over the 13 starts against a truth of 0.123; ns 6×; os fine), `quiet` drifts to about 2×, the other three stay near the truth. The NB models never explode; they sit below the truth (#691). Checked on all 13 starts and all three targets. Tracked as #694. The ADR-070 sample-feedback fix covers distributional bodies only; a point body still feeds back its mean.
- **Correction to the E-2 reading:** "the NB loses at placement" holds for the NB *body* alone. The NB *gate* is level with the ranker body on occurrence AP at step 1 (sb 0.672 vs 0.674, ns 0.520 vs 0.545, os 0.257 vs 0.269; Checked). So the NB model as a whole is close to the ranker at step 1; the ranker's placement advantage is over the count body, not over the NB model.
- **Open directions named by Simon, 2026-12-11, not started:**
  - a direct multi-step forecaster instead of the autoregressive rollout, for the next HydraNet rather than this one; first an evaluation of what it would take;
  - shelving the ranking problem and keeping the NB;
  - the NB tail: whether the two NB parameters, read from the same last layer (a single 3×3 conv over 32 channels, softplus each; `HydraBNrecurrentUnet_06_LSTM4.py:213`), are too coupled, or whether the NB family itself is too light-tailed. Test step 1 started 2026-12-11 (below). If the family cannot do it, candidates: beta-negative binomial, generalised NB (NB-P), NB mixture;
  - whether to bring back the zero-truncated NB as the body (hurdle form), discarded earlier because its predictions exploded where conflict was never observed.

### Note 2026-12-11: the NB models' gate does not over-fire over the horizon (post-hoc)

Simon: "yes do the tests". Script `2026-12-11_nb_tail_test/gate_overfire.py`, log `run_gate.log`, rows `results_2026-12-11/gate_overfire.csv`. Five NB models of E-2, 13 origins, steps 1/18/36. Expected non-zero cells = sum of the dumped gate (16-pass mean); observed = cells with deaths > 0. "Quiet" = no deaths in the 12 months before the origin. Step-1 gate equals the E-2 cache (18 checks, all 0).

Ratio expected/observed, pooled over seeds and origins (seed range in brackets):

| target | step | all cells | active | quiet |
|---|---|---|---|---|
| sb | 1 | 1.33 (1.10–1.62) | 1.06 | 3.44 |
| sb | 18 | 0.97 (0.77–1.25) | 0.79 | 1.95 |
| sb | 36 | 0.94 (0.75–1.22) | 0.95 | 0.93 |
| ns | 1 / 18 / 36 | 0.99 / 0.80 / 0.66 | 0.76 / 0.66 / 0.61 | 2.26 / 1.22 / 0.77 |
| os | 1 / 18 / 36 | 1.52 / 0.99 / 0.83 | 1.09 / 0.81 / 0.81 | 2.31 / 1.17 / 0.84 |

Reading: in total the gate is within about ±35% at every step, against 8–22× too many at step 18 in the earlier hurdle runs (truncated_nb 2026-08-24, gated_truncNB 2026-10-13). It over-fires in quiet cells at step 1 (sb 3.4×) and fires too little in active cells later. The gate's sums at steps 18 and 36 are almost identical (sb 21,874 vs 21,876): the gate stops changing after about step 18. Over-firing is therefore not a reason to rule out a hurdle on this model.

### Note 2026-12-11: the gate finds occurrences better than the NB body, at every step (post-hoc)

Simon: "I expect the gate gets zeros versus non-zeros better than the body ... can we just check that". Read from the existing post-hoc run `2026-12-07_ranker_horizon_prereg/scoring/results_nb_2026-12-11/AP_occ_months.csv` (E-2 NB models, scorer `horizon.score`, `battery_lib.ap_star`, y >= 1, all cells). Mean over 13 months and 5 seeds; the body is ranked by its 16-pass NB mean (theta not dumped, so this is close to, not exactly, ranking by the body's own P(Y>0)).

| target | step | gate | NB body | gate × body | mean12 | gate − body, seed range |
|---|---|---|---|---|---|---|
| sb | 1 / 18 / 36 | 0.672 / 0.591 / 0.398 | 0.609 / 0.533 / 0.353 | 0.659 / 0.580 / 0.387 | 0.599 / 0.528 / 0.329 | all seeds > 0 (0.021–0.108) |
| ns | 1 / 18 / 36 | 0.520 / 0.339 / 0.339 | 0.496 / 0.325 / 0.321 | 0.528 / 0.343 / 0.340 | 0.442 / 0.298 / 0.286 | step 18 all > 0; steps 1, 36 one seed slightly < 0 |
| os | 1 / 18 / 36 | 0.257 / 0.180 / 0.121 | 0.122 / 0.068 / 0.051 | 0.232 / 0.161 / 0.108 | 0.145 / 0.099 / 0.075 | all seeds > 0 (0.053–0.172) |

Reading (Simon, 2026-12-11: "really important"): the gate separates zero from non-zero better than the NB body at every step and target; multiplying in the body's zeros does not improve occurrence and mostly lowers it. With the gate-overfire note above: the gate alone has about the right count, the composed forecast about 2.5× too few non-zero cells (tail test step 2). Direction: the body should not produce zeros; the gate should own them.
### Note 2026-12-11: NB tail test step 3 — the NB family fits the positive deaths worst; the discretised lognormal best
Run as planned, no changes (`positive_family.py`, log `run_step3.log`, results `results_2026-12-11/step3/`). Checked before running: each family's probabilities sum to 1, tail functions equal direct sums, shifted NB wins on synthetic shifted-NB data.
- **Held-out mean log score per positive cell-month, minus the shifted NB's** (mean over 5 seeds; in brackets the seed range):
  - discretised lognormal: sb +0.023 / +0.030 / +0.135 (steps 1/18/36); ns +0.079 / +0.035 / +0.022; os +0.095 / +0.029 / +0.045. All 45 seed cases > 0.
  - discrete extended GPD: sb +0.025 / +0.031 / +0.130; ns +0.070 / +0.024 / +0.018; os +0.053 / +0.016 / +0.036. All 45 > 0.
  - zero-truncated NB: sb +0.005 / +0.017 / +0.029 (better than shifted NB); ns −0.025 / −0.001 / −0.016; os −0.022 / −0.031 / −0.063 (worse).
- **Lognormal vs extended GPD:** lognormal ahead in all seeds for ns and os at every step and sb step 36 (+0.004 to +0.043); sb steps 1 and 18 within ±0.006, sign not consistent.
- **Tail counts (test months, per seed):** observed ≥ 10: sb 560–640, ns 210–250, os 56–123; ≥ 100: sb 23–98, ns 13–28, os 1–11; ≥ 1000: sb 0–7. Expected / observed at ≥ 10: lognormal 0.87–1.09, extended GPD 0.95–1.17, shifted NB 1.06–1.44, truncated NB 1.00–1.43. At ≥ 100 the counts are too small to separate families (all between 0.1 and 4.8).
- **Fitted tail index of the extended GPD:** median per target and step 0.44–0.91; some groups above 1 (sb step 36 up to 2.6), where the distribution has no finite mean.
- Reading: the NB shape is the wrong shape for "how many, given at least one", at every step and target. The lognormal fits best or ties, with no infinite-mean risk. Shifted vs truncated NB is a toss-up (truncated better for sb, worse for ns/os).

### Note 2026-12-11: NB tail test step 4 — the gate's calibration error is mostly fixable after training
Run as planned, no changes (`gate_recal.py`, log `run_step4.log`, results `results_2026-12-11/step4/gate_recal.csv`). Checked before running: the Platt fit recovers a = −1, b = 0.5 on synthetic data.
- **Expected / observed non-zero cells on the 6 test origins, active / quiet** (mean over 5 seeds):
  - raw gate: sb 1.05 / 3.84 (step 1), 0.80 / 2.08 (18), 0.98 / 0.89 (36); ns 0.77 / 2.30, 0.64 / 1.35, 0.58 / 0.78; os 1.14 / 2.31, 0.81 / 1.05, 0.78 / 0.78.
  - Platt per state: sb 0.98 / 1.22, 1.02 / 1.13, 1.06 / 0.92; ns 1.00 / 1.03, 0.97 / 1.20, 0.92 / 1.02; os 1.08 / 1.00, 0.99 / 0.81, 0.93 / 0.88.
- **Reading rule** (both states within 20% and log score better than raw in all seeds): met in 39 of 45 seed cases. Missed: sb step 1, quiet cells at 1.22 in all 5 seeds; ns step 18, one seed at 1.20.
- **Log score:** per-state Platt beats the raw gate in all 45 seed cases (sb step 1: 0.0104 → 0.0095, about 9%) and beats a single Platt fit in all 45 (smaller, 1–4%).
- **Ordering (chance-corrected AP, all cells):** per-state Platt changes it slightly: sb 0.686 → 0.690 (step 1), ns 0.501 → 0.516 (step 1); os step 36 0.120 → 0.120.
- **Fitted slopes:** b mostly 0.75–1.3; quiet cells get a lower intercept than active cells at sb step 1 in all 5 seeds (e.g. −1.46 vs −0.59 for seed 42).
- Reading: the over-firing in quiet cells is mostly a calibration offset by state; a two-number correction per state and step, fitted after training, removes most of it. That the per-state fit beats one fit in every seed says the error depends on the state, which separate start / continue logits would model; how much better they would ORDER cells this test cannot show (AP gain from state alone is small).

### Note 2026-12-12: step 4 follow-up — removing the gate's built-in pos_weight bias (post-hoc, quick check)
The NB models train the gate with `pos_weight: 2.0` (Checked in the delivered config of `calm_sampler`). Weighted BCE's optimum has odds = 2 × the true odds, i.e. logit + ln 2 (arithmetic). Taking ln 2 off every gate logit (cache from `gate_recal.py`, test origins, mean over 5 seeds), expected / observed active / quiet:
sb 0.75 / 1.98 (step 1), 0.53 / 1.06 (18), 0.65 / 0.45 (36); ns 0.50 / 1.17, 0.38 / 0.68, 0.35 / 0.39; os 0.68 / 1.18, 0.45 / 0.53, 0.43 / 0.39 (raw: see step 4).
Reading: relative to what its loss asks for, the gate is too LOW in active cells at every step and too high in quiet cells early (sb step 1 still 2×). The gate separates quiet from active cells too little (compressed between states, consistent with the earlier gate under-dispersion finding); pos_weight 2 happens to offset the active-cell shortfall. Why the network does not learn the separation: not known.

### Note 2026-12-12: check 1 of 3 — are starts in quiet cells rarer in the test years? No.
Script `2026-12-11_nb_tail_test/base_rates.py`, rows `results_2026-12-11/base_rates.csv`, complete data pull. Quiet = no deaths in the 12 months before month m. Start rate = share of quiet cells with deaths at m; continuation = share of active cells with deaths at m.
- Starts per 10,000 quiet cells, training (months 133–456) → test (457–504): sb 5.9 → 6.2; ns 2.7 → 4.2; os 3.7 → 5.7.
- Continuation, training → test: sb 0.216 → 0.275; ns 0.136 → 0.244; os 0.131 → 0.109.
Reading: starts in quiet cells are as common or MORE common in the test years, so a period shift does not explain the gate's over-firing in quiet cells (it would push the other way). Continuation rose for sb and ns, which is in the direction of the gate being too low in active cells (after removing pos_weight's bias); for os it fell while os active cells are also too low, so it is not the whole story there.

### Note 2026-12-12: check 2 of 3 — the curriculum shows the gate about 4× more starts in quiet cells than the map has
Script `2026-12-11_nb_tail_test/curriculum_rates.py`, rows `results_2026-12-11/curriculum_rates.csv`. Re-creates the training-window sampler from the NB models' settings (32×32 windows, 300 lessons × 3, sigmoid anchors, threshold ratio 0.665 → 0.05) by Monte Carlo, months 121–456. Rates weighted by how often a cell is in a window, against the whole land map:
- starts per 10,000 quiet cell-months, map → windows: sb 5.9 → 24.5; ns 2.7 → 11.6; os 3.7 → 14.7 (about 4×).
- continuation in active cells: sb 0.216 → 0.267; ns 0.136 → 0.180; os 0.131 → 0.151.
- share of cell-months that are active: sb 1.5% → 6.5%.
- 60% of land cells are ever in a window.
Reading: inside the training windows, a quiet cell sits near a hotspot, and starts there are about 4× as common as in a quiet cell on the whole map. A gate trained on windows learns that higher start rate; applied to the whole map it over-fires in quiet cells. Consistent with the step-4 pattern (strongest in quiet cells), not a proof that it is the cause.

### Note 2026-12-12: 🔴 training appears to include test months 457–468 — views-hydranet#695
Found during check 2: the curriculum maxima in the training log match 121–504, not 121–456. The training run loads 64,818 × 384 rows (121–504) and the sampler cuts only `len(steps)` = 36 months off the end, leaving 121–468. If confirmed, step-1 months 457–468 are partly in-sample for every arm in E-1/E-2/E-3 and in the step-3/step-4 tests here; the falloff over the horizon is confounded. Details and what is not yet checked: #695.

### Note 2026-12-12: #695 confirmed — calibration training uses test months 457–468 as targets
Checked in code: the training loop takes every month of the sliced volume as a target (`training_engine.py`, `for i in range(seq_len - 1)`, targets from `t1 = train_tensor[:, i + 1]`); windows cut space only. The volume is the full calibration frame (121–504, 384 months, per the run log) minus `len(steps)` = 36, i.e. 121–468. The test window has always been 48 months (445–492 before 2026-06-09, 457–504 after), so 12 test months were always left in. The cut has been by `len(steps)` since 2026-02-01. The curriculum maxima also scan the full 121–504 volume. Not verified for runs before the datafactory migration. Consequence for this work: step-1 results of E-1, E-2, E-3 and the step 3–4 tests are partly in-sample (12 of 13 months); comparisons between arms trained the same way remain roughly fair; falloff over the horizon is confounded.

### Note 2026-12-12: #695 — forecasting runs drop their latest 36 months (confirmed on one run)
FAO delivery run of `purple_alien` (views-models `reports/2026-11-25_fao_delivery/purple_alien/run.log`, views-hydranet 0.1.10): frame 1990-01..2026-10 (442 months, 28,649,556 rows), `steps` = 36, cut by `len(steps)` → training ends 2023-10; the 36 months before the forecast origin were never trained on. Only this model checked. Recorded on #695.

### Note 2026-12-12: #695 investigation, wave 1 done (timeline, known record, code review)
Folder `reports/2026-12-12_partition_leak_695/` (PLAN.md, STANDARD.md, parts 00–02). Timeline (Checked in git): the rule "frame minus 36" is the original one; the overlap starts at `5851a9c` (2026-01-28), when evaluation moved to rolling origins over the whole test window and the training cut was left as it was; forecasting training has always dropped its latest 36 months. Code review (subagent; spot-checked): calibration trains on 121–468, validation on 121–516; the overlap touches horizons 1–12 only (step 1: 12 of 13 origins; steps 18 and 36: none); HydraNet reads the partition table in one place only (evaluation); the saved model does not record its training months; the curriculum maxima are counted over the whole frame; comments and docstrings are 32% of package lines; `utils/` holds 61% of the package.

### Note 2026-12-12: ⚠️ every result above this line carries an asterisk (#695) — Simon's decision
Simon, 2026-12-12: "we need to put a big bad asterisk on any past results, and then for model configurations that we are interested in, we will rerun them once this refactor is done and once all fixes have been proven robust and successful."
- Applies to every result in this log and to earlier programmes scored on models trained since 2026-01-28: training included test months (11 from 2026-01-28, 12 from 2026-03-03; today 457–468).
- By arithmetic, forecast steps 1–12 are touched and steps 13–36 are not. The asterisk is on everything all the same, until a rerun.
- Nothing is re-read or re-scored now. Which configurations are rerun is decided after the #695 fix and the code work are done and shown to hold. The working list of touched results is `reports/2026-12-12_partition_leak_695/09_synthesis.md`.

### Note 2026-12-12: #695 investigation, wave 2 done and synthesis written
Parts 3–8 (design patterns, integration, architecture, ML operations, tests and mutation, readable code) are in `reports/2026-12-12_partition_leak_695/`, with the synthesis `09_synthesis.md` (fix F1–F6, tests J1–J4 and P1, guards G1–G5, seven readability steps, eight decisions for Simon). Corrections made on the way: the overlap was 11 months from 2026-01-28 and 12 from 2026-03-03; the January training range was 121–456, not 121–408; window placement read test months in the original code too. Nothing is approved or built. An independent attack on the claim "no other place derives a month range" is running (`10_falsify_month_ranges.md`).

### Note 2026-12-13: #695 fix merged to `development` (epic #696) — not released, no model retrained
The fix is in four pull requests (#703, #704, #705, #706), merged to `development` at `0065df1`. Training ends at the partition's last training month; evaluation and forecasting read the same partition entry; a trained model records the months it was trained on, measured on the data; evaluation and forecasting refuse a model without that record or with training months that reach into the scored months. Details, test output and the bug-planting tables: `reports/2026-12-12_partition_leak_695/09_synthesis.md`, section 12.
- The package version on `development` is still 0.1.17. Which release carries the fix is Simon's decision.
- No model was retrained. Every result above this line keeps its asterisk until it is rerun with a model trained after the fix.
- From the release on, every model saved before the fix is refused at evaluation and forecasting, and a forecast needs a model trained up to the newest month of its data.
