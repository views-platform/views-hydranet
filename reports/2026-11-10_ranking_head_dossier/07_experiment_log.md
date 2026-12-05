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
