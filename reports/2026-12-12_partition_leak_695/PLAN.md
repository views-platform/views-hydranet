# PLAN — deep investigation of the training/test overlap (#695) and of how to keep the code readable

Replaces the #633 plan (finished). This plan is an **investigation only**. It changes no package
code, merges nothing, and spends no pod money. It ends with one synthesis report and a list of
decisions for Simon, one at a time.

## Context

**The problem (Checked, views-hydranet #695).** Training ends at "last month of the data minus the
forecast length (36)". The data handed to training now runs to the end of a 48-month test set
(13 origins × 36 months). So calibration models train on test months 457–468, and forecasting
models never train on their latest 36 months (FAO run of `purple_alien`: training ended 2023-10).

**What the preparation found (Checked unless marked):**
- The cut rule is Simon's original one. `conflictNet/src/utils/utils.py:357` has
  `views_vol[:-config.time_steps]`; the February refactor kept it. The old partitions had a
  36-month test set (`views_pipeline/common_configs/set_partition.py`: calibration 397–432), so the
  rule was correct then. What changed is the frame handed to it: views-pipeline-core fetches
  train start to **test end** (`data/partitions.py:82-88`). When and by whom that join was made is
  **not known yet**.
- Eight project records say the partition was verified (risk-register C-217, the 2026-07-25 and
  2026-08-15 dossiers, `partition_audit.py`, one memory note). Every one read the config or the
  emitted months, never the months training used (Read by a subagent).
- Tests and contract documents pin the bug: `test_volume_sampler.py:82-131`,
  `docs/CICs/VolumeSampler.md:31`, `docs/CICs/VolumeHandler.md:79`, ADR-078 lines 41–43.
- The package is 64 files, 17,448 lines. Eight files exceed 500 lines
  (`train/training_engine.py` 1,970; `utils/config_initializer.py` 1,872;
  `utils/hydranet_inference.py` 1,619). The longest function is 491 lines. No ADR limits size.
- The library holds usable sources for all seven topics; the important absent ones are listed with
  DOIs in the inventory and will be handed to Simon to fetch.

**Why investigate before fixing.** Simon can no longer read the code well enough to check a fix
himself, and my own first account of the cause was wrong. The investigation must give him a
picture he can verify, and a way to know a fix works and breaks nothing else.

**Simon's choices so far:** readability scope = survey the whole package, detailed proposal only for
the path data → trained model → forecast (2026-12-12).

## The standard every recommendation is judged against (Simon, 2026-12-12)

Simon is one person, a research scientist, not a software engineer. He must be able to understand,
run, debug, extend and maintain the code himself. Every part of this investigation applies his
design preferences as the measuring standard, and each subagent brief carries them in full:

- **Simple, clean, extensible, maintainable, practical.** Good engineering without unnecessary
  engineering.
- **Minimum machinery, direct representation, explicit state, WET before DRY.** Every abstraction,
  layer, class, interface, factory or move needs a concrete justification from this codebase. None
  for hypothetical futures or to satisfy a principle.
- **SOLID and the component principles (REP, CCP, CRP, ADP, SDP, SAP) are heuristics,** not reasons
  to add structure.
- **The repository screams what it does:** the directory tree is understandable on its own; one main
  class or concept per file; no dumping grounds of unrelated helpers; tightly coupled things stay
  together; composition over needless inheritance; functionality can be found without knowing the
  whole codebase.
- **Convergence:** the codebase must be able to feel finished. Code that is clear, correct, tested
  and reasonably extensible is **left alone**. Small coherent improvements, no rewrites.

Consequences for the reports:
- A literature recommendation that adds machinery is reported with its cost and is rejected unless
  it removes a demonstrated source of bugs here. Each part has a section "what the sources suggest
  that we should NOT do, and why".
- Part 8 gives a **finite, ordered list** of moves with a stated stopping point, and a list of
  files that are fine as they are.
- Part 9 separates "needed to fix and guard #695" from "would make the code easier to read", so the
  second never rides in on the first.

## Where the work goes

Folder `reports/2026-12-12_partition_leak_695/` on branch `research/baseline-scorecard`
(the first reading, `LITERATURE_design_and_testing.md`, is already there). One file per part.
Commit with `git add -f <named files>`, check with `git show --stat HEAD`, `command grep` under
`reports/`. Findings that are new risks get a GitHub issue or a comment on #695.

## The parts

Each part answers named questions and labels every claim **Checked / Read / Inferred**. "Why"
explanations are written as hypotheses with the test that would settle them.

| # | File | Question it answers | Main inputs |
|---|---|---|---|
| 0 | `00_timeline.md` | When did training first receive a frame ending at the test end with a test set longer than the forecast length? Which commit, which repo? Did forecasting already drop its last 36 months in the old pipeline? | git history of views-hydranet (d8685e7, f7031f0), views-pipeline-core `data/partitions.py`, views-models `config_partitions.py`; old repos `conflictNet`, `views_pipeline` (read-only) |
| 1 | `01_known_record.md` | What did we already know, and why did eight "verified" records miss it? One table: record, what it checked, what it did not. | risk register (C-217, C-350, C-69, C-66, C-272, C-280/286, C-02, C-315), issues #695 #266 #263 #512 #258 #687 #181 #616, memory notes |
| 2 | `02_code_review.md` | (a) Every place a month range is **derived** instead of read from the partition, across views-models → views-pipeline-core → views-hydranet, for train, evaluate, forecast, sweep. (b) Every statistic computed before a cut. (c) Every test or contract that pins current behaviour, and every mock that hides a join. (d) Readability survey: per file over 500 lines, which jobs are mixed; can a researcher follow config → model → forecast? | the path traced in preparation (`hydranet_manager.py:100-391`, `volume_sampler.py:58-65`, `curriculum.py:62-77`, `training_engine.py:609-1970`, `utils_orchestration.py:7-41`, `inference_orchestrator.py:336-346`); skill `expert-code-review` scoped to that path |
| 3 | `03_design_patterns.md` | Which patterns make a time boundary impossible to bypass with the least machinery? | Clean Code ch8, ch10, ch17; Clean Architecture ch13–14, ch17–18, ch24; Anaya ch4, ch9, ch10; GoF Strategy / Template Method; Fowler 2e ch7, ch11 |
| 4 | `04_integration_patterns.md` | What contract should exist at the join between the pipeline (supplies frame and partition) and the model package (cuts)? Who owns the cut, and how is a change on one side detected on the other? | Evans DDD ch14; Hohpe & Woolf ch5, ch8, ch10, ch11; *The Hard Parts* ch13; GOOS ch8; Newman ch9; Kleppmann ch4 |
| 5 | `05_architecture.md` | How should the package be divided so one decision lives in one place, and which automated architecture checks ("fitness functions") would have caught this? | Bass et al. ch7, ch8, ch15; *The Hard Parts* ch1–3; Ford ch4, ch8; Parnas 1994 |
| 6 | `06_mlops.md` | What do ML-operations sources prescribe against leakage: data checks at stage boundaries, and a record in every trained model of which months it trained on? | Huyen ch4–6; Breck 2019; Schelter 2017, 2018; Shankar 2022; Sculley 2014; Breck 2017 |
| 7 | `07_tests_and_mutation.md` | Extends the existing reading: comparison against the old code on equal data, tests on real small data, mutation plan, and how to keep the check alive (CI). | Meszaros ch21, ch26, ch27; Feathers ch4, ch23; GOOS ch21–22; Jia & Harman; Petrović 2018; `~/.claude/skills/falsify/references/guard_mutations.md` |
| 8 | `08_readable_code.md` | A readability standard for this repo that can be measured (file and function length, one job per file, reading order, names), and a proposed layout for the data → model → forecast path as an ordered list of small moves that can each be undone. No code is moved. | Ousterhout ch4, ch9, ch12–18; McConnell ch27, ch31, ch32; Adkins ch6; Clean Code ch2–5; Ernst case C; issues #181, #616, #687, ADR-062 |
| 9 | `09_synthesis.md` | One report: timeline and cause; fix design; how we know it works and breaks nothing; safeguards; readability proposal; affected past results; decisions for Simon, numbered, one at a time. | parts 0–8 |

## Order and method

1. **Wave 1: parts 0, 1, 2.** I write 0 and 1 myself from primary sources (git, register, issues).
   Part 2 is one subagent review plus my own spot checks of its key claims in the code.
2. **Checkpoint with Simon** after wave 1: the timeline and the code picture, in plain words.
   One decision there: do the small #695 fix before the literature parts (production forecasts are
   stale), or after the full investigation.
3. **Wave 2: parts 3–8,** six read-only subagents in parallel, each given the wave-1 findings and
   the exact chapters above. Each returns its report file and a list of absent sources with DOIs.
4. **Part 9** written by me. Then an independent attack on its central claim with the `falsify`
   skill: "no other place in the three repos derives a month range from anything but the
   partition".
5. Each part is committed and pushed when done. The experiment log gets one dated note per wave.

Estimated (not checkable in advance): about 8 subagents, roughly 1.5–2 million tokens, several
hours of wall time.

## Not in this plan

- No change to `views_hydranet/`, tests, ADRs or CICs. No change to views-models or
  views-pipeline-core (messages and issues only). No merge, no release, no pod.
- The fix for #695 and any code reorganisation are separate epics, each needing Simon's yes after
  part 9. Their plans come from parts 7–9.
- The hurdle / lognormal direction and check 3 of the gate work are paused until #695 is settled.

## How we know the investigation is done

- Part 0 names the commit and date at which the cut stopped matching the test set, or says
  plainly that it cannot be found.
- Part 2's list of derived month ranges has been attacked by an independent reviewer and every
  survivor is named.
- Every literature part ends with concrete recommendations for this code, each tied to a file.
- Part 9 fits on a few pages, and every decision in it states what yes means, what no means, and
  my recommendation.
- Stale records are listed for correction (C-217 and the cluster-16 row, the two dossiers, the
  memory note `project_bloom_epic_ruler_and_samplefeedback.md`).
