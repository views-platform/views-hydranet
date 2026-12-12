# Part 5 · Architecture: one decision in one place, and the checks that would notice a second one

Written 2026-12-12 by a read-only subagent. This file is the only thing written. No code, test, document or git state was changed in any repository.

**What was read.** `STANDARD.md`, parts 0, 1 and 2, `LITERATURE_design_and_testing.md` and `PLAN.md` in this folder. The source chapters listed in section 2, from the PDFs in `/home/simon/dev/library` (text extracted with `pdftotext`, read in full unless stated). The code at the lines cited, on branch `research/baseline-scorecard`.

**Labels.**
- **Checked**: I verified it in this session, in the code at the cited line, with a read-only command, or in the book at the cited page.
- **Read**: taken from another report in this folder; not re-verified.
- **Inferred**: my reasoning. Any explanation of *why* something happened is written as a hypothesis with its test (section 6).

**Words used.**
- *Partition table*: the table that gives, per run type, the months for training and the months for testing (calibration: train 121–456, test 457–504).
- *Frame*: the months × cells table that views-pipeline-core fetches. *Handler*: the `VolumeHandler` object holding it as an array. *The cut*: the line that decides the last training month. *Origin*: the last observed month before a forecast starts.
- *Module*: one Python file, or a folder of files that do one job.
- *Coupling*: two modules are coupled when a change in one can force a change in the other. *Cohesion*: how closely the jobs inside one module belong together.
- *Quality attribute*: a measurable property of software other than what it computes, for example how costly it is to change (modifiability) or how easily it shows its faults under test (testability).
- *Tactic*: one named design move that improves one quality attribute.
- *Fitness function*: an automated check, run with the tests or in CI (the automatic run of tests on GitHub), that fails when a stated structural property stops holding.
- *Sidecar*: the small JSON file saved beside each model's weights (`train/train_model.py:77-127`).

---

## 1. Conclusion

1. **Owner (Checked against the sources; agrees with Option A).** `views_hydranet/manager/hydranet_manager.py` should be the one module that reads the partition table, for training and for evaluation. It is already the only reader (Checked, `:381-388`); training simply does not ask it.
2. **Who must not see uncut data.** Everything below the manager on the training path: `train/train_model.py`, `train/training_engine.py`, `utils/volume_sampler.py`, `utils/curriculum.py`, `utils/sampling_strategies.py`. They become unable to see test months because the manager hands them a handler that is already cut, and the second rule (`VolumeSampler.get_train_volume`) is deleted. No new module, class or layer.
3. **No purely structural check would have caught #695 (Checked for two, Inferred for the tool).** An import rule and a "one reader" check both pass on the 2026-01-28 code. The defect was a module that did *not* consult the table, and those checks can only forbid a dependency that exists.
4. **Two checks would have caught it.** (i) One test that runs the real training path and the real evaluation path on a small frame and asserts that no scored month is a trained month: it would have failed at the 2026-01-28 commit (Inferred from a Checked simulation: 11 overlapping months). (ii) The last training month written into the sidecar and compared with the first scored month at evaluation: it would have stopped the first calibration evaluation after that commit (Inferred, same simulation).
5. **Where the sources go further than Option A.** Option A's eight tests all exercise training alone; the defect was introduced by a change to evaluation. One test must cover both sides together. And no artefact records what it trained on (Read, part 2); three earlier audits read the config instead (Read, part 1).
6. **Where the sources go less far than Option A.** Option A's run-time check "the frame reaches the bound" duplicates a check views-pipeline-core already enforces (Checked). I recommend dropping it.
7. **Rejected:** import-linter, coupling metrics, wrappers and gateways, a boundary value type, configurable cut rules, a re-layout of `utils/` (part 8's job). None removes a demonstrated source of bugs here.
8. The list in section 3 has six items and a stated stopping point.

---

## 2. What each source says

### 2.1 Parnas 1994, "Software Aging" (ICSE-16, pp. 279–287). Read in full.

- **Two causes of decay (p. 279–280, Checked).** "The first is caused by the failure of the product's owners to modify it to meet changing needs; the second is the result of the changes that are made." The first he calls *lack of movement*: "That software has aged even though nobody has touched it" (p. 280). The second he calls *ignorant surgery*: changes "made by people who do not understand the original design concept ... After those changes, one must know both the original design rules, and the newly introduced exceptions to the rules, to understand the product" (p. 280).
- **Applied here (Inferred).** The cut is the first kind: the line was not touched while its surroundings changed twice (2025-01-07 the frame grew; 2026-01-28 evaluation changed; Read, part 0). The 2026-01-28 change is the second kind in Parnas's technical sense: it was made without the design assumption "the test set is exactly as long as the forecast", which was written down only as a code comment in another file (hypothesis H1, section 6).
- **What slows it.**
  - *Design for change* (p. 281): list the changes likely to occur, estimate how likely each is, and organise the code so that "the items that are most likely to change are 'confined' to a small amount of code".
  - *One decision, one module* (p. 284–285): "Each module must comprise all the programs that 'know' (are based on) a particular design decision that is likely to change."
  - *Records* (p. 282): design decisions are "often not recorded in a form that is useful to future maintainers", and it is "almost as common to find that the same topic is covered twice, but that the statements in the documentation are inconsistent with each other and the code."
  - *Repair while changing* (p. 284–285): reintroduce structure "whenever changes are made"; such improvements "can be made at little cost as a side-effect of changes that have to be made anyway."
- **His own limit (p. 283–284).** "Over a period of years, we will make changes that violate our original assumptions ... anyone who thinks that this will eliminate aging is living in a dream world."

### 2.2 Bass, Clements, Kazman 2021, ch. 7 "Integrability" (pp. 101–115). Read in full.

- **Dependencies that no import shows (p. 102, Checked).** Two components can be "coupled semantically because they share knowledge of the same protocol, file format, unit of measure, metadata ... temporal and semantic dependencies are not often well understood, explicitly acknowledged, or properly documented."
- **Data semantic distance (p. 103, Checked):** "even if two elements share the same data type, their values are interpreted differently." Inferred: this is #695. views-pipeline-core hands over a frame meaning "training months plus the whole test set". HydraNet's training reads the same object as "training months plus one forecast length".
- **Tactics (pp. 106–110).** *Encapsulate*; *use an intermediary*; *restrict communication paths* ("when developers cannot see an interface, they cannot employ it", p. 107); *adhere to standards*, including "conventions that are local to an organization" (p. 107); *abstract common services*; *discover*; *tailor interface*; *configure behavior*; *orchestrate*; *manage resources*. Patterns: wrappers, bridges, mediators (pp. 112–113), with the stated cost "requires up-front development work".

### 2.3 Bass et al., ch. 8 "Modifiability" (pp. 117–132). Read in full.

- **A mechanism must pay for itself (p. 118, Checked).** For N similar changes: N × (cost of the change without the mechanism) must be at least (cost of building the mechanism) + N × (cost with it). "If fewer changes than expected come in, then an expensive modification mechanism may not be warranted."
- **Three levers (pp. 121–122):** lower coupling, higher cohesion, smaller modules. "If two modules' responsibilities overlap in some way, then a single change may well affect them both."
- **Tactics (pp. 122–124).** *Split module*; *redistribute responsibilities* ("If responsibilities A, A′, and A″ (all similar responsibilities) are sprinkled across several distinct modules, they should be placed together", p. 122–123); *encapsulate*; *use an intermediary*; *abstract common services*; *restrict dependencies*; *defer binding* (parameters, configuration files, plug-ins, polymorphism).
- **Layers pattern (pp. 128–129)** and automated coupling metrics (pp. 130–131) are offered for large systems.

### 2.4 Bass et al., ch. 12 "Testability" (pp. 183–195) and ch. 15 "Software Interfaces" (pp. 217–231). Both read in full.

The plan names chapter 15. **Chapter 15 is "Software Interfaces" (Checked, contents page).** Testability is chapter 12. I read both.

- **Testability defined (p. 183):** "the probability, assuming that the software has at least one fault, that it will fail on its next test execution." By this measure the testability of the training cut was zero: no existing test could fail on it (Read, part 2 c.2).
- **Tactics, control and observe (pp. 188–190).** *Specialized interfaces*; *record/playback*; *localize state storage* ("if the state is buried or distributed, this approach becomes difficult", p. 189); *abstract data sources* ("point your test system at ... files of test data ... without having to change your functional code", p. 189); *sandbox*; *executable assertions*, which "effectively embed the test oracle in the code" (p. 190).
- **Tactics, limit complexity (pp. 190–191).** *Limit structural complexity*; *limit nondeterminism*.
- **Patterns (pp. 193–194):** dependency injection, strategy, intercepting filter. The book states the cost of strategy itself: "If the class is simple or if there are few runtime choices, this added complexity is likely wasted."
- **Interfaces are two-way (p. 218, Checked).** "An element also interacts with its environment ... by assuming that its environment behaves in a certain way ... an interface also includes what is required by an element." Resource semantics include "assumptions about the values crossing the interface" (p. 219). The chapter opens with the Mars Climate Orbiter, lost because two teams used different units for the same number (p. 217).
- **Design principles (p. 222):** least surprise ("an aptly named resource gives actors a good hint"), small interfaces ("exchange as little information as possible").
- **Hyrum's law (p. 229):** "All observable behaviors of your system will be depended on by somebody."

### 2.5 Ford, Richards, Sadalage, Dehghani 2021, *Software Architecture: The Hard Parts*, ch. 1–3 (pp. 1–62). Read in full.

- **Fitness function (p. 7, Checked):** "any mechanism that performs an objective integrity assessment of some architecture characteristic". *Atomic* ones check one property; *holistic* ones check "a combination of interlocking architecture characteristics" (p. 8).
- **A scoping rule (p. 8, Checked).** "Is any domain knowledge required to execute this test? If the answer is 'yes,' then a unit/function/user acceptance test is appropriate; if 'no,' then a fitness function is needed." Section 5 uses this.
- **Examples** are a cycle check (p. 9) and a layer check (pp. 10–11).
- **They must run (p. 11):** "a validation that doesn't run can't validate anything."
- **Do not overuse (p. 13):** architects "should not ... build an impossibly complex, interlocking set of fitness functions"; the aim is "an executable checklist of important but not urgent principles".
- **Coupling is not bad in itself (p. 26):** "architects just have to know how to apply it appropriately." Method (p. 27): find what is entangled, analyse how, assess the effect of a change.
- **Chapters 2 and 3** are about splitting a system into separately deployed services. Their reasons to split are maintainability, testability, deployability, scalability and availability (p. 49). "Architects shouldn't break a system into smaller parts unless clear business drivers exist" (p. 49). A single-deployment system "will necessarily have a quantum of one" (p. 31). Modularity "does not always have to translate to a distributed architecture" (p. 50).

### 2.6 Ford, Parsons, Kua, Sadalage 2022, *Building Evolutionary Architectures* 2e, ch. 4 and ch. 8. Both read in full.

The e-book has no printed page numbers. Pages below are **PDF file pages** (ch. 4 = 56–95, ch. 8 = 187–200), Checked with `pdftotext -f N -l N`.

- **Written rules decay (ch. 4, file p. 73):** rules written in a wiki "were read by no one ... principles without enforcement are aspirational rather than governance."
- **Tools shown:** coupling counts and derived metrics (file pp. 58–65); direction of imports as a unit test (file p. 65: "We prefer building unit tests to catch architecture violations over using strict development guidelines"); complexity thresholds tightened step by step (file p. 67); ArchUnit package, class and layer rules (file pp. 69–73).
- **Detect the change, let a person decide (file p. 68).** The licence example saves a hash and fails the build when it differs: "the fitness function notifies us of unexpected changes."
- **Small (file p. 79):** "Many fitness functions consist of 10 or 15 lines of 'glue' code."
- **Continuous (file p. 78):** "Using these tools every once in a while doesn't make them fitness functions; wiring them into continuous verification does."
- **Fidelity fitness function (file p. 91):** run the old and the new implementation side by side and compare.
- **Restraint (file p. 91):** "We want to discourage architects from ... devising more and more complex and interlocking fitness functions that increase the burden on developers while not adding corresponding value."
- **How decay happens (ch. 8, file p. 189, Checked):** "All too often architects make a decision that is the correct decision at the time but becomes a bad decision over time because of changing conditions ... The original decision wasn't incorrect, but the ecosystem shifted."
- **Where to put checks (file p. 193):** "Architects define invariants at key integration points as fitness functions."
- **Against machinery (file p. 193):** "Don't build architecture for the sake of architecture—you are trying to solve a problem." Governance sized for the largest case is "inadvertent overcomplication" (file p. 195).
- **Attachment to documents (file p. 199):** "the more time and effort you invest in planning or a document, the more likely you will protect what's contained in the plan or document even in the face of evidence that it is inaccurate."
- **Duplication (file pp. 189, 200):** "when coupling points impede evolution ... break the coupling by forking or duplication"; "often, too much coupling is more harmful than duplication."

---

## 3. Recommendations for this code

### 3.1 Question (a): who owns the time boundary

**The picture today (all Checked by `command grep` over `views_hydranet/` and by reading the lines).**

| Module | What it knows about month ranges today | After the change |
|---|---|---|
| `manager/hydranet_manager.py` | Reads the table at `:381-388`, evaluation only. Training calls `_run_data_pipeline(viz)` with no bound (`:279`). | **The owner.** Reads the table for training and evaluation, in one private function. |
| `utils/volume_sampler.py:58-65` | Its own rule: handler length minus `len(steps)`. Called at `:126` and `training_engine.py:1577`. | Knows nothing. Samples from the handler it is given. |
| `utils/curriculum.py:62-77` | Nothing, and so counts over the uncut handler. | Unchanged code. Receives a cut handler. |
| `train/training_engine.py:1571-1577` | Builds sampler and planner from the uncut handler. | Two lines change. Never holds a test month. |
| `train/train_model.py` | Nothing. Records no months. | Records the first and last month it trained on (R4). |
| `utils/utils_orchestration.py` | Counts origins back from the end of the handler. | Unchanged. |

**Why the manager, tested against each source.**
- Parnas (p. 284–285): the module must hold everything that knows the decision. The manager already holds the evaluation half, and it is the only caller that builds the training handler (Checked: `_run_data_pipeline` and `train_model_artifact` are called only from `hydranet_manager.py:279, 289, 376, 384`).
- Bass ch. 8 (p. 122–123), *redistribute responsibilities*: two similar responsibilities in two modules are placed together. Bass ch. 7 (p. 107), *restrict communication paths*: the training code cannot use what it cannot see.
- Bass ch. 15 (p. 222), *small interfaces*: hand training a cut handler, not a handler plus a bound. This is the argument against threading the bound into the sampler (Option C in the earlier reading).
- Bass ch. 7 (p. 107), *local standards*: the three other model families cut by month number from the table (Read, part 2 a.2). HydraNet would then do the same.
- STANDARD.md: no new file, class or concept.

**The stronger place the sources point to, and why not now.** Bass's tactic in its strongest form is that views-pipeline-core hands the training step only training months. Then no model family could leak. It changes a shared package used by four families and belongs to part 4. Cost not estimated here.

### 3.2 The ordered list

R1 and R2 are **one change**. R1 alone would cut twice: the handler would end at 456 and the sampler would still remove 36 more months (Inferred from `volume_sampler.py:65`).

| # | Change | File(s) | Cost | Can be undone | Demonstrated bug source it removes |
|---|---|---|---|---|---|
| R1 | A private function on the manager returns the table row for the run type and raises if it is missing. `_train_model_artifact` passes `partition_bound = train end`. `partition_bound` loses its default, so every caller states it. (Option A, steps 1–3.) | `manager/hydranet_manager.py` | About 15–20 changed lines (Estimated). 0 new files, 0 new concepts: the filter at `:183-185` already exists. Upkeep: none beyond the function. | Yes, one revert. | The second rule (part 2, H1). The silent "no table, so one origin" fallback at `:381-390` (H7b). The curriculum counting over test months (H3, N3). |
| R2 | Delete `get_train_volume`. | `utils/volume_sampler.py:58-65`, call sites `:126` and `train/training_engine.py:1577` | Minus 8 lines; 2 call sites. Two tests that state the old rule are replaced (`tests/test_volume_sampler.py:82-87, 128-132`). Two archived research scripts under `reports/2026-10-18_gate_underdispersion_prereg/results/` call it and will stop running (Checked). | Yes. | A rule that is right only when the test set is exactly as long as the forecast (Read, part 2 simulation). |
| R3 | One test of both sides together (row B2 in 3.3). It replaces Option A's test T1; it is not added to it. | new `tests/test_trained_and_scored_months.py` | About 60–80 lines (Estimated), 1 file, no new dependency. Upkeep: edited when the two manager entry points change. | Yes, delete the file. | No test could fail on the cut (Read, part 2 c.2). |
| R4 | Write `train_month_first` and `train_month_last` into the sidecar, read from the handler's month channel, not from the config. | `train/train_model.py` (near `:97-99`, where the seeds are recorded "provenance only") | About 5 lines. 0 new concepts: `InferenceOrchestrator._months_of` (`utils/inference_orchestrator.py:125-126`) shows how the month channel is read. Upkeep: none. Not written in sweeps, which save no artefact (`hydranet_manager.py:285-286`). | Yes. | "Did the model train on test months?" was answered three times by reading the config (Read, part 1 §1). No artefact can be asked (Read, part 2). |
| R5 | At evaluation set-up, compare the sidecar's last trained month with the first scored month. Overlap raises. A sidecar without the record logs "training months unknown". | `manager/hydranet_manager.py` (`_setup_evaluation`), `utils/model_artifact_fetcher.py:177-180` must hand the record back | About 10–20 lines in 2 files (Estimated). Upkeep: one more step on the evaluation path. | Yes. | A model trained by one version of the code and evaluated by another. This is the only check that sees a real model on real data. |
| R6 | Correct the documents and docstrings that state the old rule, in the same change. Add one sentence to the training contract: "training uses every month of the handler it is given; the caller cuts." | the places listed in part 2 c.4 and part 1 §2 | About 7 places, a few lines each. No new document. | Yes. | Documents that state the defect as intended behaviour (Read, part 1 §2). Bass p. 218: the required side of an interface was unwritten. |

**Decisions inside this list that are Simon's, not mine.**
- R1 makes forecasting models train up to the last observed month, 36 months more than today. That changes production models (already raised in the earlier reading, §4.6).
- R5: whether a missing record should stop the run or only warn. Every existing artefact lacks it.
- R5 for forecasting: whether a gap between the last trained month and the forecast origin is an error or an allowed use of an older model.

**Stopping point.** After R1–R6, stop. Left as they are, for this purpose: `utils/curriculum.py`, `utils/sampling_strategies.py`, `utils/volume_handler.py` (no month-based slice is added; R1 cuts the DataFrame by month number, so no position arithmetic remains on the training path), `utils/utils_orchestration.py`, `utils/config_initializer.py`, and all of `training_engine.py` except two lines.

### 3.3 Question (b): the candidate checks

"2026-01-28" means commit `5851a9c`. Facts about that commit, all Checked with `git show`, `git grep` and `git ls-tree`: it changed 9 files, none on the training path; the cut was `views_vol[:-config["time_steps"]]` at `utils/utils.py:631`; no file in `views_hydranet/` read a partition table; `num_windows = 12` was typed in; the repository had 19 files under `tests/` and no `.github/` folder, so **no CI existed to run any check**. Today CI runs `pytest tests/` on pushes and pull requests to `main` and `development` only (`.github/workflows/ci.yml:3-7`), so a research branch is checked only when a pull request is opened.

| # | Candidate | What it asserts | Where it runs | Cost to write / to keep | Would it have failed on 2026-01-28? | Verdict |
|---|---|---|---|---|---|---|
| A | Import rule (import-linter) | Module X does not import module Y. | CI, new step | New dev dependency, a `[tool.importlinter]` section of about 10 lines, a CI step. Keep: edit on every folder move. | **No.** The commit added one downward import. The defect was an absent dependency; an import rule can only forbid a present one. | Reject for #695. See "what exists" below. |
| B1 | Trained months equal the table's training range | Run the real manager training path on a small synthetic frame; the months handed to training are exactly train start … train end. | pytest | About 40 lines / low | Not *at* that commit: training did not change. It would have failed from the day it was written with a test set longer than the forecast (the mismatch dates from 2025-01-07; Read, part 0). | Covered by B2. |
| B2 | No scored month is a trained month | Same frame through real training **and** real evaluation set-up: smallest scored month > largest trained month, and trained months equal the training range. | pytest | About 60–80 lines / low | **Yes.** With one origin: 0 shared months. With the 12 origins of that commit: 11 shared months (Checked: I ran the origin function as committed and applied the cut `[:-36]` by arithmetic, for frames 121–444 and 121–492; the test itself did not exist, so "would have failed" is Inferred). Condition: the test's frame must have a test set longer than the forecast. | **Adopt (R3).** |
| C | Only one module reads the table's month numbers | A syntax-tree test: `_partition_dict` and the keys `"train"`/`"test"` occur only in the manager. | pytest | About 30 lines / breaks on harmless renames | **No.** Zero modules read the table then (Checked; the name first appears in the manager on 2026-03-03, commit `290b2d3`). The check passes with zero readers. It passes today as well. | Reject. It guards against a second reader; #695 was a non-reader. |
| D | Months recorded in the saved model, compared at evaluation | Sidecar holds the last trained month; evaluation refuses if the first scored month is not later. | Every real evaluation run | About 5 lines to record, 10–20 to compare / low | **Yes, at run time**, on the first calibration evaluation after the commit, if the sidecar had existed (there was none at that commit; it first appears in `train_model.py` on 2026-04-20, `ffac63a`; Checked). The record alone fails nothing. | **Adopt the record (R4). Recommend the comparison (R5).** |
| E | Run-time check that the frame reaches the bound (Option A, step 4) | After the filter, the last month equals the bound. | Every run | 4 lines / low | No: training passed no bound. | Reject. views-pipeline-core already refuses a frame that does not cover the expected months exactly (`core_data_sniffer.py:142-167`, Checked). |

**What exists for import rules (Checked).**
- `pyproject.toml` has no `[tool.importlinter]` section. Its `[tool.*]` sections are the poetry dev group, ruff, pytest and mypy. There is no `.importlinter` file. `importlinter` and `grimp` are not installed in `views-hydranet-env`.
- `docs/ADRs/active/002_topology_and_dependency_rules.md` (2026-02-19) states a direction rule in prose: manager above train and inference, above utils, above the handler. No test names it.
- The rule holds today: nothing under `utils/`, `train/`, `architectures/`, `distributions/`, `body/` or `infrastructure/` imports `views_hydranet.manager`, and none of the lower folders imports `views_hydranet.train` (`command grep`).
- So a stated import rule exists, is unenforced, and is not broken. Enforcing it would catch nothing connected to #695. Whether it is worth one test is part 8's question, together with issue #687 (three files import `views_pipeline_core`: `hydranet_manager.py:19`, `train_model.py:25`, `data_fetcher.py:11-12`).

**The repository already writes structural tests** with Python's syntax tree, for example `tests/test_adr_008_fail_loud.py` (147 lines). No new tool is needed if one is ever wanted.

### 3.4 Question (d): which quality attributes matter here, and which tactics are worth their cost

**Matter for a one-person research codebase (Inferred from STANDARD.md and the sources' definitions).**
1. **Testability** in Bass's sense (p. 183): a wrong number should make a test fail. #695 is a failure of this attribute first.
2. **Modifiability** (Bass ch. 8): the next change to evaluation or to the table should need an edit in one place.
3. **Integrability** at one join only: the frame handed over by views-pipeline-core (Bass ch. 7).

**Do not matter here:** deployability, scalability, elasticity, availability and fault tolerance (*Hard Parts* pp. 49–58). The package runs as one process for one user. By that book's own measure it is one deployable unit, and nothing in chapters 2–3 argues for dividing it further.

| Tactic (source) | Verdict | Reason tied to this code |
|---|---|---|
| Redistribute responsibilities (Bass p. 122) | Accept: R1 | Two rules for one decision. |
| Split module (Bass p. 122) | Accept, as a deletion: R2 | The sampler's second job disappears; no new module. |
| Restrict communication paths / dependencies (Bass pp. 107, 124) | Accept as "do not hand over uncut data". Reject as import-layer enforcement. | The first removes the bug source; the second would have passed throughout. |
| Adhere to a local standard (Bass p. 107) | Accept | Cut by month number from the table, as the other three families do. |
| Abstract data sources (Bass p. 189) | Already in place | Tests can patch `DataFetcher` and feed a small real frame (Read, earlier reading §2.2). |
| Localize state storage (Bass p. 189) | Accept: R4 | The months a model trained on are stored nowhere today. |
| Executable assertion (Bass p. 190) | Accept one: R5 | Placed where two artefacts made at different times meet. |
| Limit structural complexity (Bass p. 190) | Accept as removal | Two silent special cases go: empty `steps` (H1b) and the missing-table fallback (H7b). |
| Holistic fitness function (*Hard Parts* p. 8; BEA ch. 2, file p. 30) | Accept: R3 | Each side was right alone; the pair was wrong. |
| Document the required side of an interface (Bass p. 218) | Accept: one sentence in R6 | The sampler's assumption about the frame was never written. |

---

## 4. What the sources suggest that we should NOT do here, and why

Each item adds machinery and removes no demonstrated bug source in this repository.

1. **import-linter, ArchUnit-style layer rules** (BEA ch. 4, file pp. 65–73; *Hard Parts* pp. 9–11; Bass pp. 128–129). Would not have failed on 2026-01-28. Adds a dependency, a config section and a CI step.
2. **Coupling and complexity metrics with thresholds** (BEA ch. 4, file pp. 58–67; Bass pp. 130–131, 191; *Hard Parts* pp. 50–51). They measure how many connections the code has. #695 was a wrong assumption inside an 8-line method in a 144-line file; no metric flags that.
3. **A wrapper, bridge, mediator, gateway or anticorruption layer** between views-pipeline-core and HydraNet (Bass pp. 107, 112–113, 223; BEA ch. 8, file p. 190). The manager is already the single point of contact for the table. A wrapper is a new class with the same one caller.
4. **A value type for the boundary**, or a `TrainingVolume` type (Bass p. 190 calls systematic assertions "a manual way to produce an 'extended' type"). CI runs no type checker (Checked: `ci.yml` has lint, test and build jobs only), so the guarantee would not be enforced. The earlier reading reached the same verdict.
5. **More deferred binding** (Bass p. 124): a config key that selects the cut rule, a strategy class, a plug-in. Two selectable rules for one decision is the defect itself. Bass's own cost test (p. 118) fails: the partition scheme has changed about three times in two years (Read, part 0).
6. **Specialized test interfaces, record/playback, sandboxes, dependency-injection frameworks, intercepting filters** (Bass pp. 188–194). Patching `DataFetcher` with a small frame already gives control and observation.
7. **Run-time monitors, chaos tests, canary releases, running old and new code side by side in production** (BEA ch. 4, file pp. 75–91). They are for services that answer users continuously. The comparison "old cut and new cut agree when the test set is as long as the forecast" is useful once, as a test case; that is part 7's.
8. **Dividing the package into separately deployed parts, or scoring its "quanta"** (*Hard Parts* ch. 2–3). No driver named there applies (p. 49).
9. **Cucumber, notebooks with a graph database, or a governance section in every ADR** to document checks (BEA ch. 4, file pp. 91–94). One sentence in a document that R6 already edits is enough.
10. **Formal mathematical documentation, a review board with a veto, a major restructuring** (Parnas pp. 283–285). Written for organisations with many maintainers.
11. **A check that the table itself is sane** (train end before test start) inside HydraNet. The table belongs to views-models, and views-pipeline-core already refuses an unsupported test length (Read, part 2 P3).
12. **A guard for short frames in `get_rolling_origin_indices`.** The upstream coverage check makes the case unreachable in a real run (Checked, `core_data_sniffer.py:142-167`).
13. **Re-laying out `utils/`** as part of this fix. It is real (61% of the lines; Read, part 2 d.4) and it is part 8's. R1–R6 do not depend on it.

---

## 5. Where the sources disagree with each other, or with Option A

**Between the sources.**
1. **What counts as an architecture check.** *The Hard Parts* (p. 8) says a test that needs domain knowledge is an ordinary test, not a fitness function. *Building Evolutionary Architectures* calls almost any automated objective check a fitness function. By the first definition, B2 and D are ordinary tests, and the honest answer to question (b) is: **no architecture check in the strict sense would have caught #695.** The checks that would are checks of behaviour. Consequence: do not build a separate "fitness function" framework or folder.
2. **One owner against duplication.** Parnas (p. 284) and Bass (p. 122) say put all knowledge of a decision in one module. BEA ch. 8 (file pp. 189, 200) and STANDARD.md ("WET before DRY") say duplication is often cheaper than coupling. They do not conflict here. Duplication is harmless when the copies change for different reasons. The sampler's rule and the table encode the same decision and must change together, so they are true duplication. The four copies of "how many origins" across two repositories (Read, part 2 H9, P4–P6) are left alone: joining them means cross-repository coupling, and views-pipeline-core refuses a changed shape before they can disagree.
3. **Documents against automation.** Parnas (pp. 282–283) trusts recorded decisions and reviews. BEA (file p. 73) says written rules are "read by no one". This repository's evidence fits neither cleanly: the rule *was* documented, in four places, faithfully, and the documents gave a wrong rule authority (Read, part 1 §2). What was never written was the *assumption* behind it. Hypothesis H2.

**With Option A.**
4. **Agreement on the owner and on the cut at ingestion.** Every source read here supports it.
5. **Option A's tests cover training alone.** Its T1–T8 would all stay green if evaluation changed again, for example if the number of origins were computed one too high. The defect was introduced by an evaluation-side commit that touched no training file (Checked). The sources ask for one check of the combination (*Hard Parts* p. 8; BEA file p. 193, "invariants at key integration points"). R3 adds the evaluation half to T1.
6. **Option A's run-time postcondition is already enforced upstream.** Row E in 3.3. The earlier reading asked to "confirm first that calibration and validation frames really reach 504 and 552"; views-pipeline-core's check confirms it in code.
7. **Option A records nothing in the artefact.** Bass's *localize state storage* and part 1's finding both point to R4. This is an addition, not a contradiction.
8. **A sequencing warning, not a disagreement.** Option A allows deleting `get_train_volume` in a later change. The subtraction must be removed in the same change as R1, or training loses 36 further months.

---

## 6. Open questions, as hypotheses with tests

| # | Hypothesis (Inferred) | Test that would settle it | Status |
|---|---|---|---|
| H1 | The 2026-01-28 change was made without the knowledge that training assumed "test set = forecast length", because that assumption existed only as a comment in a file the commit did not touch. | Read the issue, pull request and session text of that week for any mention of the training cut. If it was discussed and dismissed, H1 is false. | Consistent with the diff (9 files, none on the training path; Checked). Not settled. |
| H2 | Writing the rule into a test and a contract document on 2026-02-01 made the later audits less likely to question it (BEA file p. 199). | In the 2026-07-25 and 2026-08-15 dossiers, check whether the "no leakage" statement cites the contract document or the sampler test as evidence. If they cite only the config, H2 is not supported. | Not tested. |
| H3 | After R1 and R2, trained and scored months can overlap again only through a change to how origins are computed or to the table. | Part 9's independent attack; and one mutation run against R3: raise `num_windows` by one, expect R3 to fail. | Not run. |
| H4 | An import rule finds nothing related to #695, on today's tree or on `5851a9c`. | In a temporary environment, write ADR-002 as an import-linter contract and run it on both trees. Prediction: both pass. | Today's tree checked by `command grep` only. Tool run not done. |
| H5 | With 12 origins the leak was 11 months, and it became 12 when the origin count was first derived from the table. | Done for the first half (simulation of the committed function). For the second half, read the diff of `290b2d3` (2026-03-03), where `num_windows = 12` disappears and `_partition_dict` first appears (Checked by `git log -S` only). | Half settled. |
| H6 | In January 2026 the calibration frame ended at 492, not 444. | `git log -p` on `views-models/.../config_partitions.py` for January 2026. The June bump file gives "before: calibration_test [445, 492]" (Checked). | Not settled. It does not change the overlap count (11 either way, Checked). |
| H7 | Every forecasting model delivered so far stopped training 36 months before its last data month. | For new artefacts R4 states it. For old ones, recompute from run date and rule. One delivered run is confirmed (Read, part 0). | Open. |

---

## 7. Absent sources

**None of the named sources is absent.** All were found and read at the chapters listed:
- Bass, L., Clements, P., Kazman, R. (2021). *Software Architecture in Practice*, 4th ed. Addison-Wesley. ISBN 978-0-13-688609-9. Ch. 7, 8, 12, 15. (`incoming/`)
- Ford, N., Richards, M., Sadalage, P., Dehghani, Z. (2021). *Software Architecture: The Hard Parts*. O'Reilly. Ch. 1–3. (`incoming/`)
- Ford, N., Parsons, R., Kua, P., Sadalage, P. (2022). *Building Evolutionary Architectures*, 2nd ed. O'Reilly. ISBN 978-1-492-09754-9. Ch. 4, 8; one passage of ch. 2 (file p. 30). (`incoming/software_design/books/`)
- Parnas, D. L. (1994). Software Aging. *Proc. ICSE-16*, 279–287. (`papers/`)

**Limits.** BEA page numbers are PDF file pages. BEA ch. 2 was not read in full. *Hard Parts* ch. 13 (contracts) was not read; it is part 4's.

**Would help, not in the library (searched by file name). From memory, unverified:**
1. Garlan, D., Allen, R., Ockerbloom, J. (1995). Architectural Mismatch: Why Reuse Is So Hard. *IEEE Software* 12(6), 17–26. doi:10.1109/52.469757. On components that fail together because each makes unstated assumptions about the other.
2. Parnas, D. L. (1972). On the Criteria To Be Used in Decomposing Systems into Modules. *CACM* 15(12), 1053–1058. doi:10.1145/361598.361623. Cited by Bass p. 130 as the origin of information hiding.
3. Perry, D. E., Wolf, A. L. (1992). Foundations for the Study of Software Architecture. *ACM SIGSOFT SEN* 17(4), 40–52. doi:10.1145/141874.141884. Source of the terms architectural erosion and drift.
4. Lehman, M. M. (1980). Programs, Life Cycles, and Laws of Software Evolution. *Proc. IEEE* 68(9), 1060–1076. doi:10.1109/PROC.1980.11805.

---

## Appendix. Points that differ from the wave-1 reports

1. **Part 0 says the first 12 test months were trained on from 2026-01-28.** With the 12 origins typed into that commit, the count is **11** (Checked by running the committed `get_rolling_origin_indices` and applying the cut `[:-36]` by arithmetic). It is 12 with 13 origins.
2. **Part 0 gives the January 2026 training range as 121–408.** The June 2026 bump file records the table before the bump as calibration test 445–492 (Checked), which would give 121–456. Which applied in January is not settled (H6).
3. **File count.** `find views_hydranet -name "*.py"` gives **65** files, not 64. The line count agrees (17,448). The folder counts in part 2 d.4 sum to 64 because the top-level `views_hydranet/__init__.py` is in no subfolder.
4. **The earlier reading says CI runs "ruff and pytest only".** CI also has a build job for the wheel (Checked). It runs no type checker, as that reading says.
5. **Confirmed, not contradicted:** the table is read in exactly one place in `views_hydranet/` (`hydranet_manager.py:381-388`); the sidecar records no months; `_run_data_pipeline` is called only from the manager.
