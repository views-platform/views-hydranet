# Fixing the training/test boundary leak (#695): what the literature says, and a concrete plan

Date: 2026-12-12. Read-only research; no repo file was changed.

Labels used on every claim:
- **Checked**: I verified it in the repo code or environment in this session.
- **Read (source, location)**: I read it in the library PDF in this session (extracted with `pdftotext`).
- **Not in library, from knowledge**: not in the library; from my training knowledge. Reference given; verify before citing.
- **Inferred**: my own reasoning. Not a claim made by any source.

---

## 0. The code as it stands (what the recommendations below are measured against)

- **Checked.** `_train_model_artifact` (`views_hydranet/manager/hydranet_manager.py:264-301`) calls `self._run_data_pipeline(viz)` with no bound. The evaluation path (`_setup_evaluation`, around line 378-391) looks up `self._partition_dict[run_type]`, passes `partition_bound=test_end` and computes origins with `get_rolling_origin_indices`.
- **Checked.** `_run_data_pipeline(self, viz, partition_bound: int | None = None)` filters `df[df[time_col] <= partition_bound]` only when the bound is not `None` (line 183-185). It filters **after** `FeatureScaler.fit_transform` and **before** `VolumeHandler.from_df`.
- **Checked.** `FeatureScaler` transforms are stateless (`log1p`, `asinh`, `identity`, in `config_initializer.py:19-23`). So scaling before the cut does **not** leak statistics. This is one leak path that Huyen warns about (section 1), and it does not apply here.
- **Checked.** `VolumeSampler.get_train_volume()` (`utils/volume_sampler.py:58-65`) returns `handler.slice_time(0, total_t - len(steps))`, with a special case `if not steps: return self.handler`.
- **Checked.** `CurriculumLearner._calculate_subject_maxima` (`utils/curriculum.py:62-77`) counts non-zero months per cell over the **whole** `handler.data`. Months after the training end therefore feed the curriculum thresholds as well as the targets.
- **Checked.** The training engine builds both from the same handler: `VolumeSampler(handler, config)` and `CurriculumLearner(config, handler)` (`train/training_engine.py:1571-1577`). `seq_len` is taken from `sampler.get_train_volume().shape[0]`.
- **Checked.** `VolumeHandler.from_df` fills the time channel densely with absolute month ids (`volume_handler.py:238-241`), and `slice_time` keeps them. **A test can therefore read the true month of every training window directly from the data.** No index arithmetic is needed.
- **Checked.** The partition dict comes from `views-pipeline-core` (`managers/model/model.py:214`: `self._partition_dict = self._load_config("config_partitions.py", "generate")`). The model's `config_partitions.py` gives calibration train (121, 456) and test (457, 504), validation train (121, 504) and test (505, 552), and forecasting train (121, month_last).
- **Checked.** Existing tests **pin the bug**. `tests/test_volume_sampler.py::TestGreen::test_green_train_volume_excludes_horizon` asserts `train_vh.shape[0] == T - 3` (T minus `len(steps)`). `test_beige_empty_steps_returns_full_volume` pins the `steps=[]` special case.
- **Checked by reading, mutant not run.** `tests/test_data_pipeline_extraction.py::test_partition_bound_slices_df` asserts `(df_passed["month_id"] <= 5).all()` on months 1..10. A mutant that changes `<=` to `<` in the filter would leave months 1..4, which still satisfy `<= 5`. **That off-by-one mutant would survive this test.** It is UNRUN; I am reporting what the code says, not a run result.
- **Checked.** `hypothesis` and `mutmut` are **not installed** in `views-hydranet-env` (the import fails). CI (`.github/workflows/ci.yml`) runs `ruff` and `pytest` only. It does not run mypy, so type annotations are not enforced in CI. CI ignores the four `tests/test_falsification_*` files listed there.
- **Inferred, not run.** The same arithmetic applies to the other run types. If the validation frame ends at 552, training today ends at 516, so validation also trains on test months 505–516. If the forecasting frame ends at `month_last`, training today ends at `month_last − len(steps)`. A partition-based cut would then make forecasting models train on 36 more recent months than they do now. **That is a behaviour change to production forecasts, and it is Simon's decision** (see section 4.6).

---

## 1. Design: how to represent the boundary so it is a single source of truth and cannot be bypassed

### 1.1 What the literature says

**The defect is a named design smell: knowledge duplicated in two places.**
- **Read (Ousterhout 2018, *A Philosophy of Software Design*, ch. 5 §5.2 "Information leakage").** "Information leakage occurs when a design decision is reflected in multiple modules… Back-door leakage like this is more pernicious than leakage through an interface, because it isn't obvious." The remedy he gives is to reorganise "so that this particular piece of knowledge only affects a single class."
- **Inferred.** This is #695 exactly. The decision "the test period starts here" lives in the partition. `VolumeSampler` carried a private copy of it, "test length = `len(steps)`", that never appeared in any interface. When evaluation moved to 13 origins, the partition changed and the copy did not.
- **Read (Suryanarayana et al. 2014, *Refactoring for Software Design Smells*, §3.1 "Missing Abstraction").** The smell "arises when clumps of data or encoded strings are used instead of creating a class," and data and behaviour then get "spread across other abstractions." One cause he lists is "Lack of refactoring: as requirements change… entities that were earlier represented using… primitive types may need to be refactored."
- **Read (Evans 2003, *Domain-Driven Design*, ch. 9 "Explicit Constraints").** "Constraints… often emerge implicitly, and expressing them explicitly can greatly improve a design." He factors a rule into a method with "an intention-revealing name that makes the constraint explicit."

**Where the cut belongs: split before anything computes statistics.**
- **Read (Huyen 2022, *Designing Machine Learning Systems*, ch. 5, pp. 137–139, "Data Leakage").** Split time-correlated data by time. "Always split your data first before scaling… Some even suggest that we split our data before any exploratory data analysis and data processing." The same applies to any statistic computed over "entire data instead of just the train split."
- **Inferred.** The curriculum maxima are such a statistic. Cutting at ingestion fixes both the targets and the maxima with one change. Cutting inside `VolumeSampler` fixes only the targets.
- **Read (Ameisen 2020, *Building ML Powered Applications*, ch. 5 "Temporal data leakage").** "Once you are aware of it, temporal data leakage is usually easy to catch." **Inferred:** #695 shows the harder case. The split was correct once and was invalidated by a change somewhere else.
- **Checked (repo ADR-003, Law 5).** "Logic that changes cell values or row counts must never be 'bundled' into ingestion or structural bridges… must be… invoked explicitly by the `HydranetManager`." So the repo's own rule puts the cut in the manager, visible to a reader of the manager. It does not belong inside a sampler deep in the training engine.

**How the boundary should reach the code: an explicit parameter, not a lookup in shared configuration.**
- **Read (Fowler 2018, *Refactoring* 2e, "Replace Query with Parameter", p. 327).** When a function body references "something in the function's scope that I'm not happy with… a global variable," replace it with a parameter, "shifting the responsibility of resolving the reference to the caller." This buys "referential transparency" and makes code "easier to test and reason about."
- **Inferred.** `get_train_volume` reading `config["steps"]` is that kind of query. It is steered by an unrelated key in the shared config dict. ADR-036 (Checked) already names config-dict lookups as a Zero-Magic problem.
- **Read (Ousterhout 2018, ch. 7, "Pass-through variables").** A variable "passed down through a long chain of methods" forces "all of the intermediate methods to be aware of their existence."
- **Inferred.** Handing `train_end` to `VolumeSampler` would thread it through `train_model_artifact` → `training_loop` → `VolumeSampler` (and `CurriculumLearner`). Cutting once at the top avoids that.
- **Read (Fowler 2018, "Remove Flag Argument", p. 314)** and **Checked (repo ADR-000 §1.3, "Explicit over Shared: Prefer distinct, readable functions over polymorphic ones with complex flags").**
- **Inferred.** `partition_bound: int | None = None` acts as a hidden flag: "`None` means do not cut." The default is what let the training path call the pipeline without ever deciding on a bound. Removing the default makes every caller state its bound.

**Remove the special cases instead of guarding them.**
- **Read (Ousterhout 2018, ch. 10 §10.3 "Define errors out of existence" and §10.9 "Design special cases out of existence").** "The best way to do this is by designing the normal case in a way that automatically handles the special cases."
- **Inferred.** `if not steps: return self.handler` and `if partition_bound is not None:` are special cases. Once the handler arriving at the sampler is already cut, both disappear.
- **Read (§10.10 "Taking it too far").** "When something is important, it must be exposed." The bound is important, so it should appear at the call site, not be hidden.

**Value objects and "make illegal states unrepresentable".**
- **Read (Fowler 2018, "Replace Primitive with Object", p. 174).** Worth doing when logic about a primitive "can quickly end up being duplicated around the code base."
- **Read (Evans 2003, ch. 5 "Value Objects").** Objects that describe something without needing an identity.
- **Read (Ousterhout 2018, ch. 4 "Classitis").** "Classes are good, so more classes are better" is a mistake, because each small class adds an interface.
- **Not in library, from knowledge.** King (2019) "Parse, don't validate" and Minsky (2011) "make illegal states unrepresentable": construct a type whose only constructor enforces the invariant, so downstream code cannot receive an unvalidated value.
- **Not in library, from knowledge.** Percival & Gregory (2020), *Architecture Patterns with Python*: frozen dataclasses as value objects, and dependency injection from a single composition root.

**Contracts at runtime.**
- **Read (Evans 2003, ch. 10 "Assertions").** "State post-conditions of operations and invariants… If ASSERTIONS cannot be coded directly… write automated unit tests for them."
- **Read (McConnell 2004, *Code Complete* 2e, §8.5 "Barricade Your Program", pp. 203–204).** "Routines that are outside the barricade should use error handling… Routines inside the barricade should use assertions… If one of the routines inside the barricade detects bad data, that's an error in the program rather than an error in the data."
- **Read (Bass, Clements & Kazman 2021, *Software Architecture in Practice* 4e, ch. 12, pp. 188–190, "Executable assertions").** Assertions "increase the system's observability" and "effectively embed the test oracle in the code."

### 1.2 Three concrete options compared on this code

**Option A: cut once, at ingestion, in the manager (recommended).**
- `_train_model_artifact` looks up `train_end = partition["train"][1]` and calls `_run_data_pipeline(viz, partition_bound=train_end)`. The filter that already exists does the cut.
- `partition_bound` becomes a required keyword argument with no default. The forecast path writes `partition_bound=None` explicitly; that path is out of scope here.
- `VolumeSampler.get_train_volume` stops subtracting `len(steps)`. Either it is deleted and callers use `sampler.handler`, or it returns the handler unchanged. Deleting is cleaner (see 4.1).
- A short postcondition sits next to the filter (section 4.1).
- Effects:
  - Targets and curriculum maxima are fixed together. Nothing in the training engine learns about partitions.
  - The lookup sits beside the evaluation path's lookup in the same file.
  - About 15 production lines change, in 2 files. No new class. No new shared module.
  - **Inferred:** it fits Huyen (split first), ADR-003 Law 5 (the manager makes the cut), Ousterhout (one owner of the knowledge, no pass-through variable) and Fowler (no flag default).
- Risks:
  - The eval path and the train path both look up the partition. A small private helper `_partition_for_run_type()` that fails loud on a missing key removes that duplication. It is also the place to replace today's silent `getattr(self, "_partition_dict", {}).get(run_type)` fallback on the eval path. That fallback is the same "no partition, so use all data" behaviour.

**Option B: a `TimePartition` value object (frozen dataclass), parsed once from the dict.**
- It would hold `train=(start, end)` and `test=(start, end)`, validate `train_end < test_start` in `__post_init__`, and provide `num_windows(steps)`. It would be passed to the pipeline and to evaluation.
- Pros:
  - Validates the partition once ("parse, don't validate").
  - Gives the rolling-window arithmetic one home.
- Cons:
  - **Inferred:** it addresses the wrong failure. #695 was not caused by an invalid partition. It was caused by a code path that never consulted the partition. A value object that nobody is forced to pass does not prevent that.
  - It adds a class and a module location. The owner forbids a utils dumping ground, so it would need a principled home.
  - The partition is produced in another repo (views-pipeline-core). The value object would sit at a cross-repo boundary that hydranet does not own.
  - **Read (Ousterhout ch. 4):** classitis risk.
- Verdict, **Inferred:** worth it later only if partition arithmetic starts repeating. One candidate: `num_windows` is computed in hydranet, while `base_origin = test[0] - 1` is computed in pipeline-core (Checked).

**Option C: inject the boundary into `VolumeSampler` (and `CurriculumLearner`), or make a `TrainingVolume` newtype.**
- `VolumeSampler(handler, config, train_end_month)` slices by month id. Alternatively, `training_loop` accepts only a `TrainingVolume` whose sole constructor cuts at `train_end`. That second form is the strongest version of "impossible to bypass".
- Cons:
  - The cut would happen in two classes, or the newtype would need wrapping and unwrapping. That re-creates the duplication Ousterhout warns about.
  - It threads a pass-through variable through two layers.
  - **Checked + Inferred:** CI runs no type checker, so a newtype's guarantee is not enforced in this repo. Python does not check annotations at run time.
- Verdict, **Inferred:** most machinery for the least extra protection.

**Why Option A is "impossible to bypass" enough.**
- **Inferred.** Every training run passes through `_train_model_artifact` → `_run_data_pipeline` (Checked: it is the only call site that builds the training handler).
- Bypassing the cut would need one of three code changes: deleting the argument (now a `TypeError`, because there is no default), passing a different number (killed by test T1), or adding a second cut downstream (killed by tests T2/T3).
- These are regressions in the code. Tests catch those. A runtime guard is needed only for a different failure: **the data not reaching `train_end`** (section 4.1). Tests run on synthetic data and cannot see that.

---

## 2. Testing: what kind of tests catch this class of bug

### 2.1 What the literature says

**Test the property, not the method that implements it.**
- **Read (Martin 2017, *Clean Architecture*, ch. 28 "The Test Boundary").** "Structural coupling is one of the strongest, and most insidious, forms of test coupling… a test class for every production class, and a set of test methods for every production method."
- **Inferred.** `test_green_train_volume_excludes_horizon` is structurally coupled to `get_train_volume`, and it asserted the implementation's formula (T − `len(steps)`), not the requirement. A test of the requirement ("no target month is after the partition's training end") would not care which class does the cut. It would have failed when evaluation changed.
- **Read (Meszaros 2007, *xUnit Test Patterns*, ch. 5, pp. 40–41, "Use the Front Door First").** Prefer "round-trip tests… through its public interface" with State Verification. "Overuse of Behavior Verification and Mock Objects can result in Overspecified Software." If a dependency must be replaced, "using a Fake Object is preferable because it encodes fewer assumptions."
- **Read (ch. 11, Test Spy).** A Test Spy records calls for later assertion. It is the right tool to observe the handler the manager hands to `train_model_artifact`, which is an indirect output.
- **Checked.** The repo already shows that the mock-heavy style hides defects of this shape. The manager's own comment at `hydranet_manager.py:207-211` says a broken forecast check "went unseen because the test covering it mocks DataSniffer and only asserts the flag was passed."
- **Read (Breck et al. 2017, "The ML Test Score", §IV).** For ML code, "make assertions that specific subcomputations of the algorithm are correct, e.g. that a specific part of an RNN was executed exactly once per element of the input sequence." Integration-test the pipeline "with a subset of training data." Avoid "golden tests."
- **Inferred.** Here, that means asserting exactly which months are used as targets, on a small real volume.

**A regression test, and why the original suite could not see the bug.**
- **Read (Beck 2002, *TDD by Example*, ch. 26, "Regression Test").** "Write the smallest possible test that fails… think about how you could have known to write the test in the first place."
- **Read (ch. 28, "Triangulate").** "Abstract only when you have two or more examples."
- **Inferred.** This is why #695 was invisible. In the one-origin era, test length and `len(steps)` were equal in every example, so a test could not tell "cut at the partition" from "cut at `len(steps)`". **The fixture must make every candidate cut point a different number** (section 4.2).
- **Read (Fowler 2018, ch. 4 "Building Tests").** "When you get a bug report, start by writing a unit test that exposes the bug." "Think of the boundary conditions under which things might go wrong and concentrate your tests there."
- **Read (McConnell 2004, ch. 22 "Boundary Analysis", pp. 513–514).** "Saying num – 1 when you mean num and saying >= when you mean > are common mistakes." It takes three cases (just below, at, and just above the boundary) "to ensure that none of the common mistakes has been made."
- **Inferred.** So assert **equality** of the last training month with `train_end`. A `<=` check accepts an off-by-one cut. The existing `test_partition_bound_slices_df` is an example of that weakness.

**The tests that pinned the bug.**
- **Read (Feathers 2004, *Working Effectively with Legacy Code*, ch. 13).** "Characterization tests record the actual behavior… It could be a bug… mark it as suspicious." "If the system has been deployed, you need to examine the possibility that someone is depending on that behavior."
- **Inferred.** `test_green_train_volume_excludes_horizon` is a characterization test of the bug. It must be inverted or deleted in the same change, not left green next to the new tests. The "someone depending on it" in this case is every published calibration score.

**Combinations, not parts.**
- **Read (Ford, Parsons, Kua & Sadalage 2022, *Building Evolutionary Architectures* 2e, ch. 2 "Atomic Versus Holistic").** Holistic fitness functions "ensure that combined features that work atomically don't break in real-world combinations."
- **Inferred.** #695 is a holistic failure. The sampler was right for its assumption, and evaluation was right on its own; only together did they leak. One test should cover the combination: manager, then pipeline, then training loop.

**Property-based tests versus parametrised tests.**
- **Read (Anaya 2018, *Clean Code in Python*, ch. 8, p. 248).** Hypothesis "find[s] counter examples for our code… makes us think harder about our unit tests."
- **Read (Nelson 2024, *Software Engineering for Data Scientists*, testing chapter).** Recommends Hypothesis for finding edge cases.
- **Not in library, from knowledge.** Claessen & Hughes 2000 (QuickCheck); MacIver et al. 2019 (Hypothesis).
- **Inferred.** The property is a single filter with one boundary in one dimension. A small `pytest.mark.parametrize` grid that deliberately separates the candidate cut points covers it fully. Hypothesis would add a new dev dependency (Checked: not installed). That is new tooling, for a search space a grid already covers. **Recommendation: parametrise; do not add Hypothesis for this fix.**

**Runtime contract or unit test?**
- **Read (McConnell §8.5).** Data from outside the barricade gets error handling; code inside gets assertions or tests.
- **Read (Evans ch. 10).** Code the post-condition as an assertion, or as a unit test if it cannot be coded directly.
- **Inferred split for this code:**
  - **Code regressions** (wrong bound, off-by-one, a re-added cut) are caught by **unit tests**. A permanent runtime guard against them would be the kind of "permanent guard in a shared file" the owner rejects.
  - **Data conditions** (the fetched frame ends before `train_end`, so the `<=` filter silently trains on less) can only be caught **at run time**. ADR-003 Law 1 (Checked) lists "Silent truncation (e.g., evaluation ignoring months if history ends prematurely)" as prohibited. That earns one local check, beside the filter.

**Khorikov.**
- **Not in library, from knowledge.** Khorikov 2020, *Unit Testing Principles, Practices, and Patterns*: four pillars (protection against regressions, resistance to refactoring, fast feedback, maintainability). He prefers output-based and state-based tests to communication-based ones, and mocks only for unmanaged out-of-process dependencies. This agrees with Meszaros above: use a real small `VolumeHandler`, and fake only the data fetch.

### 2.2 Test doubles versus real small volumes, for this repo
- **Checked.** Real small volumes are cheap here. `tests/test_volume_sampler.py` builds a real `VolumeHandler` (T=10, 8×8). `tests/test_lifecycle_integration.py` runs the real `training_loop` with `tests.conftest.TinyModel`, and runs the real `_run_data_pipeline` with only `DataFetcher` patched.
- **Inferred.** So the recommended tests fake only the data source and use a spy at the point of observation. Bass et al. ch. 12 (Read) calls the first tactic "Abstract data sources: …point your test system at… files of test data… without having to change your functional code."
- **Inferred.** Where existing tests mock `VolumeSampler` (`test_train_loop.py:193,247`, `test_degenerate_configs.py:133`, `test_optimization_gate.py:117`), a bare `MagicMock` invents any attribute you ask for. If `get_train_volume` is deleted, those mock lines stay green and become dead text. Use `create_autospec(VolumeSampler, instance=True)` so they fail loudly.

---

## 3. Mutation testing

### 3.1 What the literature says
- **Read (Jia & Harman 2009, "An Analysis and Survey of the Development of Mutation Testing", CREST TR-09-06; published as IEEE TSE 37(5), 2011).**
  - Mutation testing rests on two hypotheses. The **Competent Programmer Hypothesis**: programs are "close to the correct version." The **Coupling Effect**: "test data that distinguishes all programs differing from a correct one by only simple errors is so sensitive that it also implicitly distinguishes more complex errors." In Offutt's experiments, tests that killed first-order mutants "killed over 99% 2nd-order and 3rd-order mutants."
  - The **mutation score** is "killed mutants over the total number of non-equivalent mutants."
  - **Equivalent mutants** cannot be detected automatically in general, because program equivalence is undecidable.
  - **Selective mutation**: Offutt et al. found five key operators (ABS, UOI, LCR, AOR, ROR) that "achieved 99.5% mutation score."
- **Read (Petrović & Ivanković 2018, "State of Mutation Testing at Google", ICSE-SEIP, doi:10.1145/3183519.3183521).**
  - **Diff-based:** only lines changed in the diff and covered by tests are mutated.
  - **At most one mutant per line.**
  - **Arid lines are suppressed** (logging, non-functional code), because "developer attention is a valuable resource."
  - Operators used: AOR, LCR, ROR, SBR (statement block removal) and UOI. ABS was dropped as "predominantly not useful… on time-and-count related expressions that are positive."
  - Results are surfaced in code review. Reported usefulness rose "from 20% to 80%" once arid mutants were suppressed.
- **Read (Adkins et al. 2020, *Building Secure and Reliable Systems*, ch. 13).** "A reviewer may notice that although new tests accompany a change, the tests may pass even if the new code is removed or inactive." The manual check is to replace a condition with `if (true)` or `if (false)` and see whether any new test fails.
- **Read (Fowler 2018, ch. 4).** "I like to see every test fail at least once when I write it. My favorite way of doing that is to temporarily inject a fault into the code." The best measure of a suite is "how confident are you that if someone introduces a defect into the code, some test will fail?"
- **Read (Anaya 2018, ch. 8, pp. 248–250).** Demonstrates the Python tool `mutpy` (ROR mutant), and notes the cost: "it requires multiples runs of different versions of the code."
- **Not in library, from knowledge.** Papadakis, Kintis, Zhang, Jia, Le Traon & Harman 2019, "Mutation Testing Advances: An Analysis and Survey", *Advances in Computers* 112, doi:10.1016/bs.adcom.2018.03.015. It warns that redundant ("subsumed") and trivial mutants inflate mutation scores. It recommends reasoning about a small set of subsuming mutants rather than raw counts.
- **Not in library, from knowledge.** Just et al. 2014 (FSE, doi:10.1145/2635868.2635929). About three quarters of real faults were coupled to common mutants. The rest needed domain-specific changes. **Inferred consequence:** the most important mutants here are domain mutants, "use `steps` instead of the partition" and "use the test key instead of the train key". These are not in any classical operator list and must be written by hand.
- **Not in library, from knowledge.** mutmut and cosmic-ray (Python tools).
  - mutmut can restrict which source paths are mutated through its config.
  - cosmic-ray uses a TOML config (module path plus test command) and a session database (`cosmic-ray init` / `exec` / `cr-report`).
  - Both re-run the test command once per mutant.
  - I have not verified current CLI details. Check the docs before use.

### 3.2 The repo's own procedure, and how it applies
- **Read (`~/.claude/skills/falsify/references/guard_mutations.md`).** Guard mode mutates **production** code to try to break a **guard** (a test). Rules that apply here:
  - **G1 – the auditor must not be the author.** Run it in a subagent that receives only the tests and the production code: no plan, no issue text, no reasoning. Otherwise mark every verdict `UNVERIFIED (not independent)`.
  - **G2 – the scope is the branch diff,** not the repository. This matches Petrović's diff-based approach.
  - **G4 – write the mutations and a caught/survives prediction before running anything.**
  - **G5 – a mutation not run is `UNRUN`, never "caught".**
  - **G6 – revert everything, then confirm the tree is clean.**
  - **G7 – verdict per guard:** DECORATIVE / WEAK / HOLDS / UNVERIFIED.
  - **Anti-pattern:** "Building a mutation framework. Reverting the fix and re-running the guard is a two-minute manual check."
- **How M1–M7 map onto this fix (Inferred):**
  - **M1 (vacuous):** the `<=` assertion in `test_partition_bound_slices_df`.
  - **M2 (tests the stub):** a manager test whose fake `VolumeHandler` never carries real month ids.
  - **M3 (source text):** do not assert on `inspect.signature` text. Call the function without the argument and expect `TypeError`.
  - **M4 (declaration):** nothing verifies the partition dict itself (`train_end < test_start`). That dict is owned by views-models and views-pipeline-core, so it is out of scope. Say so in the PR.
  - **M5 (author's enumeration):** the mutant list below is mine. The independent auditor must add its own.
  - **M6 (never runs):** new tests must **not** go in a `tests/test_falsification_*` file that CI ignores (Checked: four such files are ignored). Check that `pytest.importorskip("views_pipeline_core")` does not skip them in CI.
  - **M7:** the postcondition's error message must name both months and the run type, and must point to the data, not to the code.
- **Read (repo memory `feedback_commit_before_mutation_testing.md`).** Commit before running the battery. The revert command `git checkout -- <file>` also destroys uncommitted work in that file. This has happened twice.
- **Conclusion (Inferred):** no mutmut, no cosmic-ray. About 13 hand-written mutants, applied one at a time to the 2 changed production files, each followed by the 2–3 targeted test files. That is minutes of work, and it follows the repo's own procedure, Google's diff-scoped practice and selective mutation. An optional one-off mutmut run in a throwaway venv, never added to dependencies, could serve as a second opinion. It is not needed.

---

## 4. Concrete recommendation for this code

### 4.1 The design (Option A)

**Production changes (Inferred design; line references Checked):**
1. **`hydranet_manager.py`, add a private `_partition_for_run_type(self) -> dict`.**
   - It returns `self._partition_dict[self.configs["run_type"]]`.
   - It raises a `ValueError` (logged, then raised, per ADR-003's double-lock) when the attribute or the key is missing.
   - Both `_train_model_artifact` and the non-forecast branch of `_setup_evaluation` use it. That removes today's silent `getattr(..., {}).get(run_type)` fallback, which quietly evaluated with one window and no bound.
2. **`_train_model_artifact`:** `train_end = self._partition_for_run_type()["train"][1]`, then `self._run_data_pipeline(viz, partition_bound=train_end)`. Add a one-line comment saying the training end comes from the partition and is independent of `steps` (#695).
3. **`_run_data_pipeline(self, viz, *, partition_bound: int | None)`:** no default, keyword-only. The forecast branch passes `partition_bound=None` explicitly. That keeps it out of scope while making the choice visible at the call site.
4. **Postcondition next to the filter**, inside `if partition_bound is not None:`, after the filter: if `df[time_col].max() != partition_bound`, log and raise a `ValueError`. The message names the bound, the last month present and the run type. This catches a frame that ends early (silent truncation, prohibited by ADR-003). It also fails loud if the filter is ever removed while the data extends past the bound.
   - **Caveat (Inferred):** this check applies to the eval path too. Confirm first that calibration and validation frames really reach 504 and 552; otherwise this change will start failing evaluation runs that currently pass silently.
   - If the owner considers the check not worth its overhead, it can be dropped. Tests T1–T3 still catch every code regression without it.
5. **`volume_sampler.py`:** delete `get_train_volume`, including its `steps` special case. `get_batch` uses `self.handler`, and the training engine takes `seq_len` from `handler.shape[0]`. If deletion is too wide for one PR, make it `return self.handler`, and file an issue to remove it later.
6. **Docs:**
   - `docs/CICs/VolumeSampler.md` §3: remove "Training Volume Preparation". State that the sampler trains on every month of the handler it receives, and that the manager makes the cut.
   - `docs/CICs/VolumeHandler.md:79`: fix the stale `slice_time(0, total_t - len(steps))` example.
   - `docs/CICs/HydranetManager.md`: state that the training handler ends at the partition's training end.
   - A short amendment to ADR-011 (training topology) recording where the cut lives and why. A new ADR is not needed.
   - `CurriculumLearner` needs **no code change**. It now receives a handler that is already cut.

### 4.2 The fixture: make every wrong answer a different number
- **Inferred, from Beck's Triangulate and McConnell's boundary analysis.** Use synthetic months 1..40 on a small grid, with partition train (1, 20) and test (21, 32), and `steps` of length 5.
- Every plausible wrong cut then lands on a distinct month:

| Candidate cut | Month |
|---|---|
| Correct: training end | **20** |
| Off-by-one low | 19 |
| Test start | 21 |
| Test end minus steps | 27 |
| Test end (eval bound) | 32 |
| Frame minus steps (the old formula) | 35 |
| Whole frame | 40 |

- No 36, 48 or 13 appears anywhere, as the owner requires.
- Add one deliberately coincident parametrisation, with test length equal to `steps`. It shows that the coincident case is exactly where the old code looked correct. It cannot kill mutants, and the test should say so in a comment.

### 4.3 The tests

All are new, in a normal (CI-run) test file such as `tests/test_training_partition_boundary.py`, plus edits to `tests/test_volume_sampler.py` and `tests/test_data_pipeline_extraction.py`. "Kills" refers to the mutant IDs in 4.4.

| # | Test name | Level, and doubles used | What it asserts | Kills |
|---|---|---|---|---|
| T1 | `test_training_handler_ends_exactly_at_partition_train_end` (parametrised over the grid in 4.2) | `_train_model_artifact` with the real `_run_data_pipeline` and real `VolumeHandler.from_df`. Fake `DataFetcher` returns the synthetic frame. `train_model_artifact` replaced by a **Test Spy** that records the handler. `ConfigInitializer` and preflight patched as in existing tests. | Months in the recorded handler's time channel are exactly `range(train_start, train_end + 1)`, compared with `np.array_equal` on the unique month values. | MU1, MU2, MU3, MU4, MU5, MU12 |
| T2 | `test_every_training_target_month_is_within_the_training_partition` | Real `training_loop` with `TinyModel` (the pattern in `test_lifecycle_integration.py`), given the handler T1's path produces, 1 lesson × 2 windows. A spy wraps `training_engine.train` and records each `sample_handler`. | The union of target months, `window months[1:]`, equals `{train_start+1 … train_end}`. No month after `train_end` appears, and none is dropped. This is the holistic test (Ford), and the closest to the owner's requirement. | MU6, MU7, and every manager mutant when chained after T1's path |
| T3 | `test_sampler_windows_span_every_month_of_the_handler` (replaces `test_green_train_volume_excludes_horizon` **and** `test_beige_empty_steps_returns_full_volume`) | Real `VolumeHandler` and real `VolumeSampler`, as in the existing fixture. | `window.data[:, 0, 0, time_idx]` equals the handler's month vector exactly, for `steps` of length 0, 3 and 7. The window's T dimension equals the handler's. | MU6 (old subtraction re-added), MU7 (wrong axis), MU8 (start index off by one) |
| T4 | `test_curriculum_maxima_ignore_months_after_train_end` | Same setup as T1. The synthetic frame has a burst of events in **only** test months (for example months 21–32, in every cell). | `CurriculumLearner(config, spied_handler).subject_maxima` equals the maxima computed by hand from months ≤ `train_end`. **Inferred:** in Option A this partly overlaps T1, but it pins the second leak (curriculum statistics) as a stated requirement. Meszaros's "Minimize Test Overlap" (Read, ch. 5) argues for dropping it; keep it only if the owner wants that leak named in its own test. | MU1, MU9 |
| T5 | `test_pipeline_fails_loud_when_data_ends_before_the_bound` | `_run_data_pipeline` with real `VolumeHandler`, synthetic frame ending at month 18, bound 20. | Raises `ValueError`, and the message contains `20` and `18`. (Beige team.) | MU10, MU11 |
| T6 | `test_training_fails_loud_without_a_partition_for_the_run_type` | `_train_model_artifact` with `_partition_dict` missing the run type, and once with the attribute absent entirely. | Raises before any data fetch; the fake `DataFetcher` is never constructed. | MU9 |
| T7 | `test_run_data_pipeline_requires_an_explicit_bound` | Call `_run_data_pipeline(viz)` without the keyword. | Raises `TypeError`. A behavioural call, not an inspection of source text (avoids M3). | MU12 |
| T8 | strengthen the existing `test_partition_bound_slices_df` | Unchanged setup. | `set(df_passed["month_id"]) == set(range(1, 6))` instead of `(… <= 5).all()`. | MU5 (currently survives, by reading) |

Also:
- Convert the `VolumeSampler` mocks in `test_train_loop.py`, `test_degenerate_configs.py` and `test_optimization_gate.py` to `create_autospec`.
- Delete their `get_train_volume` lines.
- Fix the comment at `test_volume_sampler.py:384` ("minus horizon steps").

### 4.4 The mutation plan (guard mode, manual, scoped to the diff)

**Before starting:** make a WIP commit, and confirm `git status --short` is empty (repo memory). Run the battery from an **independent subagent** that receives only the diff's test files and the two production files (G1).

The mutants (Inferred list). Classical operator names follow Jia & Harman / Petrović:

| ID | Mutation (file: change) | Kind | Expected killer |
|---|---|---|---|
| MU1 | manager: drop `partition_bound=train_end` from the training call (the original bug) | SBR / domain | T1, T2, T4. Also `TypeError` via the required argument. |
| MU2 | manager: `["train"][1]` → `["test"][1]` | domain (wrong key) | T1 |
| MU3 | manager: `["train"][1]` → `["test"][0]` | domain, off-by-one at the boundary | T1 |
| MU4 | manager: `train_end` → `train_end - 1` | AOR / CPH | T1 |
| MU5 | pipeline: `<=` → `<` in the filter | ROR | T1, T8 |
| MU6 | sampler: re-introduce `slice_time(0, T - len(steps))` (cuts twice) | domain | T2, T3 |
| MU7 | sampler or slice: slice the `H` axis instead of `T` | domain (wrong axis) | T3 |
| MU8 | sampler: `slice_time(1, T)` | AOR, off-by-one at the start | T2, T3 |
| MU9 | helper: replace the fail-loud lookup with `getattr(self, "_partition_dict", {}).get(run_type)` and return the full frame on `None` | domain (silent fallback) | T6 |
| MU10 | pipeline: delete the postcondition | SBR | T5 |
| MU11 | pipeline: postcondition `!=` → `>` (catches overshoot only, not truncation) | ROR | T5 |
| MU12 | pipeline: restore `partition_bound: int \| None = None` | domain (flag default) | T7 |
| MU13 | manager: `train_end = test_end - len(config["steps"])` (the old bug written in the new shape) | domain | T1, only on the non-coincident grid points; equivalent on the coincident point, by design |

**Procedure per mutant (G4–G6):**
1. Write the prediction first.
2. Apply the mutant with one Edit.
3. Run only `pytest -x tests/test_training_partition_boundary.py tests/test_volume_sampler.py tests/test_data_pipeline_extraction.py` through `conda run --no-capture-output -n views-hydranet-env`.
4. Record killed or survived.
5. Revert with `git checkout -- <file>`.
6. At the end, run `git status --short` and confirm it is empty.

**Then:**
- The auditor adds its own mutants (M5). Expect at least one I did not think of.
- **Delete-the-fix check (M1, DECORATIVE):** revert the whole production diff and confirm that T1–T7 all fail. This is the "remove the new code" check in Adkins and Fowler.
- **Report:** list every survivor by name. Do not report a percentage alone (guard_mutations anti-pattern). `HOLDS` means only "withstood these mutants".

### 4.5 What this does not cover (Inferred; each should be filed as a tracked item, not dropped)
- **The lower bound.** The filter applies only `<= train_end`. Whether training should also start at `train_start` (121) is not addressed, and I did not check where the frame starts.
- **The partition values themselves.** Nothing checks that `train_end < test_start`, or that the forecasting test range has the right length. That would be an M4 case, and it is owned by views-models and views-pipeline-core.
- **Results already published.** Every calibration and validation score produced before the fix was evaluated on months the model trained on. **Read (Feathers ch. 13):** check who depends on the old behaviour before changing it.

### 4.6 One decision that belongs to Simon (Inferred)
- Under Option A, **forecasting** training would follow the partition (121, `month_last`). If the forecasting frame ends at `month_last`, production forecasts would train on `len(steps)` more recent months than today. That is correct by the partition's own definition, but it changes production models.
- A fallback that keeps forecasting unchanged would be "partition-based cut for calibration and validation, explicit `None` for forecasting". It would leave the forecasting path with the same `steps`-derived cut.

---

## 5. Sources

### In the library, read this session
- Ousterhout 2018, *A Philosophy of Software Design*: ch. 4 (classitis), ch. 5 §5.2–5.3, ch. 7 (pass-through variables), ch. 10 §10.3, §10.9, §10.10.
- Fowler 2018, *Refactoring* 2e: ch. 4; Replace Primitive with Object (174); Remove Flag Argument (314); Replace Query with Parameter (327).
- Evans 2003, *Domain-Driven Design*: ch. 5 Value Objects, ch. 9 Explicit Constraints, ch. 10 Assertions.
- Suryanarayana, Samarthyam & Sharma 2014, *Refactoring for Software Design Smells*: §3.1.
- McConnell 2004, *Code Complete* 2e: §8.5, ch. 22 Boundary Analysis.
- Bass, Clements & Kazman 2021, *Software Architecture in Practice* 4e: ch. 12 testability tactics.
- Ford et al. 2022, *Building Evolutionary Architectures* 2e: ch. 2.
- Martin 2017, *Clean Architecture*: ch. 28.
- Meszaros 2007, *xUnit Test Patterns*: ch. 5, ch. 11.
- Beck 2002, *TDD by Example*: ch. 26, ch. 28.
- Feathers 2004, *Working Effectively with Legacy Code*: ch. 3, ch. 13.
- Huyen 2022, *Designing Machine Learning Systems*: ch. 5, pp. 137–139.
- Ameisen 2020, *Building ML Powered Applications*: ch. 5.
- Breck et al. 2017, ML Test Score.
- Jia & Harman 2009 (TR-09-06).
- Petrović & Ivanković 2018.
- Adkins et al. 2020: ch. 13.
- Anaya 2018: ch. 8.
- Nelson 2024: testing chapter.

**Searched, nothing relevant found:**
- Hyde, *Write Great Code* vols. 1–2: no material on boundaries or off-by-one in this sense.
- Gorton, *Foundations of Scalable Systems* and *Software Architecture: The Hard Parts*: only passing mentions of mutation or property testing.

### Useful sources missing from the library (not in library; references from knowledge, verify before citing)
1. Khorikov, V. (2020). *Unit Testing Principles, Practices, and Patterns*. Manning. ISBN 9781617296277.
2. Percival, H. & Gregory, B. (2020). *Architecture Patterns with Python*. O'Reilly. ISBN 9781492052203. Free online: https://www.cosmicpython.com
3. Papadakis, M., Kintis, M., Zhang, J., Jia, Y., Le Traon, Y. & Harman, M. (2019). Mutation Testing Advances: An Analysis and Survey. *Advances in Computers* 112, 275–378. doi:10.1016/bs.adcom.2018.03.015
4. Jia, Y. & Harman, M. (2011). An Analysis and Survey of the Development of Mutation Testing. *IEEE TSE* 37(5), 649–678. doi:10.1109/TSE.2010.62. The library holds the 2009 technical report.
5. Just, R. et al. (2014). Are Mutants a Valid Substitute for Real Faults in Software Testing? *FSE 2014*. doi:10.1145/2635868.2635929
6. Petrović, G., Ivanković, M., Fraser, G. & Just, R. (2021). Practical Mutation Testing at Scale: A view from Google. *IEEE TSE*. doi:10.1109/TSE.2021.3107634
7. Petrović, G., Ivanković, M., Fraser, G. & Just, R. (2021). Does Mutation Testing Improve Testing Practices? *ICSE 2021*. doi:10.1109/ICSE43902.2021.00085
8. Claessen, K. & Hughes, J. (2000). QuickCheck. *ICFP 2000*. doi:10.1145/351240.351266
9. MacIver, D. R., Hatfield-Dodds, Z. et al. (2019). Hypothesis: A new approach to property-based testing. *JOSS* 4(43), 1891. doi:10.21105/joss.01891
10. King, A. (2019). Parse, don't validate. https://lexi-lambda.github.io/blog/2019/11/05/parse-don-t-validate/
11. Minsky, Y. (2011). Effective ML. Jane Street blog: "make illegal states unrepresentable".
12. Wlaschin, S. (2018). *Domain Modeling Made Functional*. Pragmatic Bookshelf. ISBN 9781680502541.
13. Kaufman, S., Rosset, S., Perlich, C. & Stitelman, O. (2012). Leakage in Data Mining. *ACM TKDD* 6(4). doi:10.1145/2382577.2382579
14. Kapoor, S. & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9). doi:10.1016/j.patter.2023.100804
15. Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy. *IJF* 16(4). doi:10.1016/S0169-2070(00)00065-0
16. Cerqueira, V., Torgo, L. & Mozetič, I. (2020). Evaluating time series forecasting models. *Machine Learning* 109. doi:10.1007/s10994-020-05910-7
17. Meyer, B. (1997). *Object-Oriented Software Construction* 2e. Prentice Hall. ISBN 9780136291558. The source of design by contract.
18. Ammann, P. & Offutt, J. (2016). *Introduction to Software Testing* 2e. Cambridge. ISBN 9781107172012.
