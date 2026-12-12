# Part 7 · Tests and mutation testing for the training/test overlap (#695)

Written 2026-12-12 by a read-only subagent. This file is the only file written in the repository. No code, test, ADR or contract document was changed, and no mutation was run.

**What was read.** views-hydranet at `d219a1b` (branch `research/baseline-scorecard`); `STANDARD.md`, `00_timeline.md`, `01_known_record.md`, `02_code_review.md`, `LITERATURE_design_and_testing.md` ("the earlier plan"), `PLAN.md`; the test files named in section 2; `.github/workflows/`; the book chapters and papers in section 3, extracted with `pdftotext` in this session; the old repository `conflictNet` (two functions).

**What was run (all read-only for the repository).**
- The existing test suite, to measure time.
- Three scratch scripts that import the working-tree package and run it on synthetic frames. They are prototypes of the tests proposed below. They are stored outside the repository: `/tmp/claude-1000/-home-simon-Documents-scripts-views-platform-views-hydranet/1aa67234-87c0-4cb7-8a95-e7bdf2827ad4/scratchpad/p7/proto_join.py`, `.../p7/proto_time.py`, `.../p7/proto_eval.py`. They wrap two functions to record what they receive; the real functions still run. No production line was altered, in memory or on disk.
- `git status` after the work shows one modified file, `00_timeline.md`. The main session changed it at 15:33 (a correction: 11 months of overlap at first, 12 from 2026-03-03). I did not touch it.

**Labels.** **Checked** = I read the line or the page, or ran the command, in this session. **Read** = taken from another report or a comment; not verified by me. **Inferred** = my reasoning. **Estimated** = cannot be checked in advance. An explanation of why something happened is written as a hypothesis with its test.

**Words used.**
- *Frame*: the table of months × grid cells that the pipeline writes to disk. *Handler*: the object that holds the frame as an array. *The cut*: the code that decides the last month used for training.
- *Partition*: the table that gives, per run type, the training range and the test range. *Calendar*: one choice of training range, test range, forecast length and last month of the frame.
- *Origin*: the last observed month before a forecast starts. *Scored month*: a month whose forecast is compared with the observed value.
- *Stand-in* (the books say "test double"): an object a test puts in the place of a real one. A *spy* is a stand-in that records what it was given.
- *Mutant*: a copy of the production code with one deliberate error. A mutant is *killed* when at least one test fails on it, and *survives* when all tests pass. An *equivalent mutant* is a change that cannot alter behaviour for any input, so no test can kill it.
- *Mutation operator*: a rule that produces mutants, for example "replace `<=` by `<`".
- *CI*: the automatic checks GitHub runs on every pull request.
- *Route*: the sequence of functions the data passes through, from the data file to one training step.

---

## 1. Conclusion

1. All tests kept passing because the requirement "training sees exactly the partition's training months" had no test. It was not a subtle weakness in one test. One test restated the code's formula, three pinned a silent fallback, four replaced the cutting object by a stand-in, and the only test of the manager's training entry point replaced everything (section 2).
2. Five test functions guard the fix: J1, J2, J3, P1, J4 (section 4). They add about 15 seconds to a suite that takes 108 seconds. They need no new dependency and one small helper.
3. The tests read the months at the function that consumes training windows, on the real route from a data file to a training step. A prototype of these tests, run on today's code, reported the defect: windows held months 1–27 and the curriculum statistics months 1–32, against a training range of 1–20. With the real calendar it gave 121–468 and 121–504 against 121–456 (Checked).
4. New finding: the curriculum statistics read the test months even when the test period equals the forecast length, and already did so in the original 2024 code (Checked). So "old and new code agree where the old rule was right" holds for the months in training windows, and does not hold for trained weights unless the test months contain no events.
5. Mutation testing: keep a hand-written list, corrected (drop 1, reclassify 1, add 8), plus a mechanical pass over the changed lines. An independent subagent runs it. No mutation tool is installed, and none should be added.
6. To keep the guard alive: the tests run in the normal suite, one CI line runs them by name, and the mutants are run again whenever the guarded lines or the guard tests change. The last item is the only new machinery and is a decision for the owner (section 6).
7. A property-testing library is not worth a dependency here. Nine hand-picked calendars cover every region of the calendar space where the rules differ.
8. Three points contradict the earlier reports: section 8.

---

## 2. Why the existing tests did not catch it

All rows **Checked** by reading the test body at the cited lines. "Kind of weakness" uses the sources' words (page references are in section 3).

| # | Test | Kind of weakness | What the test does |
|---|---|---|---|
| 1 | `tests/test_volume_sampler.py:82-87` `test_green_train_volume_excludes_horizon` | Restates the implementation ("derived expectation", Meszaros p. 718–719). Named after what the method does, not after a requirement (Freeman & Pryce p. 248–249). | Expects `T - 3` for 10 months and 3 steps. The fixture numbers the months 500–509 and the test never reads them. No partition exists in the file. |
| 2 | `tests/test_volume_sampler.py:128-132` `test_beige_empty_steps_returns_full_volume` | Pins a silent fallback as intended behaviour. | `steps=[]` gives the whole frame. |
| 3 | `tests/test_volume_sampler.py:373-389` `test_max_dim_produces_single_valid_window` | The expected value comes from the code under test. | Compares a window with `sampler.get_train_volume()`. If the cut changes, both sides change with it. |
| 4 | `tests/test_data_pipeline_extraction.py:126-136` `test_partition_bound_slices_df` | Stand-ins replace the part under test (Meszaros p. 524). Weak assertion. | Fetcher, scaler, sniffer and handler class are all stand-ins (`:83-86`). It checks that a table handed to a stand-in satisfies `<= 5`. An off-by-one cut, or an empty table, also satisfies it. Only evaluation passes a bound, so training is not involved at all. |
| 5 | `tests/test_manager_memory_hygiene.py:106-126` `test_train_delegates` | Checks a call, not a result ("behavior verification", "overspecified software", Meszaros p. 469). | The only call of `_train_model_artifact` in the suite. Data pipeline, config validation and training are stand-ins. It asserts the pipeline was called once. |
| 6 | `tests/test_train_loop.py:192-207, 246-261`; `tests/test_degenerate_configs.py:132-150`; `tests/test_optimization_gate.py:110-117` | The stand-in hides the join: the replaced object is the one that cuts. | `VolumeSampler` and `CurriculumLearner` are stand-ins that return the whole toy handler. |
| 7 | `tests/test_lifecycle_integration.py:139-202`, `:213-243` | Wrong level: training and evaluation are never run on the same frame. | Trains on a hand-built handler (months 100–105), then evaluates through the manager on another frame (100–111). The partition (`:315-318`) is read by evaluation only. |
| 8 | `tests/test_lifecycle_integration.py:403-429`, `:431-457` | Pin a silent fallback (a characterization of suspicious behaviour, Feathers p. 188). | A missing partition gives one origin, and the tests require that. |
| 9 | `tests/test_lifecycle_integration.py:358-392` | Evaluation side only. | The two run types give different numbers of origins. |
| 10 | `tests/test_curriculum_integration.py:103-113` | Fixture where every month is a training month. | The statistics equal a count over the handler it is given. |
| 11 | `tests/test_utils_orchestration.py:4-38` | Plain integers; positions, not months. | Pins fewer origins, or none, when the frame is short. |
| 12 | `tests/test_temporal_causality_audit.py:126-135` `test_partition_alignment_purple_alien_scenario` | The name claims more than the body checks. Not in part 2's list. | Calls the origin arithmetic with 481 and 36 and expects 444. No partition, no training. |
| 13 | `tests/test_temporal_causality_audit.py:94-124` `test_causal_shielding_poison_attack` | A valid test, for forecasting only. | Changes future months and requires the forecast not to change. No such test exists for training. |
| 14 | `tests/test_falsification_identical_window_selection.py:109-110, 157-158`; `..._sensitivity_attribution.py:110-111, 159-160, 215-216`; `..._two_phase_divergence.py:113-114, 164-165` | Test code that copies the production rule. | Seven copies of `slice_time(0, T - steps_len)`. They do not call the sampler. |
| 15 | `tests/train/test_body_training_loop.py` with `tests/golden/body_loop_golden.json` | No month is asserted. | Compares final weights with a recording. Its config has `steps: [1]` and 5 months, so it trains on 4 today (`tests/train/conftest.py`, `loop_config`). A fix will change that. |

**What the rows have in common.**
- Meszaros calls this an *untested requirement*: behaviour that is "not visible through its public interface" can be "accidentally disabled without causing any tests to fail" (p. 272–273). The months training uses are such an output: no return value carries them.
- Meszaros also names the coincidence that kept row 1 passing: with one literal value "for two unrelated attributes; if the SUT happens to use the wrong one, tests may pass even though they should not" (p. 714). Forecast length and test length were the same number, or the test length did not exist in the fixture.
- Hypothesis (Inferred): when the cut is replaced by another rule, only row 1 fails for the right reason. Row 15 would also fail, on the recording laptop only, without saying why (its weights depend on the months). Test: change `total_t - len(steps)` to `total_t` and run the suite. Part 2 predicted the same and did not run it. I did not run it either.

---

## 3. What each source says

Each bullet gives what the source says (**Checked**, with page) and then what follows for this code (**Inferred**).

**Meszaros 2007, *xUnit Test Patterns*.** Chapters 21, 23, 26 and 27 are in the library as chapter files. I also read parts of 11, 16 and 17.
- Ch. 21, State Verification, p. 462–463: use it "when we care about only the end state of the SUT—not how the SUT got there". → Assert the set of months training saw, not which method produced it.
- Ch. 21, Behavior Verification, p. 469–470: tests that know "so much about how the SUT is implemented" become fragile; a spy needs no "advance knowledge of how the methods ... will be called"; asking the real component "avoids the need to use a Test Double". → Record at a real function and let it run.
- Ch. 21, Guard Assertion, p. 490–491: an assertion can check that a fixture "satisfies the test's needs". → Each calendar asserts that the old rule and the partition give different months, so the fixture cannot be weakened unnoticed.
- Ch. 23, Test Double, p. 523–524: "we really should have at least one test that verifies the SUT works without a Test Double", and replacing "the parts of the SUT that we are trying to verify ... can result in tests that test the wrong software". The same warning for stubs is on p. 531. → Rows 4–6 of section 2. J1 is the one test without a stand-in on the route.
- Ch. 23, Test Spy, p. 539: the indication is "an Untested Requirement ... caused by an inability to observe the side effects".
- Ch. 26, p. 678–680, 695–697, 709–710: Dependency Injection, Humble Object, and Test Hook, which is a "method of last resort". → None is needed. The code already has the two places a test needs (section 4.1).
- Ch. 27, Literal Value, p. 714–715: quoted above; and "using different values ... [helps] to prove that the SUT is working with the correct attribute". Derived Value, p. 718: "the same math error ... could appear in both the SUT and the tests. To be safe ... code a few of the pathological test cases using Literal Values". → Every calendar makes the candidate cuts different numbers. One calendar is the real one, written as literals.
- Ch. 16, p. 237–238: values that differ on each run cause "Nondeterministic Tests". Ch. 17, Lost Test, p. 269–270: a disabled or deleted test is noticed by comparing test counts, or by failing the build on ignored tests.

**Feathers 2004, *Working Effectively with Legacy Code*.**
- Ch. 4, p. 31: "A seam is a place where you can alter behavior in your program without editing in that place." P. 36: every seam has an "enabling point". P. 39–40: seams serve separation and sensing; "start with a very simple scheme". P. 40: with seams outside the program text, "make sure that the difference between test and production environments is obvious". P. 43: "modify the code as little as possible when you are getting tests in place". → Section 4.1 names the two seams used. No production edit is needed to test.
- Ch. 13, p. 186: a characterization test "characterizes the actual behavior". P. 188: such tests "don't have any moral authority", and suspicious behaviour is marked. P. 190: for deployed code, check "that someone is depending on that behavior". → Rows 1, 2 and 8 of section 2 were characterization tests read as requirements.
- Ch. 23, p. 310–317: five practices. *Hyperaware editing* (know whether each keystroke changes behaviour). *Single-goal editing* ("the art of doing one thing at a time", p. 312). *Preserve signatures* (p. 312–314). *Lean on the compiler*, with the warning that inheritance can hide a missing method (p. 316). *Pair programming* for dependency-breaking work (p. 317). → Section 4.6.

**Freeman & Pryce 2010, *Growing Object-Oriented Software*.** Chapters 21 and 22 are both present.
- Ch. 21, p. 247: test code is "concrete about the values ... but abstract about how the code works". P. 248–249: a name taken from the method "duplicate[s] the information"; a name should state "the expected result, the action ... and the motivation". P. 252: "run it and watch it fail"; one coherent feature per test, "up to a handful of assertions". P. 255–256: name literal values for their role.
- Ch. 22, p. 258–259, 264: test data builders let a test state "just those values that are relevant"; the aim is language usable "with someone ... non-technical". → One function with named arguments does this in Python. A builder class is not needed.

**Jia & Harman 2009, survey of mutation testing (technical report TR-09-06; pages of the report).**
- P. 3–4: two assumptions. Programmers write code "close to the correct version". Tests that catch simple errors also catch complex ones; in one study they killed "over 99%" of double and triple mutants.
- P. 5: an equivalent mutant is "syntactically different but functionally equivalent"; finding them automatically "is impossible"; the score counts only non-equivalent mutants.
- P. 7: five operators (ABS, UOI, LCR, AOR, ROR) reached a 99.5% score in one study.
- P. 9: four reasons a mutant is equivalent: "unneeded code", "improves speed", "only alters the internal states", "cannot be triggered". "10% to 40%" of mutants are equivalent.
- P. 10–11: mutation "at the integration level" targets faults "caused by the connection or interaction between software units".
- P. 16: "human generated faults are different from the mutants; both ... are needed". P. 20: the authors expect "a preference for semantics over syntax".
- → #695 is an integration fault. The mutants that matter are hand-written ones about meaning, with a small mechanical set added.

**Petrović & Ivanković 2018, "State of Mutation Testing at Google" (pages of the paper).**
- P. 1, 2: full mutation analysis is "computationally prohibitive", and they found no way to show a whole-codebase score "in an actionable way".
- P. 2–3: only lines changed in the diff, covered by tests, are mutated, with "at most one mutant" per line.
- P. 3: mutants in "arid" lines (logging and similar) are suppressed; without that, "users would become frustrated ... and opt out".
- P. 2: "If developers are compelled to execute a separate binary and act on its output, the usability of the tool is drastically reduced." Results are shown in code review.
- P. 3–4: operators AOR, LCR, ROR, UOI and SBR (statement removal). ABS was dropped for their code.
- P. 4–5: Python mutants survive most often (14.7%). Mutants of boolean defaults survive in Python because default parameter values "are not tested".
- P. 5: "Developer attention is a valuable resource."

**Axelrod 2018, *Complete Guide to Test Automation*, p. 20 by the book's index, page 45 of the PDF (in `incoming/testing/books/`).** Property-based testing goes "over many possible inputs, either randomly or sequentially"; use it "only to verify rules that are simple to define and yet mission critical". No other book in `incoming/testing/` treats mutation or property-based testing (text search, Checked).

**The project's own procedure, `guard_mutations.md`** (Checked). The auditor must not be the author. A mutant that was not run is not "caught". Every survivor is named. Listed as a mistake: "Building a mutation framework ... Scope any tooling to the diff, never the repository".

---

## 4. The test plan

**Answer first.** Five test functions in one new file, `tests/test_training_months_match_partition.py`. Three existing tests are deleted or changed by one line. The stopping point is in 4.2.

### 4.1 How the tests observe training

- **Input without a stand-in.** The manager already reads its data from a file path held in `self._cached_data_path` (`hydranet_manager.py:131`, Checked). A test writes a small parquet file and sets that attribute. The real `DataFetcher`, `standardize_raw_df`, `DataSniffer`, `FeatureScaler`, `VolumeHandler.from_df`, `train_model_artifact`, `make`, `training_loop`, `VolumeSampler` and `CurriculumLearner` then run. The prototype did this (Checked).
- **Where the months are read.** Every training window is passed to `training_engine.train(ctx, sample_handler, ...)` (`training_engine.py:1147`, Checked), including the windows of the BatchNorm recalibration (`:1499`). The test wraps `train` and records the months in each window; the real `train` still runs. It wraps `CurriculumLearner` the same way to record the months of the handler it receives. In Feathers' terms these are seams; the enabling point is the test's `patch.object`.
- **Why there.** The reading does not depend on where the fix puts the cut (manager, sampler or loop). The earlier plan's T1 read the handler at `train_model_artifact` and replaced that function, so nothing after the hand-over ran.
- **Stand-ins that remain.** The pipeline-core constructor, the `configs` property (returns the test's dictionary) and the model-path object (a temporary folder). None carries a month.
- **Limit.** The test builds its own frame range (training start to test end). Part 4 proposes taking that range from pipeline-core's own rule (Read). I did not check how.
- **Helpers.** `calendar_frame(first_month, last_month, ...)` and `months_of(handler)`, in the test file. A builder class is rejected (section 7).

### 4.2 The tests

Times are **Checked** on this laptop (CPU, one thread) with the prototypes, per training run, then multiplied; totals are **Estimated**. The real architecture needs an 8×8 window; the grid is 16×16 or 8×8.

| Name | It asserts | Must kill (section 5.3) | Time |
|---|---|---|---|
| **J1** `test_training_windows_hold_exactly_the_partition_training_months[calendar]` | Every window given to training holds exactly the months `train_start … train_end`. Equality of sets, not `<=`. | MU1–MU6, MU8, MU13–MU15, MU18–MU21 | 0.3 s per small calendar, about 3 s for the real calendar; about 6 s for nine |
| **J2** `test_curriculum_statistics_use_training_months_only[calendar]` | The handler given to `CurriculumLearner` holds exactly the training months. | MU16, MU17 | none extra: it reads the same run as J1 (one shared fixture per calendar) |
| **J3** `test_no_scored_month_is_a_training_month[calendar]` | Train, then evaluate on the same manager, frame and partition. For every origin: scored months and training months share no month. The first scored month is `test_start`. All scored months together are the test range. The number of origins is test length − forecast length + 1. | MU1, MU2, MU5, MU21; a wrong partition table | 0.7 s with one origin, 0.9 s with three, 2.8 s with eight; about 4.5 s for three calendars |
| **P1** `test_changing_a_test_month_never_changes_the_weights[probe]` | Train twice from the same seed on two frames that differ in one month. Change in `train_start` or `train_end`: weights must differ. Change in `test_start` or `test_end`: weights must be identical, bit for bit. | through changed weights: MU1–MU6, MU8, MU15–MU17, MU20 | 0.8–1.1 s per run; about 4 s for a base run and four probes |
| **J4** `test_training_stops_when_the_partition_has_no_entry_for_the_run_type` | Raises before any data is read. | MU9 | under 0.1 s (Estimated) |

- **J3 uses the sequence a sweep runs.** `_train_model_artifact()` then `_evaluate_sweep(run_type, model)` (`hydranet_manager.py:665-671`, Checked; called in that order by pipeline-core, Read from part 2). No stand-in for the saved model is needed. On today's code the prototype gave: trained 1–27, 8 origins, first origin scores 21–25, last 28–32, months both scored and trained 21–27 (Checked). With the real calendar: trained 121–468, 13 origins, scored 457–492 … 469–504, both: 457–468 (Checked).
- **P1 needs no wrapper at all.** It only compares weights. The two "must differ" probes show the test can see a change, so it cannot pass by seeing nothing. On today's code a change in month 21, 27, 28 or 32 each changed the weights (Checked), so P1 fails before the fix.
- **Existing tests to change in the same pull request.**
  - Delete `test_green_train_volume_excludes_horizon` and `test_beige_empty_steps_returns_full_volume`; correct the comment at `tests/test_volume_sampler.py:384`.
  - `tests/test_data_pipeline_extraction.py:136`: replace `<= 5` by equality with `{1, …, 5}` (the earlier plan's T8, one line).
  - `tests/test_lifecycle_integration.py:403-457`: invert, if the fix makes a missing partition an error on the evaluation side too. That is a design decision of parts 3 and 4.
  - Remove the dead `get_train_volume` lines in three mock set-ups, and the seven copies of the rule (row 14 of section 2).
- **Stopping point.** Done when: (1) the five tests exist; (2) J1, J2, J3 and P1 fail on the commit before the fix and pass after; (3) every mutant of section 5.3 marked "must kill" is killed. After that, no test is added unless a mutant survives on a route this defect could take.

### 4.3 The calendars (property-style, without a library)

The property: for any training range, test range, forecast length and run type, training months = the partition's training months, and no scored month is a training month. The number of origins is fixed by test length and forecast length, so it is not a free dimension.

| # | Training | Test | Forecast length | Frame ends | Run type | Region it covers |
|---|---|---|---|---|---|---|
| C1 | 1–20 | 21–32 | 5 | 32 | calibration | test longer than forecast; all wrong cuts are different numbers (19, 21, 27, 32) |
| C2 | 1–20 | 21–25 | 5 | 25 | calibration | test = forecast: the only region where the old rule and the partition agree |
| C3 | 3–12 | 13–18 | 1 | 18 | calibration | forecast length 1; training does not start at month 1 |
| C4 | 1–20 | 21–23 | 5 | 23 | calibration | test shorter than forecast: the old rule drops training months 19–20 |
| C5 | 1–20 | 25–36 | 5 | 36 | calibration | a gap before the test range: separates "training end" from "test start − 1" |
| C6 | 1–20 | 21–32 | 5 | 32 | validation, with a calibration entry of 1–14 / 15–26 in the same table | separates "this run type's entry" from "the calibration entry" |
| C7 | 1–20 | none | 5 | 20 | forecasting | the frame holds no test month; training must reach the frame's last month |
| C8 | 5–7 | 8–11 | 2 | 11 | calibration | a very short training range (Inferred that 3 months runs; today the same frame trains on 5–9, Checked) |
| C9 | 121–456 | 457–504 | 36 | 504 | calibration | the real calendar, written as literals |

- J1 and J2 run all nine. J3 runs C2, C6 and C8 (one, eight and three origins). P1 runs C1.
- A guard assertion in the fixture: for every calendar except C2, "frame minus forecast length" differs from the training range.
- **C7 depends on a decision.** Whether forecasting models should train up to the latest month is the owner's choice (earlier plan 4.6). Part 4 reports that the frame's last month can differ from the partition's forecasting end when `--override_timestep` is used (Read). So C7 asserts "training months = the months of the frame", not "= the partition".
- **Why not `hypothesis`.** It is not installed and not a dependency; it appears only as an optional extra of other packages in `poetry.lock` (Checked). Each example costs a training run of 0.3 s or more, so its default of 100 examples (from memory) would cost 30 s or more per property. The space has four integers, and the regions where rules differ are the nine rows above; random points fall inside the same regions. Axelrod counts a sequential pass over chosen inputs as the same technique (p. 20).

### 4.4 Comparison with the old code on equal data

**Answer first.** Three things are compared, and they behave differently. Do not expect "old = new" for all three.

| Compared | Where old and new must be identical | Where they must differ | A failure means |
|---|---|---|---|
| (a) Months in training windows | C2 | every other calendar: old = frame minus forecast length, new = partition | On C2: the fix changed more than the cut (for example it dropped the first month). Elsewhere: the leak is not fixed. |
| (b) Months behind the curriculum statistics | none | every calendar, C2 included | Not a regression. See below. |
| (c) Trained weights | C2 with no events in the test months; and the existing recording (below) | C2 with events in the test months | Identical case fails: something besides the months changed. |

- **How (a) is run on the real old code.** Commit the test file first, on the unfixed code, with the calendars other than C2 marked as expected failures (`xfail(strict=True)`). Run it: C2 passes, the others fail as expected. The fix commit removes the markers. Anyone can check out the first commit and see it. This is Feathers' characterization test: it records what the code does before the change.
- **(b) is new.** On C2 the prototype's windows held months 1–20, but the curriculum statistics were counted over 1–25 (Checked). The original code did the same: `conflictNet/src/utils/utils.py:286-293` counts events over the uncut `views_vol` to choose where windows are placed, while `:357` cuts only the training tensor (Checked; last commit `ed6ebdc`, 2024-02-20). So test months have influenced where windows are placed since before any refactor. One difference: the old code counted both the threshold and the activity over all months; today the threshold uses all months and the activity the cut frame (part 2, N3, Read).
- **(c), permanent part: the existing recording.** `tests/golden/body_loop_golden.json` holds final weights recorded from the old code for five model bodies. It was recorded on this laptop, and the exact comparison ran and passed here today (Checked: no "another machine" warning in the run). If the fix removes the subtraction from the sampler, that test will train on 5 months instead of 4. Proposed: give it the first 4 months of the same array (slice it; do not generate a new one) and keep the recording untouched. In that fixture the window is the whole 8×8 grid (Checked), so the curriculum cannot change which cells are drawn. If all five bodies still match bit for bit, the training loop did the same arithmetic on the same data before and after. Hypothesis until run (Inferred).
- **(c), one-off part.** Run the scratch-style script at the commit before and after the fix, on C2, once with empty test months and once with events in them. Compare the weights with `scripts/compare_run_determinism.py`'s method (hash of the weight tensors, not of the file; the file hash is not stable, Read from that script's header).
- **What can make the weight comparison fail falsely.**
  - Another machine: the recording differs by 0.2–0.5% on the CI runner (Read, `test_body_training_loop.py` header). Run both sides on one machine.
  - A GPU, or a different thread count. On CPU with one thread, the same frame gave the same hash twice in one process and in two processes (Checked: `1e2df5980ae9af0c`).
  - A different number of random draws before training. The cut itself draws none (Checked: the sampler's generator is used only in `_generate_window`).
  - Comparing `.pt` files instead of tensors.
- **What can make it pass falsely.**
  - Both sides import the same code. Scripts here can import an older installed copy unless `PYTHONPATH=.` is set (Read, memory note). Each side must print `views_hydranet.__file__` and its commit.
  - Nothing trained. The existing test already asserts that a head moved (`test_body_training_loop.py`, Checked).
  - The fixture does not exercise a path. The recording uses a window as large as the grid, 2 lessons, no classification-only path; it says nothing about window placement or the curriculum. P1 covers those.
  - A tolerance instead of exact equality.
- **No such check exists at full size.** On real calibration data the fix changes the training months by design, so weights must differ.

### 4.5 The smallest test through the real manager path

J1 on C1 is the smallest: 32 months, a 16×16 grid, one lesson, one window, one recalibration window. It takes 0.3 s after start-up (Checked). It asserts the equality of two sets of months. J3 adds the forecast side for 0.4 s more with one origin, and 2.4 s more with eight (Checked). Start-up of the first test in a process costs about 3 s (imports), which the suite already spends once.

### 4.6 Making the change in a 1,970-line file without breaking something else (Feathers ch. 4 and 23)

1. **One goal.** The pull request changes the cut and its tests. It does not shorten comments, rename, or move code, even where part 2 suggests that.
2. **Tests first, through existing seams.** No production edit is needed to observe the months (4.1).
3. **Preserve signatures.** `training_loop(config, model, criterion, optimizer, scheduler, handler, device, run_timestamp)` and `train_model_artifact(...)` keep their parameter lists (Checked today at `training_engine.py:1506-1515` and `train_model.py:41-48`).
4. **In place of "lean on the compiler".** CI runs no type checker (Checked: `ci.yml` has `ruff` and `pytest` only). So search for every user of `get_train_volume` with `command grep`. In the package: `volume_sampler.py:126` and `training_engine.py:1577`. In tests: three real calls (`test_volume_sampler.py:85, 131, 385`) and four mock lines (`test_train_loop.py:193, 247`; `test_degenerate_configs.py:133`; `test_optimization_gate.py:117`) (Checked). Under `reports/`: two scripts (Read, part 2). Feathers' warning about inheritance has a Python counterpart: a `MagicMock` accepts any attribute name, so deleting the method breaks none of the four mock lines.
5. **A second reader.** Feathers asks for a pair. Here that is the independent auditor of section 5.
6. **The "nothing else changed" check** of 4.4 (c).

---

## 5. The mutation plan

**Answer first.** Hand-written mutants plus a mechanical pass over the changed lines, run once by an independent subagent, with every survivor named. No tool.

### 5.1 Tool or hand-written list

- `mutmut`, `cosmic-ray` and `mutpy` are not installed in `views-hydranet-env` (Checked by import).
- No ADR, standard or contract document mentions a mutation tool (Checked: `command grep` over `docs/`). ADR-073 (proposed) line 328 describes the practice in use: "Mutation-audited against committed code, each mutation asserting the code line changed". An archived plan from early 2026 proposed `hypothesis`, and `mutmut` with a mutation score above 85% (`reports/archived/investigations_jan_feb_2026/test_suite_expansion_plan.md:98-118`); it was not adopted (Inferred from the two packages being absent).
- A tool would mutate every line of the touched files. `hydranet_manager.py` has 671 lines and `training_engine.py` 1,970, and 39–41% of their lines are comments or docstrings (Read, part 2). Most mutants would sit in code the fix does not touch. Petrović & Ivanković give this as the reason to mutate only changed lines.
- A tool cannot write the mutants that matter here ("use the old rule", "cut after the statistics"). Those are errors of meaning.
- What a tool adds is independence from the author's imagination for simple operators. Section 5.4 gets that by hand for about 15 changed lines.

### 5.2 Operators that matter for a boundary defect

| Operator | Example here | Killed by |
|---|---|---|
| Off-by-one on the last month | `train_end - 1`; `<=` → `<` | J1 (month 20 missing); P1 (change in month 20 no longer changes weights) |
| Inclusive/exclusive end | `test_start` used as the bound | J1 (month 21 present); J3; P1 |
| Off-by-one on the first month | slice starts at position 1 | J1; P1 (probe on `train_start`) |
| Swapped ranges or wrong key | test end, or the whole test range, used for training | J1; J3 |
| Falling back to the old rule | `test_end - len(steps)`; old cut kept for one run type; old cut re-added in the sampler | J1 on every calendar except C2 |
| Ignoring the argument | filter line removed, or bound not passed | J1; J3; P1 |
| Cut for windows but not for statistics | curriculum built from the uncut handler | J2; P1 (the weights change) |
| Cut after statistics are computed | cut placed after the curriculum is built | J2 |
| A second, uncut source | recalibration draws from a sampler on the full frame | J1 (those windows also pass through `train`) |
| Silent fallback | missing partition entry → train on everything | J4 |

### 5.3 The mutant list: changes to MU1–MU13 and additions

| ID | Mutant | Status against the earlier plan | Must be killed by |
|---|---|---|---|
| MU1 | training call passes no bound | keep | J1, J3, P1 |
| MU2 | `["train"][1]` → `["test"][1]` | keep | J1, J3 |
| MU3 | `["train"][1]` → `["test"][0]` | keep | J1, P1 |
| MU4 | `train_end - 1` | keep | J1, P1 |
| MU5 | `<=` → `<` in the filter | keep; the line is shared with evaluation, so J3 must also fail | J1, J3 |
| MU6 | old subtraction re-added in the sampler | keep | J1, P1 |
| MU7 | slice the wrong axis | **drop**: it raises a shape error in any test that trains, so it shows nothing about the guard | — |
| MU8 | slice starts at position 1 | keep | J1, P1 |
| MU9 | missing entry → silent fallback | keep | J4 |
| MU10, MU11 | postcondition removed or weakened | **conditional**: only if the fix adds that check; killer is the earlier plan's T5 | T5 |
| MU12 | default `partition_bound=None` restored | **reclassify as equivalent alone**: while every call passes the bound, behaviour is unchanged. Together with MU1 it is MU1. The earlier plan's T7 tested the signature, not behaviour; drop T7. | none |
| MU13 | `train_end = test_end - len(steps)` | keep; equivalent on C2 by design | J1 on C1, C3–C6, C8, C9 |
| MU14 | `train_end = test_start - 1` | **new**; equivalent on calendars without a gap | J1 on C5 |
| MU15 | filter line deleted (argument ignored) | **new** | J1, J3, P1 |
| MU16 | curriculum built from the uncut handler | **new** | J2, P1 |
| MU17 | cut placed after the curriculum is built | **new** | J2 |
| MU18 | partition entry of another run type used | **new** | J1 on C6 |
| MU19 | forecasting keeps the old rule | **new**; only if the owner decides forecasting trains to the latest month | J1 on C7 |
| MU20 | recalibration draws from the full frame | **new** | J1, P1 |
| MU21 | the test range used as the training range | **new** | J1, J3 |

Result: 21 mutants in 20 rows. 17 must be killed (MU19 only once the owner has decided on forecasting), 2 are conditional, 1 is equivalent alone, 1 is dropped. MU3–MU6 and MU13–MU21 name locations under the earlier plan's "Option A"; if the fix is built differently, the auditor restates each at the line that plays the same role.

Support for MU16 from today's code (Checked): changing only month 28 or only month 32 changed the trained weights, although no window contains those months. The statistics changed with them (largest count per target 19/16/16 on the base frame; 20/17/17 with month 28 changed; 20/16/17 with month 32 changed). Hypothesis: the statistics are the route. Test: give the curriculum the cut handler and repeat; the weights should then not change.

### 5.4 The mechanical pass

For each production line the fix adds or changes, apply every operator of Petrović & Ivanković's list that fits (arithmetic, relational, logical, unary, statement removal). About 15 lines (earlier plan, Read) give about 20–25 mutants (Estimated). Those already in 5.3 are not repeated. Lines that only log are skipped.

### 5.5 Who runs it, and how

- An independent subagent, given the new test file and the changed production files and nothing else (rule G1). The author writes a prediction per mutant first (G4). The auditor adds its own mutants.
- Each mutant is applied in a separate checkout (`git worktree`), not in the working tree. Then no revert command is needed. The project has twice lost uncommitted work to a revert during mutation runs (Read, earlier plan citing a memory note).
- Each run prints `views_hydranet.__file__`, so a run against the wrong copy is visible.
- Per mutant: the full new test file plus `tests/test_volume_sampler.py` and `tests/test_data_pipeline_extraction.py`; about 18 s (Estimated: 15 s of tests plus 3 s start-up). About 45 mutants: about 14 minutes.

### 5.6 Pass criterion

1. Every "must kill" mutant is killed by a test named for it in 5.3. A kill only by an import error or by another test is recorded as a wrong prediction and examined.
2. With the whole fix removed, J1, J2, J3 and P1 all fail.
3. The report lists each mutant with its result. No percentage is reported alone. A mutant not run is "not run".

### 5.7 Equivalent mutants and survivors

- **Equivalent here** means: for every calendar and frame the pipeline can hand over, training sees the same months and produces the same weights.
  - MU12 alone.
  - MU13 on C2.
  - MU14 when the test range starts the month after training ends.
  - Moving the filter before or after the scaler, because the scaler stores nothing (Read, part 2 B1). This stops being equivalent if a scaler that learns from data is ever added.
  - `<=` → `<` when the frame holds no month equal to the bound.
- Jia & Harman: equivalence cannot be decided automatically (p. 5), so a person argues each case. The argument is written into the result table and the auditor must agree.
- **A survivor that is not equivalent** is handled in one of three ways. (a) It is on a route this defect can take: strengthen an existing test or add a calendar; do not add a test function. (b) It is real but on another route: file an issue; the suite does not grow. (c) It is in a line that only logs or draws: record and ignore.

### 5.8 Petrović & Ivanković on making it cheap enough to keep doing

Five things (pages in section 3): mutate only changed lines; one mutant per line; skip lines nobody would test; show results where the change is reviewed, not in a separate program; do not compute a whole-codebase score. For this repo that means: the mutant list covers the guarded lines only, and it is run again when those lines change (section 6), not on a schedule.

---

## 6. Keeping the check alive

**What CI runs today (Checked, `.github/workflows/ci.yml` and `publish_package.yml`).**
- On every push and pull request to `main` and `development`: `ruff` check and format; `pytest tests/` with four `test_falsification_*` files ignored and one test deselected; a package build with a wheel check.
- No coverage threshold, no type checker, no mutation step.
- The release workflow builds and publishes. It runs no test.
- views-pipeline-core is a declared dependency (`pyproject.toml:34`), so tests that need it run in CI. 22 test files skip silently if that import fails (`pytest.importorskip`, Checked by count).
- A count check exists: `tests/conftest.py:14` fails the run below 287 tests. The suite collects 3,141 (Checked). It would still pass after 2,800 tests were deleted.
- Local run today, same arguments as CI: 3,065 passed, 3 failed, 12 skipped, 34 expected failures, 107.5 s (Checked). The three failures are `test_ranking_head_destination.py::test_no_document_concludes_against_B_without_a_trained_measurement` and two in `test_rnd_dossier_readiness.py`. By their names they check documents, not training code (Inferred; I did not read them).

**What runs when.**

| When | What | Cost |
|---|---|---|
| Every pull request | J1, J2, J3, P1, J4 inside the normal suite | about 15 s |
| Every pull request | one extra CI line that runs those five by their full names and requires the exact number of passes | about 18 s |
| When a guarded file or the guard test file changes, and before a release | the mutants of 5.3 run again | about 5 minutes for 17 |
| Once, with the fix | the independent audit (5.5); the old-versus-new run and the weight comparison (4.4) | one session |

**How a weakened or deleted guard is noticed.**
- *Deleted, renamed, or left out by an `--ignore`.* `pytest` exits with code 4 and "no tests ran" when a named test does not exist (Checked with pytest 9.0.3). So the extra CI line fails. Four test files are already ignored in CI, so the new file must not be named `test_falsification_*`.
- *Skipped.* A skip exits with 0. Hence the required number of passes. The new file imports views-pipeline-core plainly, without `importorskip`.
- *Assertion loosened, calendars made to agree, or a stand-in put on the route.* All tests still pass. Only the mutants show it: a weakened test lets one survive. The guard assertion of 4.3 catches the calendar case earlier.
- Meszaros' remedy for a lost test is to compare test counts before and after a change (p. 270). The existing count check is too loose for that; the by-name line is the precise form.

**The one decision.** Running the mutants again needs them stored in a form that can be replayed.
- *Option 1 (recommended).* One script of about 70 lines (Estimated) holding the 17 mutants as "file, old text, new text". It applies each in a temporary checkout, runs the five tests, and fails if a mutant survives or if an "old text" is no longer found. A second small workflow runs it only when `hydranet_manager.py`, `volume_sampler.py`, `curriculum.py`, `training_engine.py` or the guard test file changes. Upkeep: when a guarded line is rewritten, its mutant must be rewritten. That is also the moment to check the guard again.
- *Option 2.* No script. The table of 5.3 is replayed by hand by a subagent before each release. Cost: about 20 minutes each time (Estimated), and it depends on someone remembering.
- The project's own procedure warns against "building a mutation framework" and allows tooling scoped to the diff. Option 1 is scoped to five files and 17 mutants. The owner asked that the defect "not slip again without us knowing"; a single run at fix time shows the guard works on that day only.

---

## 7. What the sources suggest that we should NOT do here, and why

| Suggestion | Source | Why not here |
|---|---|---|
| A property-testing library | Axelrod p. 20; the archived 2026 plan | New dependency; each example is a training run; nine calendars cover the regions (4.3). Randomly generated inputs also risk tests that fail only sometimes (Meszaros p. 237–238). |
| A mutation tool, or a score target such as 85% | Jia & Harman p. 5; the archived plan | Most mutants would be in untouched code. Google found no useful way to report a whole score (p. 2). The project's procedure asks for named survivors. |
| The ABS operator, double mutants, mutant sampling | Jia & Harman p. 6–7 | Month numbers are positive; Google dropped ABS for that reason (p. 3). With 45 mutants nothing needs sampling. |
| Dependency Injection or a Humble Object in the training code | Meszaros p. 678, 695 | The two seams needed exist. Rebuilding `training_loop` for testability is a second goal (Feathers p. 311–312) and against "leave it alone". |
| A test flag in production code | Meszaros p. 709 | "Method of last resort"; not needed. |
| Test data builder classes | Freeman & Pryce p. 258 | One function with named arguments is enough for one kind of frame. |
| A unit test per class for the new behaviour (earlier T3) | common practice | J1 kills the same mutants on the real route. Add it only if a guard is wanted that runs without views-pipeline-core. |
| A test of the function signature (earlier T7) | earlier plan | It tests a declaration; MU12 alone changes no behaviour. |
| Converting every `MagicMock` to a strict mock | earlier plan 2.2 | J1 is the test without stand-ins that Meszaros asks for (p. 524). The mocked tests can stay; only their dead lines go. |
| Recorded ("golden") weights for the new tests | — | Exact only on the recording machine (Read). The existing recording is reused once (4.4), not extended. |
| Exactly one assertion per test | some TDD teaching | Freeman & Pryce: one feature per test, "up to a handful of assertions" (p. 252). J3 has four. |
| Pair programming as a standing rule | Feathers p. 317 | One person and sessions. The independent auditor does this job for this change. |

---

## 8. Where the sources disagree with each other, or with the earlier plan and reports

**Sources against each other.**
- *Check results or check calls?* Meszaros leaves it open: "The jury is still out" (p. 469). Freeman & Pryce present tests that set expectations on stand-ins as a normal form (p. 251–252). Here: results (sets of months, weights); recording is used only to read months off a real function.
- *What the code does, or what it should do?* Feathers: "what the system does is more important than what it is supposed to do" (p. 186). Meszaros: an untested requirement lets required behaviour be disabled silently (p. 273). #695 is a case where a test of what the code did was read as a requirement. Both kinds are used in 4.4, labelled.
- *Simple mutants or meaningful ones?* The survey's base assumption is that simple mutants represent complex faults (p. 3–4). The same survey reports that human-made faults differ from mutants and "both ... are needed" (p. 16). Hence 5.3 and 5.4 together.
- *A score or named survivors?* The survey aims at a score of 1 (p. 5). Google reports no score and shows single surviving mutants (p. 2). The project's procedure forbids counts without names.
- *Change code to make it testable?* Meszaros calls "if it ain't broke, don't change it (even to improve the testability)" a "somewhat misguided" constraint (p. 679, footnote). Feathers says to change as little as possible while getting tests in place (p. 43). STANDARD.md sides with Feathers.

**Against the earlier plan (`LITERATURE_design_and_testing.md`).**
- T1 is weak: it replaces `train_model_artifact`, so the sampler, the curriculum and the recalibration never run, and it only fits a fix that cuts before that call. J1 replaces T1 and T2.
- T2 asserts the months "`window months[1:]`", which is how the loop pairs inputs and targets. That is the implementation. J1 asserts the months of the window.
- Missing: a test that trains and evaluates together (J3); a test of effect with no wrapper (P1); validation and forecasting run types (C6, C7); a gap calendar (C5).
- "No 36, 48 or 13 appears anywhere, as the owner requires": the owner's requirement is about the fix. A test of the real incident with the real numbers is the most direct evidence for him (C9; Meszaros p. 718 on literal values).
- T7 and MU12: see 5.3. MU7: dropped.
- Its note that the coincident calendar "shows ... the old code looked correct" is right for window months only (4.4 b).
- Its optional `mutmut` run is replaced by 5.4.
- T5, MU10 and MU11 depend on a postcondition that parts 3 and 4 decide. Part 4 reports that such a check is wrong for forecasting with an override (Read).

**Against the wave-1 reports.**
- `00_timeline.md`, first row: overlap "None" for the original pipeline. For training targets, yes. But the original code chose window positions from event counts over all months, including the 36 test months (`conflictNet/src/utils/utils.py:286-293`, Checked). The row should say: none in training targets; window placement used test-month counts.
- `02_code_review.md` N3 presents the curriculum statistics as a consequence of #695 that a narrow fix would leave behind. It is older than #695 and independent of the 48-month test set (4.4 b). Its size on real data is still unknown.
- `02_code_review.md` section (c) does not list `test_partition_alignment_purple_alien_scenario` (row 12 above).
- `02_code_review.md` states that no test was executed. Executed here: the suite does not fully pass on this branch (three failures, section 6).
- `01_known_record.md`: "No test compares the last training month with the partition." Confirmed (Checked by reading the tests of section 2).

---

## 9. Open questions, as hypotheses with tests

| # | Hypothesis | Test that settles it |
|---|---|---|
| H1 | Test months change the weights today through the curriculum statistics only (for months outside the windows). | 5.3, last paragraph. |
| H2 | After the fix, the existing weight recording still matches for all five bodies when its handler is cut to 4 months. | Run `tests/train/test_body_training_loop.py` on this laptop after the fix (4.4 c). |
| H3 | The partition's test range always starts the month after training ends. | `command grep` over the 192 `config_partitions.py` files in views-models, and look for a check in pipeline-core. If it is enforced, MU14 is equivalent and C5 can go. |
| H4 | A 3-month training range runs through the real loop (C8). | Run J1 on C8. |
| H5 | In the `bn_recal_from` mode all windows still pass through `train`. | Read `training_engine.py:1562-1567` and the lesson loop; run J1 with that option set. |
| H6 | The three failing tests of section 6 fail on `development` too, and are unrelated to this work. | Run them on `development`. |
| H7 | The effect of the curriculum statistics on real data is small. | Part 2's test: recompute the three logged maxima on months 121–456 and compare. |
| H8 | On the CI runner the P1 comparison is also bit-identical within one run. | It compares two runs in one process on one machine; `test_training_run_is_reproducible` already does so in CI (Checked that it exists and passes here; its CI result is Read). |
| H9 | Forecasting training should reach the frame's last month. | Not a test: the owner's decision. C7 and MU19 follow from it. |

---

## 10. Absent sources

Present and read: Meszaros ch. 21, 23, 26, 27 (and parts of 11, 16, 17); Feathers ch. 4, 13, 23; Freeman & Pryce ch. 21, 22; Jia & Harman 2009; Petrović & Ivanković 2018; Axelrod 2018 p. 20. Meszaros ch. 27 is present up to p. 727; its last pattern, Dummy Object (p. 728), is not in the chapter file (it is in the full-book PDF, which I did not open for it). `incoming/testing/papers/02_mutation_testing/` is empty; its README says the two papers are in `papers/`, which is correct.

Absent from the library (Checked by file search). Everything below is **from memory, unverified**.
1. Papadakis, M., Kintis, M., Zhang, J., Jia, Y., Le Traon, Y. & Harman, M. (2019). Mutation Testing Advances: An Analysis and Survey. *Advances in Computers* 112, 275–378. doi:10.1016/bs.adcom.2018.03.015. Wanted for: redundant and trivial mutants (my reason for dropping MU7 rests on reasoning, not on this source).
2. Khorikov, V. (2020). *Unit Testing Principles, Practices, and Patterns*. Manning. ISBN 9781617296277.
3. Jia, Y. & Harman, M. (2011). An Analysis and Survey of the Development of Mutation Testing. *IEEE TSE* 37(5), 649–678. doi:10.1109/TSE.2010.62. The library holds the 2009 technical report; page numbers above are the report's.
4. Just, R. et al. (2014). Are Mutants a Valid Substitute for Real Faults in Software Testing? *FSE 2014*. doi:10.1145/2635868.2635929.
5. Petrović, G., Ivanković, M., Fraser, G. & Just, R. (2021). Practical Mutation Testing at Scale: A View from Google. *IEEE TSE*. doi:10.1109/TSE.2021.3107634.
6. Delamaro, M. E., Maldonado, J. C. & Mathur, A. P. (2001). Interface Mutation: An Approach for Integration Testing. *IEEE TSE* 27(3). doi:10.1109/32.910859. The survey cites it for mutation at the join between units.
7. Offutt, A. J., Lee, A., Rothermel, G., Untch, R. H. & Zapf, C. (1996). An Experimental Determination of Sufficient Mutant Operators. *ACM TOSEM* 5(2). doi:10.1145/227607.227610.
8. MacIver, D. R., Hatfield-Dodds, Z. et al. (2019). Hypothesis: A new approach to property-based testing. *JOSS* 4(43), 1891. doi:10.21105/joss.01891. The "100 examples" default in 4.3 is from memory.
9. Claessen, K. & Hughes, J. (2000). QuickCheck. *ICFP 2000*. doi:10.1145/351240.351266.
10. Documentation of `mutmut` and `cosmic-ray`. Nothing in this report depends on their behaviour.
