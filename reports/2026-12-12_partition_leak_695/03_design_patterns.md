# Part 3 · Design patterns: where the training cut should be placed, and in what form

Written 2026-12-12 by a subagent. Read-only: this file is the only thing created or changed. views-hydranet was read at commit `d219a1b` (branch `research/baseline-scorecard`), views-pipeline-core at `63384fa`.

**The question.** Which design patterns make the last training month impossible to bypass, with the least machinery, in this codebase?

**How every claim is labelled.**
- **Checked**: I verified it in this session. For code: the file and line. For a book: the chapter and page, read from the library file with `pdftotext`.
- **Read**: taken from another report in this folder (00, 01, 02, or `LITERATURE_design_and_testing.md`). Not re-verified.
- **Inferred**: my reasoning. Where it explains *why* something happened it is written as a hypothesis with a test (section 6).

**Words used.**
- *Frame*: the table of months × grid cells that views-pipeline-core fetches. *Handler*: the `VolumeHandler` object that holds the frame as an array.
- *The cut*: the line of code that decides the last month training may use.
- *Partition table*: the dictionary of train and test month ranges per run type (`config_partitions.py` in views-models).
- *Sampler*: `VolumeSampler`, which draws training windows. *Planner*: `CurriculumLearner`, which sets how busy a cell must be before a window is drawn there.
- *Value object*: a small class that only holds values and cannot be changed after it is built (here: a first and a last month).
- *Keyword-only argument*: a function argument that the caller must write by name. Without a default value, Python refuses the call if it is missing.
- *Silent fallback*: when something needed is missing, the code continues with a substitute value and raises no error.
- *Hook*: a method that a parent class calls and a child class fills in.
- *Type checker*: a tool that reads type annotations and reports mismatches before the code runs. Python itself does not do this.

---

## 1. Conclusion

1. The cut belongs in the caller that already holds the partition table: `HydranetManager._train_model_artifact`. It should pass the last training month, as a plain integer, to the month filter that already exists in `_run_data_pipeline`. Then the handler given to training is already cut, and the sampler, the planner and the batch-normalisation recalibration cannot receive anything else. (Inferred from sections 2 and 3.)
2. `VolumeSampler.get_train_volume` should be deleted in the same change. A cut hidden inside a consumer is the demonstrated bug source, in two directions: production trains on 12 test months, and research scripts that cut correctly at month 456 lose a further 36 months (new finding, section 3.1).
3. The boundary should be a plain value passed by name, with no default. A value object is not justified here. views-pipeline-core already has one (`PartitionSet`) and no production code uses it (Checked), so a value object did not stop the bypass.
4. On error handling, the two sources that address it (*Clean Code* and Anaya) say to raise an error, not to substitute a value, unless the substitute is a correct answer. One origin instead of thirteen is not a correct answer. The two tests that require this fallback also contradict the repo's own ADR-003. *Clean Architecture*, the two *Design Patterns* entries and Fowler's assigned chapters do not address the question.
5. Strategy is unnecessary here: there is one rule and the run types differ by a number. Template Method is already in use in views-pipeline-core; nothing should be added in views-hydranet.
6. The total is about 2 lines added and 14 removed in production code, in 3 files, with no new class. My sources support the core of "Option A" from the earlier reading, and argue against three of its details (section 5.2).

---

## 2. What each source says

Each entry gives what the book says (Checked, with page) and what that means for this code (Inferred unless marked).

### 2.1 Martin (2008), *Clean Code*. Printed page numbers.

**Chapter 8, Boundaries (pp. 113–120).** About using code that another party owns.
- A broad structure received from outside should not be passed around the system: "If you use a boundary interface like `Map`, keep it inside the class, or close family of classes, where it is used. Avoid returning it from, or accepting it as an argument to, public APIs" (p. 115). The stated goal is "very few places in the code that refer to them" (p. 120).
- A boundary "should be supported by a set of outbound tests that exercise the interface the same way the production code does" (p. 118).
- *Here.* The partition table is owned by views-pipeline-core and views-models. The book's advice is to read it in one class (the manager) and hand plain values further in. It argues against letting the sampler or the training loop read the table themselves.

**Chapter 10, Classes (pp. 135–151).**
- A class should have one reason to change. The test offered: describe the class in about 25 words "without using the words 'if,' 'and,' 'or,' or 'but'" (p. 138).
- When to act: "the primary spur for taking action should be system change itself. If the `Sql` class is deemed logically complete, then we need not worry about separating the responsibilities... But as soon as we find ourselves opening up a class, we should consider fixing our design" (p. 147).
- The chapter also says "We want our systems to be composed of many small classes, not a few large ones" (p. 140).
- *Here.* `VolumeSampler` "draws training windows **and** decides where the test period starts" fails the 25-word test. The class has to be opened for #695 anyway, so p. 147 permits removing the second job now. The "many small classes" sentence is the one place this source pushes towards more machinery; see section 5.1.

**Chapter 17, Smells and Heuristics (pp. 285–314).** The entries that apply:
- **G22, Make Logical Dependencies Physical (pp. 298–299).** "The dependent module should not make assumptions (in other words, logical dependencies) about the module it depends upon. Rather it should explicitly ask that module for all the information it depends upon." *Here:* `get_train_volume` (`volume_sampler.py:58-65`, Checked) assumes the frame ends exactly `len(steps)` months after the last training month. That is an unstated assumption about what views-pipeline-core fetches. This heuristic describes #695 most directly.
- **G35, Keep Configurable Data at High Levels (p. 306).** A value known at a high level should not be buried in a low-level function: "Expose it as an argument to that low-level function called from the high-level function." *Here:* the manager knows the partition; the sampler is the low-level function.
- **G31, Hidden Temporal Couplings (pp. 302–303).** When step B must come after step A, make A return what B needs, "so there is no reasonable way to call them out of order." *Here:* "cut, then train" is such an order. If training can only be given the handler that the cut returned, training cannot run uncut.
- **G17, Misplaced Responsibility (pp. 295–296).** "Code should be placed where a reader would naturally expect it to be." *Here:* a reader does not look for the train/test boundary in a class named for window sampling (Read: 02 d.1, step 17).
- **G33, Encapsulate Boundary Conditions (p. 304).** "Put the processing for them in one place. Don't let them leak all over the code."
- **G15, Selector Arguments (pp. 294–295) and F3, Flag Arguments (p. 288).** An argument that selects which behaviour runs is discouraged. *Here:* `partition_bound=None` meaning "do not cut" is such an argument (`hydranet_manager.py:103, 183`, Checked).
- **G27, Structure over Convention (p. 301).** "Enforce design decisions with structure over convention." *Here:* see section 5.1 for what "structure" can mean in Python without a type checker.
- **G26, Be Precise (p. 301).** "If you decide to call a function that might return null, make sure you check for null." **G4, Overridden Safeties (p. 289).** **G3 and T5 (pp. 289, 314):** test every boundary condition.
- **G5, Duplication (pp. 289–290).** Says every duplication "represents a missed opportunity for abstraction" and points to Template Method and Strategy for similar algorithms. This conflicts with STANDARD.md; see section 5.1.

**Also read, outside the assigned chapters: chapter 7, Error Handling (pp. 110–111).** "If you are tempted to return null from a method, consider throwing an exception." "Returning null from methods is bad, but passing null into methods is worse."

### 2.2 Martin (2017), *Clean Architecture*. The library file has no printed page numbers; pages are PDF pages of the file in `full_books/`.

**Chapter 13, Component Cohesion (PDF pp. 117–123).** The Common Closure Principle: "Gather into components those classes that change for the same reasons and at the same times" (p. 119). Early in a project this principle matters more than reuse (p. 122).
- *Here.* When the partition table or the evaluation design changes, two things in views-hydranet must change together: which months training uses, and where the evaluation origins fall. The second is already in the manager (`hydranet_manager.py:379-391`, Checked). The principle puts the first beside it.

**Chapter 14, Component Coupling (PDF pp. 124–146).** Depend in the direction of stability (p. 132). In Python the pure-interface components that Java needs "don't exist at all" (p. 138).
- *Here.* views-hydranet depending on the partition table of views-pipeline-core is the correct direction. No interface class is needed to do so.

**Chapters 17–18, Boundaries (PDF pp. 168–187).** "Boundaries are drawn where there is an axis of change" (p. 180). In one program, a boundary crossing is "nothing more than a function on one side of the boundary calling a function on the other side and passing along some data" (p. 181).
- *Here.* The evaluation design changed (one origin became twelve on 2026-01-28 and thirteen on 2026-03-03; Read: 00 as corrected the same day) and the sampler did not. They change for different reasons, so the sampler should not hold knowledge about the test period. The crossing itself needs no more than a function call with one integer.

**Chapter 24, Partial Boundaries (PDF pp. 215–218).** "Full-fledged architectural boundaries are expensive" (p. 215). Lighter forms exist, but each "can also be degraded if that boundary never materializes" (p. 218), and with the lightest forms "nothing prevents this kind of backchannel other than the diligence and discipline of the developers" (p. 217).
- *Here.* This is the source's own warning against building an interface layer between the two packages for one integer. It is also an honest limit: no design in this chapter makes a bypass impossible; they make it visible.

### 2.3 Anaya (2018), *Clean Code in Python*. Printed page numbers.

**Chapter 4, The SOLID Principles (pp. 99–122).** One responsibility per class (pp. 99–102), with the clarification that this "does not mean at all that each class must have a single method" (p. 102). Protect your code from "things that are fragile, volatile, or out of our control" (p. 120).

**Chapter 9, Common Design Patterns (pp. 253–284).**
- Patterns should emerge, not be applied: "We should not force the application of a design pattern to the solution we are building" (p. 255). "Trying to force a pattern where it doesn't fit is a case of over-engineering" and "we will still have to remember the rule of three or more instances of the same problem before coming up with a generic solution" (p. 282).
- In Python a strategy is a function: "we would just pass functions as any other regular object; we don't need to encapsulate the strategy method into an object" (p. 283).
- On a missing result: a function "should do one of the following two things: Raise an exception [or] Return an object of the `UserUnknown` type. But in no case should it return `None`" (p. 281).

**Chapter 10, Clean Architecture (pp. 286–306).** With good separation "there will be a single rightful place to make the changes" (p. 287). On wrapping a dependency: "The important takeaway here is not the adapter, but the idea of hiding technical details as much as possible" (p. 305). The book closes: "they are just principles, not laws... practicality beats purity" (p. 306).

**Also read, outside the assigned chapters: chapter 3, p. 61.** Replacing a failed result with a default value ("value substitution") "has to be carefully chosen for cases where the substituted value is actually a safe option. Making this decision is a trade-off between robustness and correctness... we cannot afford to provide users (or other parts of the application) with erroneous results. In these cases, we opt for correctness."

### 2.4 Gamma, Helm, Johnson & Vlissides (1994), *Design Patterns*. Printed page numbers.

**Strategy (pp. 315–323).** Purpose: "Define a family of algorithms, encapsulate each one, and make them interchangeable" (p. 315). Use it when classes "differ only in their behavior", when "you need different variants of an algorithm", or when a class has "multiple conditional statements" choosing a behaviour (p. 316). Costs the authors list themselves: "Clients must be aware of different Strategies... use the Strategy pattern only when the variation in behavior is relevant to clients" (p. 318), and "Increased number of objects" (p. 318).

**Template Method (pp. 325–330).** Purpose: "Define the skeleton of an algorithm in an operation, deferring some steps to subclasses" (p. 325). The sample code shows "how a parent class can enforce an invariant for its subclasses": the parent's method does the required set-up itself and only then calls the step the child fills in (p. 329).

Relevance to this code is assessed in section 4.

### 2.5 Fowler (2018), *Refactoring*, 2nd edition. The library file has no printed page numbers. "p." is the print page taken from the book's own cross-references; "file p." is the PDF page.

**Chapter 7, Encapsulation.**
- **Encapsulate Record (p. 162; file pp. 183–185).** Dictionaries "aren't explicit about their fields. The only way I can tell if they use start/end or start/length is by looking at where they are created and used. This isn't a problem if they are only used in a small section of a program, but the wider their scope of usage, the greater problem I get."
- **Replace Primitive with Object (p. 174; file pp. 199–200).** Make a small class for a value "as soon as I realize I want to do something other than simple printing" with it, because that logic "can quickly end up being duplicated around the code base."
- **Extract Class (p. 182) and Inline Class (p. 186; file pp. 208–213).** Split a class when a subset of its data and methods belongs together; fold a class back "if a class is no longer pulling its weight."
- **Remove Middle Man (p. 192; file p. 219).** "It's hard to figure out what the right amount of hiding is... I can adjust my code as time goes on."

**Chapter 11, Refactoring APIs.**
- **Replace Query with Parameter (p. 327; file pp. 366–367).** When a function reads "something in the function's scope that I'm not happy with", replace it with a parameter, "shifting the responsibility of resolving the reference to the caller." The cost is stated too: "I force my caller to figure out how to provide this value."
- **Replace Parameter with Query (p. 324; file pp. 362–364).** The opposite move. "The parameter list to a function should summarize the points of variability of that function."
- **Remove Flag Argument (p. 314; file pp. 350–352).** An argument is a flag when callers set it "to a literal value" and the function uses it "to influence its control flow."
- **Preserve Whole Object (p. 319; file pp. 356–357).** Pass the whole record instead of values taken from it, except "if I don't want the called function to have a dependency on the whole."
- **Separate Query from Modifier (p. 306; file pp. 342–343).** A function that returns a value should have no observable side effects.

**Also read, outside the assigned chapters.** Split Phase (ch. 6, p. 154): divide code that does two things "into two sequential phases". Introduce Parameter Object (ch. 6, p. 140): for "groups of data items that regularly travel together, appearing in function after function"; Fowler's own example is a range with a minimum and a maximum. Introduce Assertion (ch. 10, p. 302): an assertion states an assumption; its failure "indicates a programmer error".

---

## 3. Recommendations for this code

### 3.1 The demonstrated bug sources (what a recommendation must remove to be accepted)

| # | Bug source | Evidence |
|---|---|---|
| S1 | The last training month is *derived* from `len(steps)` and the frame length. It is not read from the partition table. | Checked: `volume_sampler.py:58-65`. Read (02, simulation): calibration trains on 121–468, validation on 121–516, forecasting stops 36 months early. |
| S2 | Two consumers are built from one uncut handler on adjacent lines, and only one of them cuts. | Checked: `training_engine.py:1571, 1573`; `curriculum.py:68` reads `self.handler.data` whole. Read (02, N3). |
| S3 | **New in this part.** A cut hidden in a consumer cuts a second time when the caller has already cut. At least five research scripts filter the frame to months 121–456 and then go through the sampler, which removes 36 more. | Checked: `reports/2026-10-18_gate_underdispersion_prereg/results/e6c_power.py:62-73`, `e7_bn_window_screen.py:183-190`, `e6d_align.py:33`, `reports/2026-10-13_composition_arm_outcome/r3_per_target.py:77`, `r2_loss_scale.py:130`; each then builds `VolumeSampler` on that handler and calls `get_batch` or `get_train_volume`. `r2_loss_scale.py:21-23` says so itself: "the population must be the one training actually saw... months 121-456 minus the 36-step horizon = 121-420". `steps` has 36 entries in the config `e6c_power.py` loads (Checked: `views-models/models/amber_kestrel/configs/config_hyperparameters.py:147`). Inferred, not run: those scripts sample months 121–420. Read (02, simulation): production calibration training used 121–468. If both hold, the two populations differ by 48 months. |
| S4 | The bound is an optional argument with default `None`, so a caller can leave the decision out and nothing complains. | Checked: `hydranet_manager.py:103`; the training call at `:279` passes nothing. |
| S5 | Silent fallbacks, required by tests: a missing partition gives one origin and no bound; an empty `steps` gives the whole frame. | Checked: `hydranet_manager.py:381-390`; `volume_sampler.py:61-62`; `tests/test_lifecycle_integration.py:403-429`; `tests/test_volume_sampler.py:82-87, 128-132`. |
| S6 | Tests and documents state the derived rule as the intended one. | Read (01 §2; 02 c.1, c.4). |

### 3.2 Four concrete shapes, measured against this code

Counts are production lines in `views_hydranet/`. "Tests" counts call sites that must change. All Checked by reading the cited lines and by `command grep`, except where marked.

| Shape | What changes | Lines | Files | New concepts | Tests to change | Removes |
|---|---|---|---|---|---|---|
| **A. Plain integer, cut once in the manager** | `_train_model_artifact` reads the last training month from the partition table and passes it to the existing filter (`hydranet_manager.py:183-185`). `get_train_volume` is deleted. `training_engine.py:1577` reads `handler.shape`. | +2, −9, 2 edited | 3 | 0 | 3 assertions in `test_volume_sampler.py`; 4 mock lines in 3 files | S1, S2, S3; half of S5 |
| **B. A plus a keyword-only argument with no default** | `_run_data_pipeline(self, viz, *, partition_bound: int \| None)`. The forecast call at `:376` writes `partition_bound=None`. | 0 net (2 edited) | 1 | 0 | 7 calls of `_run_data_pipeline(viz)` in 4 test files | S4 |
| **C. A new value object in views-hydranet** (for example a frozen `TrainingWindow(first_month, last_month)`), passed through `train_model_artifact` and `training_loop`, which then cuts | new class about 15 lines; a new handler method to slice by month number about 12; 2 signatures; 2 lines for the cut | about +35 | 4–5, one of them new | 1 class, 1 method, 1 argument passed through two functions | 30 calls of `training_loop` and 6 of `train_model_artifact` | S1, S3; S2 only if every consumer is built from the cut copy, because the uncut handler stays in scope inside a 465-line function |
| **D. The existing value object** `PartitionSet` from views-pipeline-core, used only in the manager | one import; `PartitionSet.from_dict(self._partition_dict, run_type)`; `.train.end`, `.test.start`, `.test.end` replace the index pairs | about 0 net | 1 | 0 new classes here; 1 concept to look up in another repository | as A | nothing beyond A |

**Why C is rejected.**
- Fowler's conditions for it are not met. First and last month do not "travel together... in function after function" (p. 140): under A they travel no further than one call. Nothing is done with the value beyond one comparison (p. 174).
- It is weaker than A on the main requirement. Under A no uncut handler exists inside training. Under C one does.
- This codebase already contains the experiment. `views_pipeline_core/domain/temporal.py:39-72` defines `PartitionSet`: frozen, checks at construction that training ends before the test period starts. It exists since release 2.3.0 (Checked: `git tag --contains a25f35e`). No production file in views-pipeline-core, views-hydranet, views-stepshifter, views-r2darts2 or views-baseline uses it (Checked: `command grep`; the only hits are its own definition, its own tests and a list of public names). A value object that nobody is required to construct prevented nothing.
- Python does not enforce the type at run time, and CI runs no type checker (Checked: `.github/workflows/ci.yml` runs `ruff` and `pytest` only).

**Why D is not recommended now.** It costs no new class and gives names in place of `["train"][1]`. But unpacking the tuple gives the same names with nothing to look up: `train_start, train_end = partition["train"]`. views-stepshifter already does exactly this (Checked: `views_stepshifter/models/stepshifter.py:25-26`). D's one extra check, that training ends before the test period begins, addresses no demonstrated bug. Reconsider D only if month arithmetic on the partition appears in a third place in views-hydranet.

### 3.3 The ordered list

R1 and R2 must go in one change. With R1 alone, the sampler would cut 36 months off an already-cut handler (S3).

**R1. Read the last training month from the partition table, in the manager.**
- *Where.* `views_hydranet/manager/hydranet_manager.py`, `_train_model_artifact`, line 279.
- *Sketch (not applied, not run).*
  ```python
  # The last training month comes from the partition table, never from len(steps) (#695).
  _, train_end = self._partition_dict[self.configs["run_type"]]["train"]
  handler, scaler, sniffer = self._run_data_pipeline(viz, partition_bound=train_end)
  ```
- *Cost.* +2 lines, 1 file, no new concept. *Undo:* revert three lines.
- *Removes.* S1. The decision is then one line, next to the evaluation lookup in the same file.
- *Sources.* Clean Code G22, G35, G17, ch. 8 p. 115; Clean Architecture ch. 13 p. 119; Fowler, Replace Query with Parameter and Split Phase.
- *Effect per run type (Inferred from the partition values; Read: 02).* Calibration trains on 121–456 (today 121–468). Validation on 121–504 (today 121–516). Forecasting on every month of its frame (today 36 fewer). The forecasting change alters production models; whether and when to apply it is the owner's decision (Read: LITERATURE §4.6).

**R2. Delete `VolumeSampler.get_train_volume`.**
- *Where.* `views_hydranet/utils/volume_sampler.py:58-65`; line 126 becomes `train_vh = self.handler`; `views_hydranet/train/training_engine.py:1577` becomes `handler.shape`.
- *Cost.* −9 lines, 2 edited, 2 files, one concept fewer. `curriculum.py` needs no change. Tests: `tests/test_volume_sampler.py:82-87` and `:128-132` are replaced by a test on months, `:373-389` is edited, and the mock lines at `tests/test_train_loop.py:193, 247`, `tests/test_degenerate_configs.py:133`, `tests/test_optimization_gate.py:117` are removed. *Undo:* revert.
- *Removes.* S1, S2, S3 and the `if not steps` fallback of S5. The sampler, the planner (`training_engine.py:1573`), the recalibration (`:1490-1492`) and the window plot (`:1697`) are all built from the one handler passed into `training_loop`, so they can only see cut data (Checked: there is no other handler in that function).
- *Delete, do not keep as a method that returns everything.* A method named `get_train_volume` that no longer cuts would mislead a reader (Clean Code G17). Deleting it makes the two research scripts that call it stop with an error if they are run again, which is the desired outcome for S3.
- *Sources.* Clean Code ch. 10 pp. 138, 147; G31; Fowler, Extract Class and Inline Class.

**R3. Make the bound keyword-only with no default.**
- *Where.* `hydranet_manager.py:100-104`: `def _run_data_pipeline(self, viz, *, partition_bound: int | None)`. The forecast branch at `:376` writes `partition_bound=None`.
- *Cost.* 0 lines net, 1 file, no new concept; 7 test calls gain the keyword. *Undo:* restore the default.
- *Removes.* S4. Python itself refuses a call that leaves it out (Checked in this session: `TypeError: f() missing 1 required keyword-only argument: 'partition_bound'`). No type checker is needed.
- *Sources.* Fowler p. 324 (the parameter list states the points of variability); Clean Code G35. The remaining `None` is a deviation from two sources; see section 5.2.

**R4. Remove the silent partition fallback on the evaluation side.**
- *Where.* `hydranet_manager.py:379-391`, the non-forecast branch of `_setup_evaluation`.
- *Sketch (not applied, not run).*
  ```python
  run_type = self.configs["run_type"]
  time_steps = len(self.configs["steps"])
  test_start, test_end = self._partition_dict[run_type]["test"]
  handler, scaler, sniffer = self._run_data_pipeline(viz, partition_bound=test_end)
  num_windows = test_end - (test_start - 1) - time_steps + 1
  origins = get_rolling_origin_indices(handler.shape[0], time_steps, num_windows)
  ```
- *Cost.* 11 lines become 6, 1 file, one branch fewer. The two tests at `tests/test_lifecycle_integration.py:403-457` are changed to expect an error. *Undo:* revert.
- *Removes.* The rest of S5. No real run changes: a real run cannot reach the fallback, because views-pipeline-core refuses a missing partition earlier (Read: 02, H7b).
- *Sources.* Anaya p. 281 and p. 61; Clean Code G26 and ch. 7 p. 110. The repo's own ADR-003, Law 1, already says "We strictly reject silent error handling, magic fallbacks" (Checked: `docs/ADRs/active/003_philosophy_of_engineering_and_semantic_authority.md:8-9`).

**R5. Correct the documents that state the old rule.** The list is in 01 §2 and 02 c.4 (Read). No code. Removes S6.

**Stopping point.** After R5. Net production change: about +2 and −14 lines, in 3 files, no new class, function or module.

**Files that are fine as they are for this question.** `utils/curriculum.py`, `utils/volume_handler.py` (no slice-by-month method is needed), `utils/feature_scaler.py`, `utils/data_fetcher.py`, `train/train_model.py`, and `train/training_engine.py` apart from line 1577.

---

## 4. What the sources suggest that we should NOT do here, and why

1. **A Strategy for the cut.** Rejected. The pattern is for "a family of algorithms" (GoF p. 315). Here there is one rule, "keep months up to the last training month", and the three run types differ by a number. None of the conditions on GoF p. 316 holds. Anaya p. 283: in Python a strategy is a function. The code already uses that form where it fits: the sampler picks one of four anchor functions by name (Checked: `volume_sampler.py:48-55`; `sampling_strategies.py:101-106`). It removes no bug source.
2. **A new Template Method in views-hydranet.** Rejected. The pattern is already present one level up: `_execute_model_training` in views-pipeline-core calls the `_train_model_artifact` hook (Checked: `views_pipeline_core/managers/model/model.py:1304-1349` and `:627`). GoF p. 329 shows the strongest use: the parent does the required step itself before calling the child. Applied here, views-pipeline-core would cut the frame and no model family could train on test months. That would change the hook for four model packages, because the hook receives no data today (Checked: `model.py:627`). It is a question about the join between repositories and belongs to part 4. It is not part of a views-hydranet fix.
3. **An interface or adapter layer around the partition table.** Rejected. Clean Architecture ch. 24 p. 215 calls full boundaries expensive. Anaya p. 305 says the point is hiding details, "not the adapter". One read in one method already meets Clean Code ch. 8's "very few places".
4. **A new value object or a distinct "training volume" type.** Rejected; reasons in 3.2 (shape C).
5. **Reading the partition inside the training loop from the configuration dictionary.** The table is in that dictionary by accident of merging (Read: 02). Using it there would repeat S1 in a new form: a hidden dependency on a key that is not declared in the configuration schema. The schema file itself records that reading undeclared keys "cost one confounded arm" (Checked: `utils/config_initializer.py:295`). Clean Code ch. 8 and Fowler's Replace Query with Parameter both point the other way.
6. **Passing the last training month down into the sampler and the planner.** Two consumers would each cut, and a third (the recalibration) would have to remember to. That is S2 again.
7. **A private helper `_partition_for_run_type()`.** Not needed. Indexing the dictionary directly already raises `KeyError: 'validation'` for a missing run type (Checked in this session), and the parent class logs and re-raises any training error (Checked: `views_pipeline_core/managers/model/model.py:1339-1347`). Two look-ups in one file are below the threshold for a shared helper (STANDARD.md; Anaya p. 282).
8. **A permanent run-time check after the filter** ("the last month present must equal the bound"). Not recommended as part of this fix; see 5.2.
9. **Moving the filter to an earlier line in `_run_data_pipeline`.** Not needed now. Nothing between the fetch and the filter stores a statistic of the data (Read: 02, B1, B2, B14). Move it only if a scaler that learns from data is ever added.
10. **Applying "many small classes" (Clean Code p. 140) or "every duplication is a missed abstraction" (G5) to this fix.** Both conflict with STANDARD.md. The same chapter's p. 147 gives the rule that fits: change a class when you have to open it, and otherwise "leave [it] alone".

---

## 5. Where the sources disagree

### 5.1 With each other

| Topic | One side | Other side | What I take for this code |
|---|---|---|---|
| How readily to add a class | Clean Code p. 140 (many small classes), G5 p. 289 | Anaya p. 282 (rule of three; forcing a pattern is over-engineering); Clean Architecture ch. 24; Fowler p. 186 (fold back a class that is "not pulling its weight") | No new class. Fowler's own entry conditions (pp. 140, 174) are not met. |
| Should a function look a value up itself, or be given it? | Fowler p. 324: let the function find it, to "simplify life for callers" | Fowler p. 327 and Clean Code G35: make the caller pass it | Pass it. Training and evaluation need different months for the same run type, so only the caller knows which. Fowler calls this a tension he "cannot reliably get right". |
| Pass the whole record or one value? | Fowler p. 319: pass the whole | Clean Code p. 115: do not pass a boundary structure onward; Fowler's own exception on p. 319 | One integer. Passing the table would move the train-or-test choice into the pipeline. |
| "Enforce with structure" | Clean Code G27 p. 301: base classes with abstract methods | Clean Architecture p. 138 and Anaya ch. 9: Python does not need them | Without a type checker, the structure Python enforces by itself is a missing required argument, a missing method and a missing key. R2, R3 and R4 use exactly these three. |
| Missing value: substitute or raise? | Anaya pp. 280–281 and Clean Code p. 110 describe an object that stands in for "nothing" so the caller does not fail | Anaya p. 61: only when the substitute is safe; otherwise "we opt for correctness" | Raise. One origin in place of thirteen measures a different quantity under the same name. GoF p. 320 allows a default for *optional* behaviour; the partition is not optional. |

### 5.2 With Option A (`LITERATURE_design_and_testing.md` §1.2 and §4.1)

**Agreement.** The position of the cut (the manager), the plain value, removing the cut from the sampler, the required keyword, and the rejection of its options B and C. Shapes A and B above are Option A's items 2, 3 and 5.

**Disagreement, or something smaller.**
1. **Item 1, the helper `_partition_for_run_type()`.** My sources do not require it and STANDARD.md argues against it. Direct indexing fails loudly with no added lines (section 4, point 7).
2. **Item 4, the run-time check after the filter.** I would leave it out. (a) views-pipeline-core already checks that the fetched frame covers exactly the requested months (Read: 02, P11), so in a real run the check could not fail. The manager's own comment rejects such a check as "a guard that cannot fire" (Checked: `hydranet_manager.py:208`). (b) It can fail wrongly: in a forecasting run with an override month the frame ends earlier than the partition's training end (Checked: `views_pipeline_core/data/partitions.py:84-92`; Inferred consequence). (c) Fowler p. 302: an assertion is for a programmer error; STANDARD.md prefers a bounded change to a permanent guard. Reconsider only if hypothesis H2 in section 6 finds a real run with a short frame.
3. **Item 3, passing `partition_bound=None` explicitly.** Clean Code p. 111 ("passing null into methods is worse"), G15 and Fowler p. 314 all argue against an argument whose `None` selects "do not cut". The stricter form is: every caller passes a month, and the forecast path passes the end of its own training range. That removes one `if`, but it changes the forecast path, which works today, and it meets the override-month case of point 2(b). I recommend keeping the single explicit `None` and recording it as a known deviation.
4. **Item 5, the alternative "make it `return self.handler`".** I recommend deletion only (R2). Option A did not have finding S3.
5. **The claim that `_run_data_pipeline` is "the only call site that builds the training handler".** True for the package. Not true for the repository: nine research scripts under `reports/` build a handler and a `VolumeSampler` themselves (Checked: `command grep -rl "VolumeSampler("`). After R2 they receive no hidden cut, which for the five in S3 is the correction. No design here controls a script that enters below the manager; Clean Architecture p. 217 says as much.

---

## 6. Open questions, as hypotheses with tests

| # | Hypothesis (Inferred) | Test that would settle it |
|---|---|---|
| H1 | After R1 and R2, no object inside `training_loop` can contain a month after the last training month. | Build a small frame in which every month after the training end holds an impossible value. Run `_train_model_artifact` with the real pipeline and the tiny test model. Assert that no training window contains the value. `tests/test_temporal_causality_audit.py:94-120` does the same for forecasting (Read: 02). Part 7 owns the test design. |
| H2 | A HydraNet forecasting run with an override month receives a frame that ends before the partition's training end. | The code allows it (Checked: `partitions.py:91-92`). Search the run logs and command lines of past forecasting runs for the override option. Not done. |
| H3 | Removing the sampler's cut changes the numbers in tests that train on hand-built handlers with `steps` of 1 to 3, including the recorded weights in `tests/golden/body_loop_golden.json`. | Apply R2 on a branch and run the suite. Prediction: the two `test_volume_sampler.py` tests fail as intended, the golden comparison fails because the windows are 1 to 3 months longer, the rest pass. Not run. |
| H4 | The five research scripts in S3 sampled months 121–420. | In `e6c_power.py`, print the first and last value of the month channel of `tvh` after line 73. Not run. If confirmed, every result that states "the population training actually saw" from these scripts refers to a different set of months than production training. |
| H5 | The cut was written inside the sampler because, in the original pipeline, the frame was the training range plus exactly 36 months, so "drop the last 36" and "stop at the training end" were the same statement. | Part 0 reports this from the old code (Read: 00, row "to 2025-01-30"). Nothing further is needed. |
| H6 | `PartitionSet` has no users because it was added in a domain-layer refactor (commit `a25f35e`, 2026-04-08) and the managers were never changed to use it. | `git log -S PartitionSet` in views-pipeline-core, and ask its maintainer. It matters only if shape D is reconsidered. |
| H7 | A `KeyError` raised in `_setup_evaluation` is logged before the run stops, as it is for training. | Read the `except` block of `_execute_model_evaluation` (`model.py:1351-1606`). I checked the training block only (`:1339-1347`). |

I do not know whether any past forecasting run used an override month (H2), and I did not run any test or script.

---

## 7. Absent sources

Every assigned chapter was found in the library and read in this session. Nothing in this report is written from memory.

| Item | Status |
|---|---|
| Martin, *Clean Architecture* (2017), ch. 13, 14, 17, 18, 24 | Present. The file has no printed page numbers; PDF pages of `full_books/Clean Architecture A Craftsman Guide to Software Structure and Design.pdf` are cited. |
| Fowler, *Refactoring* 2e (2018), ch. 7 and 11 | Present. The file has no printed page numbers (its README says so). Print pages are taken from the book's own cross-references; file pages are also given. |
| Fowler's web-edition refactorings "Replace Error Code with Exception", "Replace Exception with Precheck" and "Return Modified Value" | **Absent** from the library file (Checked: no match for any of the three titles). They would bear on section 5.1, last row. From memory, unverified: they belong to the online edition of the same book, Fowler, M. (2018), *Refactoring: Improving the Design of Existing Code*, 2nd ed., Addison-Wesley, ISBN 978-0-13-475759-9, https://refactoring.com/catalog/. |
| Read in addition to the assignment, all present | *Clean Code* ch. 7; Anaya ch. 3 p. 61; Fowler ch. 6 (Split Phase, Introduce Parameter Object) and ch. 10 (Introduce Assertion). Each use is marked "outside the assigned chapters". |
