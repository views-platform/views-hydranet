# Part 8 · Readable code: a standard that can be measured, and a short list of moves for the path data → trained model → forecast

Written 2026-12-12 by a subagent, at commit `d219a1b` (branch `research/baseline-scorecard`). This file is the only thing written. No code, test or document was changed, and no test was run.

**Labels.** **Checked** = I read the code line, the source page, or ran a read-only command in this session. **Read** = taken from another report in this folder (00, 01, 02) and not re-verified. **Inferred** = my reasoning from Checked facts. A paragraph that ends with one label carries it for every sentence in it.

**Terms.** *The package* = the folder `views_hydranet/`. *The path* = the code a run goes through from the data on disk to a trained model to a forecast. *The cut* = the line that decides the last month used for training (`views_hydranet/utils/volume_sampler.py:58-65`). *A pure move* = a file or a whole function changes place and nothing inside it changes. *The register* = `reports/technical_risk_register.md`. *ADR* = architecture decision record (`docs/ADRs/`). *CIC* = class intent contract (`docs/CICs/`).

---

## 1. Conclusion

1. **No file has to move for #695 to be fixed.** Two small steps before the fix put it in a place you can find: a comment-only edit in the two functions where the frame reaches training, and a file of its own in `train/` for the cut. (Inferred)
2. **Five more steps make the path readable from the folder list alone, and then the list ends.** Shorten the incident comments in four files; put a list of sections at the top of the long files; move 14 files out of `utils/` into `train/`, `forecast/` and a new `data/`. All are comment edits or pure moves. (Inferred)
3. **I do not propose splitting `training_engine.py` (1,970 lines) or `hydranet_inference.py` (1,619 lines).** The sources do not support splitting by length alone, and one existing test would keep passing while no longer looking at the code it guards. The condition for doing it later is in section 5. (Checked for the tests; Inferred for the advice)
4. **The standard is six rules.** Five are measured by a command; for honest names I found no command, only a list. The thresholds are fixed lists of exceptions that may only get shorter, so a file that is fine is never touched. (Inferred)
5. **The sources disagree on function length and on comments.** Ousterhout and McConnell's data fit this code. Martin's "hardly ever 20 lines" does not, and he writes that he has no evidence for it. (Checked)
6. **Incident history leaves the comments, but the reason stays.** Ousterhout argues against keeping a reason only in the git log. The proposed rule keeps one to three lines of "why" in the code, with a pointer to the register entry, the issue, or the test that fails if the hazard returns. (Checked)
7. **Something relevant already exists that wave 1 did not mention:** `docs/standards/physical_architecture_standard.md` already demands one class per file and lists a `data/` folder that does not exist. The proposal fits it. (Checked)
8. **Do none of the moves** if you cannot check equal model weights on your own machine, if several branches with package changes are still in use, or if you would not read each move commit yourself. Section 9 gives the list. (Inferred)

---

## 2. What each source says

### Ousterhout, *A Philosophy of Software Design* (1st ed., 2018)
The library copy is an e-book without printed page numbers, so sections are cited. All Checked.
- **§4.4–4.6 (deep modules).** A *module* is anything with an interface: a function, a class, a file. It is *deep* when it does a lot behind a small interface. He calls the belief that more and smaller classes are better "classitis": it "may result in classes that are individually simple, but it increases the complexity of the overall system". He names the rule "Any method longer than N lines should be divided into multiple methods" as one cause.
- **§9 (together or apart).** Splitting has costs: more pieces to find, more interfaces, and related code ends up apart. "If there are dependencies between the components, then separation is bad: developers will end up flipping back and forth between the components." Keep together what shares information (§9.1) or cannot be understood alone.
- **§9.8.** "Length by itself is rarely a good reason for splitting up a method." "Methods containing hundreds of lines of code are fine if they have a simple signature and are easy to read." Split only by taking out a subtask whose reader needs to know nothing about the parent. Warning sign: two pieces that can only be understood by reading both.
- **§12.1, §13.6, §16.3, §16.4 (comments).** Comments hold what code cannot: the reason, and what is not obvious. §13.6: for a bug fix with a written bug report, "the comment can refer to the issue in the bug tracking database rather than repeating all its details". §16.3 is titled "Comments belong in the code, not the commit log": a subtle problem that motivated a change must be visible in the code, or someone undoes the fix. §16.4: document a decision once, and point to it from elsewhere.
- **§14.2–14.3 (names).** A name seen alone should let the reader guess what the thing is "and, just as important, what it is not".
- **§17.2 (consistency).** "Don't change existing conventions… reconsidering established conventions is rarely a good use of developer time."
- **§18.** Code is obvious when the reader's first guess about it is right.

### McConnell, *Code Complete*, 2nd ed. (2004)
All Checked, pages as printed.
- **Ch 7.4, pp. 173–174 (routine length, with data).** Basili and Perricone 1984: errors per line fell as routines grew, up to 200 lines. Card et al. 1986: routines of 32 lines or fewer were not cheaper or less faulty. Selby and Basili 1991: routines under 143 statements had 23% more errors per line but were 2.4 times cheaper to fix. Jones 1986: the most error-prone routines were over 500 lines. His advice: let a routine grow "up to 100–200 lines" (lines that are neither comment nor blank), and "if you want to write routines longer than about 200 lines, be careful". Let cohesion, nesting and "number of comments needed to explain the routine" decide, "rather than imposing a length restriction per se".
- **Ch 7.5, p. 178.** "Limit the number of a routine's parameters to about seven."
- **Ch 31.8, pp. 768–773.** In a class: header comment, constructors, public routines, private routines. "Put only one class in each file unless you have a compelling reason to do otherwise." "A file should hold a collection of routines that supports one and only one purpose." "Give the file a name related to the class name."
- **Ch 32, pp. 786–798.** Three kinds of comment are acceptable in finished code: what code cannot say, intent, and summary (p. 788). IBM studies found clarity peaked at about one comment per ten statements; "more comments also reduced code understandability" (p. 792); he warns against making that a quota. "Comments should explain why the code works now, not why the code didn't work at some point in the past"; such notes "are handled better by version-control software" (p. 794). "Document surprises" (p. 798).
- **Ch 27, p. 652, Table 27-1.** Errors per thousand lines rise with program size: 0–40 for 2,000–16,000 lines, 0.5–50 for 16,000–64,000. The package has 17,448 lines. The chapter says nothing about file size.
- **Ch 24, pp. 579–584 (refactoring).** Used in section 9.

### Martin, *Clean Code* (2008)
All Checked.
- **Ch 3, p. 34.** "Functions should hardly ever be 20 lines long." In the same paragraph: "This is not an assertion that I can justify. I can't provide any references to research."
- **Ch 3, p. 37; ch 5, p. 84.** Read a file top-down: the caller above the functions it calls.
- **Ch 5, pp. 76–77.** Seven Java projects: files "typically 200 lines long, with an upper limit of 500". He adds that this "should not be a hard and fast rule".
- **Ch 4, pp. 54, 58, 63, 70.** "Comments are always failures" (p. 54). He allows a "warning of consequences" (p. 58). He rejects change logs in comments (p. 63) and "interesting historical discussions" (p. 70).
- **Ch 2, pp. 18–19, 27.** Names that reveal intent; no misleading names; use the word from the problem domain where no technical word exists.

### Nelson, *Software Engineering for Data Scientists* (2024)
E-book without stable page numbers; chapter and section headings are cited. All Checked. This book is written for a reader like you, so I weigh it above Martin where they differ.
- **Ch 8, "An Example Machine Learning Project".** "One strategy is to use one file per step in the project": load data, make features, train, analyse. Her example tree also has a `utils.py`, for helper functions "that are reused in many places".
- **Ch 9, "Names".** "Put related files into subfolders rather than using prefixes." "Good module names are specific rather than generic: `data_preprocessing_utils.py` is better than `utils.py`."
- **Ch 8, "Refactoring".** "You should refactor your code only when you have a specific reason to do so. If your code is working correctly and satisfying all its requirements, there's no need to refactor it." Tests first. Then: one small change, run the tests, commit.
- **Ch 9, "Comments".** A good comment "adds caveats, summarizes information, or explains something not already in the code".

### Ernst et al., *Technical Debt in Practice* (2021)
No printed page numbers in the library copies. All Checked.
- **Case study C (the ALMA radio telescope).** A project of over 2 million lines and many teams. Almost nothing in it is about file layout. Two points apply here. Debt came from "adding workarounds instead of fixing the real problem". And each component assumed inputs that "are mocked while development proceeds", so faults showed only when the parts were joined. The second is the test picture part 2 found here (Read, 02 section c).
- **Ch 4, section "Avoiding Design Debt" (the one before the summary).** "Refactoring is not without its own risks. Bugs often go up, in the short term, immediately after a refactoring."
- **Ch 5, §5.1.3 and §5.4.2.** "Refactoring… should always be justified in terms of return on investment." Keep each change to one purpose: "adding multiple code changes in the same review makes it harder to roll back".

### Fowler, *Refactoring* 2nd ed. (2018), ch 2–3; Feathers, *Working Effectively with Legacy Code* (2004), ch 16, 20, 22, 23
Used for section 9. Checked there.

### Where the sources disagree, and which fits here

| Question | Martin | Ousterhout | McConnell / Nelson | What fits this code |
|---|---|---|---|---|
| How long may a function be? | Under 20 lines; no evidence, by his own statement (p. 34) | Length is not the test; a simple interface is (§9.8) | Up to 100–200 code lines shows no more errors; careful above 200 (McConnell p. 174) | **Ousterhout and McConnell.** `_process_sequence` has 288 code lines and 34 parameters (Checked). Cut into 20-line pieces it would become about 15 functions that pass the same 34 values to each other. The parameter count is the measurable problem, not the length. |
| Are comments good? | "Always failures"; write a function instead (p. 54) | Necessary; they carry the reason (§12.1) | Intent and surprises yes, history no (McConnell pp. 788, 794, 798) | **Ousterhout, with McConnell's limit.** The long comments here mostly record a hazard a function name cannot hold. See section 7. |
| Where does the history of a bug go? | Version control (p. 63) | In the code if a later reader needs it; a pointer to the bug report is enough (§13.6, §16.3) | Version control (McConnell p. 794) | **A one-line reason in the code plus a pointer.** This repo already has a register and issues to point to. |
| Order inside a file? | Caller first (p. 37) | Follow the convention the file already has (§17.2) | Constructor, public, private (McConnell p. 768) | **Keep today's order and state it at the top.** The long files here put helpers first and the entry point last (Checked: `training_loop` is the last function of `training_engine.py`, `generate_posterior_samples` the last method of `HydraNetInference`). Reordering 1,970 lines to follow Martin changes nothing a reader needs. |
| A `utils` file? | — | — | Nelson's example has one (ch 8) but she prefers specific names (ch 9) | **Your rule** (STANDARD.md: no folders of unrelated helpers). Nelson's own ch 9 supports it. |

---

## 3. The readability standard

Numbers are Checked with the script in the appendix or the command shown. "Code lines" means lines that are not blank, not comment and not docstring, which is McConnell's definition.

| # | Rule | How it is measured | Today | Threshold | Where the number comes from |
|---|---|---|---|---|---|
| R1 | A file over 500 lines must be able to state its one job. | `find views_hydranet -name '*.py' \| xargs wc -l \| awk '$1>500'` | 8 files over 500, 4 of them over 1,000 | No file outside today's eight passes 500. The eight are a fixed list that may only get shorter. Passing 500 is a reason to list the file's jobs, not an order to split. | 500 is from Martin p. 77 only, and describes seven Java projects. Ousterhout argues against any length rule. |
| R2 | No new function over 200 code lines or over 7 parameters. | appendix script | 5 functions over 200 code lines (12 over 100). 11 functions with more than 7 parameters; the largest has 34. | No new ones. The existing ones are listed and not split by this proposal. | McConnell p. 174 and p. 178. |
| R3 | A file sits in a folder named for its step, and is named for its one class or job. Nothing new goes into `utils/`. | `ls views_hydranet/utils \| wc -l`; `ls views_hydranet/utils/utils*.py`; line share of `utils/` | `utils/` holds 34 of 65 files and 10,616 of 17,448 lines (60.8%). 4 files are named `utils*.py`. | After the moves: 20 files, about 5,700 lines (33%), 3 files named `utils*.py`. No new file in `utils/`. | No source gives a number. McConnell p. 771; Nelson ch 9; `docs/standards/physical_architecture_standard.md` §1–2. |
| R4 | A file over 500 lines starts with a list of its sections in order, in at most 10 lines. In a class the constructor comes first. Existing functions are not reordered. | appendix script for the missing docstrings and the class order; whether a docstring lists the sections needs a reader | Of the 8 files over 500 lines, 2 have no module docstring. None of the three I read on the path lists its sections (`training_engine.py:1-10`, `hydranet_manager.py:1-7`, `hydranet_inference.py` has none). 2 classes do not start with `__init__`, one of them on the path. | The three path files that move B2 edits get the list, and the manager's constructor comes first. The other five files get the list when they are next edited. | No number in any source. McConnell p. 768; Ousterhout §17.2. |
| R5 | One quantity has one name, and month ranges use the words of the partition table (train, test, origin, horizon). | No command measures whether a name is honest. Stand-in: the list in section 4, and `command grep -rnE '\[.steps.\]\|\[.time_steps.\]' views_hydranet` | The forecast length is read under two names in 5 places. Section 4 lists 16 names or descriptions that mislead. | The list may only get shorter. This proposal renames one file and no class. | No number. Ousterhout §14; Martin ch 2. |
| R6 | A comment says what the code does now and why. A past incident gets one to three lines and a pointer. No comment block over 8 lines. | appendix script: runs of 8 or more comment lines | Package: 50 blocks, 595 lines. The four long path files: 31 blocks, 383 lines. Comments and docstrings are 32.3% of all lines. | No new block over 8 lines. On the path: each of the 31 blocks is shortened as far as rule 3 of section 7 allows. My estimate is that fewer than 10 stay long; I read 7 of the 31 closely. | 8 is part 2's cut-off, not from a source. McConnell p. 792 reports that more than about one comment per ten statements lowered clarity; here it is about one comment or docstring line per 1.8 code lines (Read for the code-line total, 02 d.2). |

Two things the standard leaves out on purpose. It has no rule about function length below 200 lines, because the data do not support one. And it has no automatic check in CI: section 10 asks whether you want one.

---

## 4. The path as it is

Line counts and outlines are Checked. Statements about `volume_handler.py`'s inner sections are Read from 02 d.2, with the outline Checked.

**`manager/hydranet_manager.py` (671 lines; 41.4% comments and docstrings).**
Jobs: (1) entry points the pipeline calls: train `:264`, evaluate `:589` and `:615`, forecast `:646`, sweep `:665`; (2) the data steps from file to array, `_run_data_pipeline` `:100-214`; (3) choosing evaluation origins, `_setup_evaluation` `:317-406`; (4) reading the git state of two repositories `:408-480`; (5) writing the emission manifest `:482-587` and labelling targets `:63-87`.
Do not belong together: (4) and (5), 205 lines, are record-keeping. They are not what a reader opens the manager for.
Misleading: `_setup_evaluation` also sets up forecasts and sweeps (its own docstring, `:325`). `eval_type` is not the run type; the docstring spends nine lines saying so (`:333-342`). `handler` is called "the history volume" (`:111`) but in training it holds the test months too. `num_windows` (`:388`) is a number of origins, while "window" in training means a spatial crop. The class starts with `_run_data_pipeline`; `__init__` is at `:216`.

**`utils/volume_handler.py` (876 lines).** One concept: the array `[month, row, column, channel]` with its labels. Jobs: build from a frame, convert to a tensor, wrap predictions, slice and extend in time, flip. They belong together. Misleading: `slice_time(start_idx, end_idx)` (`:559`) takes positions, not month numbers, so every caller does its own month arithmetic.

**`utils/volume_sampler.py` (144 lines).** Jobs: (1) cut the training months off the frame, `get_train_volume` `:58-65`; (2) pick a cell and cut a spatial crop around it, `:67-144`. They do not belong together: (1) is the boundary between training and test data, (2) is sampling. Misleading: the class is named for sampling and described as "Mechanical tool for extracting spatiotemporal windows" (`:19`), yet a "window" keeps every month (`vol_data[:, r0 : r0 + dim, …]`, `:88`): it is a crop in space only. The docstring "Slices off the test horizon" (`:59`) names the horizon, not the test set. `steps` is a list used only for its length (`:60-65`).

**`utils/curriculum.py` (113 lines).** One job: which target and which activity threshold each training step uses. Misleading: `CurriculumLearner` learns nothing; it is a fixed schedule (the calling code names the object `planner`, `training_engine.py:1573`). `total_steps` (`:34`) counts training windows, a third meaning of "steps". The file itself is fine; it is handed the uncut frame (Read, 02 N3).

**`utils/sampling_strategies.py` (106 lines).** One job: four ways to pick the anchor cell. Fine.

**`train/training_engine.py` (1,970 lines; 39.0% comments and docstrings).** Twelve jobs (Read, 02 d.2; outline Checked). In two groups: *one window* (build indices, input noise, two penalties, feedback helpers, `_process_sequence` `:609-1099`, `train` `:1147-1429`) and *the lesson loop* (`training_loop` `:1506-1970`, BatchNorm recalibration `:1432-1503`, the optional per-lesson CSV `:178-267`). Plus `make` `:84-128`, which builds model, loss and optimiser.
Misleading: `train()` does not train; it runs one window forward and returns the loss, and the optimiser step is in `training_loop` (`:1889`). `make` says nothing. The module docstring (`:1-10`) describes a dependency rule, not the contents. `handler` (`:1512`) as above.

**`train/train_model.py` (139 lines).** Jobs: call `make` and `training_loop`; save weights, a settings file beside them, and a checksum. They belong together. Fine. It records no training months (Read, 02).

**`utils/hydranet_inference.py` (1,619 lines; 35.5%).** Two jobs: the production rollout (`predict` `:1064-1437`, `generate_posterior_samples` `:1439-1619`, `_emit_magnitude`, `_sample_feedback`), and a set of research interventions on it (`:599-924`, and most of the 329-line `__init__`). Misleading: the class docstring says it "includes model loading" (`:181-184`); the file loads no model (no `torch.load` or `load_state_dict` in it). There is no module docstring.

**`utils/inference_orchestrator.py` (532 lines).** Jobs: per origin, predict → align months → un-scale → assemble (`:295-364`); two loops over origins, batch and streaming (`:366-532`); bookkeeping for the manifest (`:126-293`). The two loops are near copies. Both are in use: forecast and sweep call the batch one (`hydranet_manager.py:653, :668`), evaluation the streaming one (`:636`).

**`utils/utils_orchestration.py` (41 lines).** One function: the positions of the evaluation origins. The file name says nothing.

**Also on the path, not in your list:** `utils/utils.py` holds `choose_model`, `choose_loss` and `choose_scheduler`. The last one also builds the optimiser (`:169-189`).

---

## 5. Proposed layout and the ordered list of moves

### The layout after the last move

```
views_hydranet/
├── __init__.py                      the one public name: HydranetManager
├── manager/
│   └── hydranet_manager.py          what the pipeline calls: train, evaluate, forecast, sweep
├── data/                            NEW FOLDER · the frame on disk → a checked, scaled array
│   ├── data_fetcher.py              read the cached frame; derive the binary targets
│   ├── data_sniffer.py              checks on the frame, and on array against frame
│   ├── feature_scaler.py            log1p / asinh, and back
│   ├── grid_naming.py               old and new name of the grid id column
│   ├── static_channels.py           row and column position channels
│   └── volume_handler.py            the array [month, row, column, channel] with its labels
├── train/                           array → trained model
│   ├── train_model.py               entry: build the model, train it, save it
│   ├── training_months.py           NEW FILE · which months training may use
│   ├── curriculum.py                which target and threshold at each step
│   ├── volume_sampler.py            one spatial crop from the training months
│   ├── sampling_strategies.py       four ways to choose the crop's centre cell
│   └── training_engine.py           the lesson loop; one window: forward pass and loss
├── forecast/                        NEW FOLDER · trained model + array → forecast
│   ├── model_artifact_fetcher.py    load the saved weights, verify the checksum
│   ├── evaluation_origins.py        (was utils_orchestration.py) the months evaluation forecasts from
│   ├── inference_orchestrator.py    per origin: predict, align months, un-scale, assemble
│   ├── hydranet_inference.py        the rollout, one posterior sample at a time
│   └── prediction_frame_assembler.py   array → PredictionFrame
├── architectures/                   unchanged (9 files)
├── body/                            unchanged (3 files)
├── distributions/                   unchanged (10 files)
├── infrastructure/                  unchanged (5 files)
└── utils/                           20 files remain; none is a step on this path
    ├── config_initializer.py        the settings schema
    ├── utils.py                     choose model, loss, optimiser
    └── 6 loss files · 3 training helpers · 6 diagnostics files · 3 machine and console files
```

`utils/` does not disappear. What stays is the losses (issue #181 already plans a `losses/` folder for them), the diagnostics, the settings schema and small helpers. That is stated here so the tree is not read as finished where it is not.

### The moves

Every move is one commit and is undone by one `git revert` of that commit. If a later commit has touched the same files, revert in reverse order. A move and an edit never share a commit: then `git show --stat -M` lists each moved file as a rename and the rest of the diff is import lines only.

Counts of import lines are Checked (`command grep -rE` for the dotted module path in each tree). No test was run; "covered by" means the test exists and imports or exercises the code (Checked by `ls` and `command grep`).

| # | What moves, from where to where | Lines affected | Tests that cover it | Can behaviour change? How that is checked |
|---|---|---|---|---|
| **A1** | **Comments only.** Shorten four incident comments in the two functions where the frame reaches training: `hydranet_manager.py:133-142`, `:194-208`; `training_engine.py:1603-1613`, `:1628-1639`. Rule and examples in section 7. | 48 comment lines become about 12 (estimate). No code line. | `tests/test_data_pipeline_extraction.py`, `tests/test_trajectory_log_end_to_end.py`; and the four tests that read this file's text: `tests/test_bn_recalibrate.py:66`, `tests/test_config_near_miss_keys.py:110`, `tests/test_falsification_magic_numbers.py:33, :52`. | No. Comments are not part of the program's syntax tree. Check: `ast.dump(ast.parse(old)) == ast.dump(ast.parse(new))` for each file gives `True` (command in the appendix). |
| **A2** | **The cut gets a file of its own, named for what it does.** New file `views_hydranet/train/training_months.py` with one function that holds today's rule, lines `volume_sampler.py:60-65`, unchanged. `VolumeSampler.get_train_volume` calls it. The method and its callers stay. | About 20 new lines (estimate); 6 lines in `volume_sampler.py`. | `tests/test_volume_sampler.py` (16 tests; `test_green_train_volume_excludes_horizon` `:82`, `test_beige_empty_steps_returns_full_volume` `:128`, `test_max_dim_produces_single_valid_window` `:373`); `tests/train/test_body_training_loop.py`. | It must not: the rule is copied, bug included. Check: same test results; same final weights from `tests/train/test_body_training_loop.py` on the machine that recorded them. **Skip A2 if parts 3–4 decide the manager makes the cut**; then the fix creates the function itself. |
| — | *The #695 fix is made here. It is not part of this list.* | | | |
| **B1** | **Comments only**, rest of the path: the other 27 long blocks in `training_engine.py`, `hydranet_inference.py`, `hydranet_manager.py`, `inference_orchestrator.py`. One file per commit. Where the comment is the only record of a hazard, the record is written elsewhere first (section 7). | About 335 comment lines become about 80 (estimate). | The whole suite; the four text-reading tests named in A1; 19 test files use `inspect.getsource` in total. | No, by the same syntax-tree check. Docstring edits go in their own commit, because docstrings are part of the tree. |
| **B2** | **Reading order.** Replace the module docstring of `training_engine.py` (`:1-10`) with a list of its sections; add one to `hydranet_inference.py` (it has none) and extend the manager's. Move `HydranetManager.__init__` (`:216-227`) above `_run_data_pipeline` (`:100`). | About 30 docstring lines; 12 lines change place. | `tests/test_manager_memory_hygiene.py`, `tests/test_lifecycle_integration.py`. | No. Method order inside a class has no effect in Python. Check: same test results. |
| **B3** | `git mv` `utils/volume_sampler.py`, `utils/sampling_strategies.py`, `utils/curriculum.py` → `train/`. | 363 lines move unchanged. Import lines: 5 in 3 package files, 16 in 9 test files, 20 in 11 report scripts. Two tests hold a table of file paths: `tests/test_adr_008_fail_loud.py:46`, `tests/test_falsification_merge_readiness.py:43, :78-79, :97-98`. | `tests/test_volume_sampler.py`, `tests/test_sampling_strategies.py` (23 tests), `tests/test_curriculum_integration.py` (5), `tests/test_train_loop.py`, `tests/test_degenerate_configs.py`, `tests/test_optimization_gate.py`. | It must not. A missed import fails at once with `ModuleNotFoundError`. Check: `git show --stat -M` shows three renames; same test results; same weights as in A2. |
| **B4** | `git mv` `utils/hydranet_inference.py`, `utils/inference_orchestrator.py`, `utils/prediction_frame_assembler.py`, `utils/model_artifact_fetcher.py` → new `forecast/`; `utils/utils_orchestration.py` → `forecast/evaluation_origins.py`. | 2,631 lines move unchanged. Import lines: 5 in 2 package files, 102 in 43 test files (26 of them are patch targets written as text, such as `"views_hydranet.utils.inference_orchestrator.HydraNetInference"`), 1 report script, 2 documents. | `tests/test_inference_orchestrator.py`, `tests/test_orchestrator_inference_pipeline.py`, `tests/test_temporal_causality_audit.py`, `tests/test_utils_orchestration.py`, `tests/test_prediction_frame_assembler.py`, `tests/test_model_artifact_fetcher.py`, `tests/test_lifecycle_integration.py`. | It must not. A text patch target that still names the old path raises an error, because nothing is left at the old path. Check: five renames; same test results. |
| **B5** | `git mv` `utils/data_fetcher.py`, `data_sniffer.py`, `feature_scaler.py`, `grid_naming.py`, `static_channels.py`, `volume_handler.py` → new `data/`. | 1,939 lines move unchanged. Import lines: 22 in 13 package files, 86 in 47 test files, 20 in 10 report scripts. Comment lines `pyproject.toml:50-55` name the old paths. | `tests/test_volume_handler_hard_gates.py` (13), `tests/test_volume_handler_geometric.py`, `tests/test_data_sniffer.py`, `tests/test_data_fetcher.py`, `tests/test_feature_scaler.py`, `tests/test_data_pipeline_extraction.py`, `tests/test_pipeline_integration.py`. | It must not. Same checks. This is the move with the most import lines, so it comes last. |

**How "same test results" is checked.** Run the CI command (`.github/workflows/ci.yml:29-36`) before and after with `-rA`, sort the two lists of test names and outcomes, and compare them. They must be equal.

**How "same weights" is checked.** `tests/train/test_body_training_loop.py` runs the real `make()` and `training_loop()` and compares every weight with a recording. Its own docstring says the comparison is exact only on the machine that made the recording; on the CI machine the sums differ by 0.2–0.5% (Checked, `:10-15`). So this check has to be run on that machine, on CPU. Issue #616 measured that results are bit-identical on CPU only (Checked, issue text).

**No file is left at an old path to re-export the new one.** The package states that only `HydranetManager` is public and that everything else "may be renamed or moved without a major version bump" (Checked, `views_hydranet/__init__.py:10-12`). In views-models, 37 files import the manager and 2 import something from `utils/` (`utils.utils`, `utils.config_initializer`), neither of which moves (Checked).

### The stopping point

**Stop after B5.** If the list has to be shorter, cut from the end: B5 first, then B4. A1 and B1 give the largest gain for the least risk, because no path changes and the program is provably the same.

After B5 the folder list answers four questions it cannot answer today: where the data is prepared, where the boundary between training and test months is drawn, what decides which windows training sees, and where forecasting happens. That was the gap (Read, 02 d.4). More could be done, and I would not do it:

| Not done | Why not | When it would be worth doing |
|---|---|---|
| Split `training_engine.py` into the lesson loop and the one-window code | It is the file the tests use most: 119 import lines in 42 test files and 11 text patch targets. Two tests (`tests/test_falsification_magic_numbers.py:33, :52`) check that something is **absent** from this file's text. The second is about `clip_grad_norm`, which is read in `training_loop` (`training_engine.py:1882`). If `training_loop` moved to another file, that test would keep passing while looking at the wrong file. A guard would be lost without any test failing. (Checked) | When the next real change to the lesson loop is planned, and those two tests have been pointed at the functions instead of the file, and the weights check can be run on the recording machine. It would be a pure move of whole functions along a boundary that already exists. |
| Split the research interventions out of `hydranet_inference.py` | They are methods that share the object's state with the rollout. Separating them needs new structure, not a move. The register says this file has no unit tests of its own (Read, 01 §4, C-107). #695 does not touch it. | When an intervention is retired, delete it. Feathers p. 213: unused code is what version control is for. |
| Move the manifest writer and git reader out of the manager | Both read the manager's own state. Outside the class they become functions with four arguments that only the manager calls. Three test files reach them through the class (`tests/test_emission_manifest_*.py`). The comment edit in B1 removes most of the bulk: `_write_emission_manifest` is 106 lines of which 42 are code (Read, 02 d.2). | If the manager passes 500 lines again. |
| Merge the two loops in `inference_orchestrator.py` | Two copies. Your rule is that two copies are free (`~/.claude/rules/design-preferences.md`). | A third copy. |
| Rename classes (`VolumeSampler`, `CurriculumLearner`), `train()`, `make()`, `steps` | 26 CIC documents are named after classes; each rename is a change in every caller. Ousterhout §17.2. The misleading names are listed in section 4 so they stop surprising a reader. | `steps` / `time_steps` is a question for the #695 fix design (parts 3–4), not for this list. |
| Rename `utils/utils.py` and `config_initializer.py` | 20 and 43 test files import them. The files are not hard to read once found. | With #181, if that epic is taken up. |
| Move the loss files | Already planned as story B-S7 of issue #181. Not on this path. | #181. |

---

## 6. Files to leave alone

All verdicts for files I did not read in full rest on part 2's outline survey (Read, 02 d.3). "Leave alone" for a file in a move means: its content is not edited.

| File | Reason |
|---|---|
| `utils/config_initializer.py` (1,872) | One job, the settings schema, written flat; each validator reads alone. Long because there are many settings. |
| `utils/volume_handler.py` (876) | One concept. Ousterhout's deep module: much behind one object. Only its folder changes (B5). |
| `architectures/HydraBNrecurrentUnet_06_LSTM4.py` (755) | One class. Long because every layer is written out, which is also why it can be read. |
| `utils/visual_diagnostics.py` (1,370) | One job, plots. It decides no number. |
| `utils/curriculum.py`, `utils/sampling_strategies.py` | Small, one job each. Only the folder changes (B3). |
| `train/train_model.py` (139) | Build, train, save, in that order, in one function. |
| `utils/inference_orchestrator.py` (532) | The core is 70 clear lines. Part 2 judged "one job too many"; I agree with the description and would still not split it (section 5). |
| `utils/data_fetcher.py`, `data_sniffer.py`, `feature_scaler.py`, `grid_naming.py`, `static_channels.py` | One job each. Only the folder changes (B5). |
| `utils/prediction_frame_assembler.py`, `utils/model_artifact_fetcher.py` | One job each. Only the folder changes (B4). |
| `distributions/` (10 files), `body/` (3), `architectures/` (the other 8), `infrastructure/` (5) | One concept per file already. Part 2 called `distributions/` the clearest folder in the package. |
| The 20 files that stay in `utils/` | Not on this path. The losses belong to issue #181. |

---

## 7. Comments: the rule and three examples

**The rule.**
1. A comment states what the code does now, and why, when that is not obvious from the code. One to three lines.
2. If the reason is a past incident, the comment gives the reason in one sentence and a pointer: the register ID, the issue number, or the name of the test that fails if the hazard returns. The account of what happened is not in the code.
3. Before a comment is shortened, check that the account exists where the pointer leads. If the comment is the only record, write the record first (a register entry, or the docstring of the test that pins it), then shorten.
4. A warning that tells the reader what not to do stays in the code, in one line. Martin p. 58 and McConnell p. 798 both keep these.
5. The git log is never the only place for a reason. Ousterhout §16.3: a reader "is unlikely to think of scanning the repository log".

Part 2 counted the blocks (Read); my count agrees: 31 comment blocks of 8 or more lines in the four long path files, 383 lines (Checked).

**Example 1: the history is already in the register.** `views_hydranet/manager/hydranet_manager.py:194-208` (Checked):

```python
# `handler` is VolumeHandler.from_df(df) — the HISTORY volume, on every run type. So the
# history contract is the one that applies, and `is_forecast` is a constant here.
#
# This used to pass `is_forecast=forecast`, closing C-58 ("forecast mode never validates
# continuity"). The concern was real; the remedy was not. The forecast branch requires
# `min(volume months) == max(df months) + 1` — a volume beginning one month AFTER the
# frame — and the CIC (§8) names its second argument `forecast_handler` for that reason.
# A handler built from `df` begins where `df` begins, so the condition was unsatisfiable
# and every forecasting run died here, after a full training run. It went unseen because
# the test covering it mocks DataSniffer and only asserts the flag was passed.
#
# The property C-58 wanted is not unguarded: `extrapolate_time` establishes it by
# construction (it tiles the last frame and adds arange(1, steps+1) to the time channel),
# and test_volume_handler_hard_gates.py::test_extrapolate_time_temporal_continuity (C-23)
# pins it. Re-checking it here would be a guard that cannot fire.
sniffer.sniff_forecast_alignment(df, handler, is_forecast=False)
```

Proposed:

```python
# `handler` is built from `df`, so it holds observed months only: check it as history.
# Never pass a forecast flag here. That check cannot pass for this handler, and it once
# stopped every forecasting run after training had finished (register C-58).
sniffer.sniff_forecast_alignment(df, handler, is_forecast=False)
```

Where the history is: register entry C-58, `reports/technical_risk_register.md:11025`. It already holds the wrong remedy, the condition that could not be met, and the lesson (Checked). Nothing has to be written first.

**Example 2: a warning that must stay; the measurement lives in a test.** `views_hydranet/train/training_engine.py:1159-1167` (Checked):

```python
# Dropout stays ON during a BatchNorm-recalibration pass, deliberately. It is NOT a training-
# only augmentation here: production inference runs `model.eval()` + `set_locked_dropout(True)`
# (ADR-057, MC-dropout with a locked mask), so every LockedDropout masks at forecast time and
# the BN running statistics must be estimated on dropout-shaped activations to match. The
# C-184 recal fix that flipped 6/6 bad seeds was validated with dropout on. Epic #353 / S3
# briefly switched dropout off on these passes on the premise that inference runs it off;
# `/code-review max` on #372 measured the result — running_var 14-21% low at the 14 BN layers
# downstream of a dropout site, gate-logit std +14% at inference — and the flip was reverted
# before merge. Do not re-add it.
```

Proposed:

```python
# Dropout stays ON while BatchNorm statistics are recomputed. Forecasting runs with dropout
# on (ADR-057), and the statistics must be estimated the same way. Do not switch it off:
# that made the running variance 14-21% too low. Pinned by
# tests/train/test_bn_recal_matches_inference_regime.py; history in #372.
```

Where the history is: the docstring of that test (`:1-20`) already tells who switched dropout off, on what premise, and what the review measured; the test fails if it happens again (Checked: the file and the test `test_recal_running_var_is_not_below_what_inference_feeds_batchnorm` exist; not run). The warning and the number stay in the code.

**Example 3: no issue or register entry is cited, so the record is written first.** `views_hydranet/train/training_engine.py:1603-1613` (Checked):

```python
# ⛔ `fed_max` starts at None, NOT 0.0. It measures gradient through the autoregressive
# feedback wire, which `_attach_feedback_grad_clip` only ever feeds when
# `ss_backprop_through_feedback` is True — and that defaults False
# (`config_initializer.py:266`) and is set by no roster config. A 0.0 initialiser therefore
# wrote a real-looking zero on every production run, making "the wire is off" and "the wire
# is on and the gradient died" the same three characters in the CSV. This repo's own
# validator docstrings say so four times — "fed_grad_max logs a constant 0.0 that reads as a
# healthy gradient" — and two validators exist to block the two DANGEROUS configurations
# while the ordinary one, which is every run we ship, kept emitting it. None ⇒ blank cell
# ⇒ `read_csv` gives NaN ⇒ "not measured", which is the truth. Matches the per-task columns,
# which already blank rather than zero when a value is unavailable.
```

Proposed:

```python
# `fed_max` starts at None, not 0.0: None is written as an empty cell, which reads back as
# "not measured". A 0.0 would look like a measured gradient of zero on every run where the
# feedback gradient is switched off, which is the default. Pinned by
# tests/test_trajectory_log_end_to_end.py::test_fed_grad_max_is_BLANK_not_zero_when_the_feedback_wire_is_off.
```

Where the history goes: this block cites no issue and no register entry (Checked: no ID in lines 1603-1613). The docstring of the test named above already holds the account (Checked, `:237-246`). So the pointer is the test name. Had that docstring not existed, step 3 of the rule applies: write a register entry first, then shorten.

One thing these examples show: in this repo the account of an incident is often already written twice, once in the comment and once in a test docstring or the register. Shortening the comment removes a copy, not the record. I checked that for these three and for four more hazards by searching for their numbers (Checked: `0.796`, `20.4%`, `5 -> 9`, `214 empty directories` each appear in a test). I did not check all 31 blocks.

---

## 8. What already exists, and conflicts

| Item | What it decided or proposed | Conflict with this proposal? |
|---|---|---|
| **Issue #181** (open, draft, labelled blocked; created 2026-07-20) | An epic to move the old distribution code onto the new family classes and to "make the repo layout fully scream its responsibilities". Story B-S7: move the loss files from `utils/` to a `losses/` folder. A comment of 2026-09-10 records that PR #350 made `HydranetManager` the only public name, so "the reorganisation can happen whenever it is worth doing, on its own merits". It counted 42 of 67 modules in `utils/` then; today 34 of 65. (Checked) | No. #181 moves losses; this proposal moves the data, training-input and forecast files. No file is in both. This proposal covers the part of #181's layout goal that lies on the path, and leaves B-S7 to it. |
| **Issue #616** (open; 7 of 8 stories done by 2026-11-16) | Decided: one object per regression body, in `views_hydranet/body/bodies.py`. Its method: record the numbers before anything moves, then require bit-identical results on CPU. It measured that softplus is not bit-stable across memory layouts and that GPU was not measured. (Checked) | No. It is the precedent for the weights check in section 5, and the reason that check is on CPU. Part 1 lists #616 among open structure issues; most of it is done. |
| **Issue #687** (open, 2026-12-04, no comments) | Asks for a written assessment: should only the manager import views-pipeline-core? Today two other files do: `utils/data_fetcher.py:11-12`, and `train/train_model.py:25` for a type only. No decision yet. (Checked) | No. Moving `data_fetcher.py` to `data/` does not change what it imports. If #687 is later answered with yes, `data/data_fetcher.py` is the one file to change. |
| **ADR-062** (`docs/ADRs/active/062_channel_role_accessors_and_volumehandler_decomposition.md`; status "Active — PARTIAL") | Done: the handler states which channels are inputs and which are targets. Decided but not built (§2.2): take `VolumeHandler` apart into a `ChannelLedger`, a `DerivationEngine` and an `IVolumeHandler` interface. §2.2 itself says the core operations "are a genuinely deep module — they stay together". §6 requires a before/after run that is equal bit for bit. (Checked) | **Partly.** I recommend leaving `volume_handler.py` alone, which matches part 2's verdict and the ADR's own remark about the core, but not §2.2's three new parts. By STANDARD.md those are new abstractions and need a demonstrated bug. The ADR's header says three bugs remain open; the register says the three tests "are green" since 2026-06-20 (Read both; the test was not run). A decision for you: narrow §2.2 or keep it. |
| **`docs/standards/physical_architecture_standard.md`** (not mentioned in 00, 01 or 02) | §1: "Every non-trivial class must live in its own file named after the class in `snake_case`." §2 lists the folders, among them "`data/`: Data loading and transformation pipelines" and "`utils/`: Mathematical operations, loss functions, and optimizers". (Checked) | No; it supports B5. The package has no `data/` folder today, and `utils/` holds much more than §2 allows. After the moves the standard's folder list needs `train/` and `forecast/` added. That is a document edit, outside this part. |
| **ADR-001 §3.3, ADR-002 §2.2** | The package is "structured by ontological role (e.g., `manager/`, `utils/`)". Layers: manager on top, then "Inference/Train", then utils, then the volume handler. (Checked) | No. `train/` and `forecast/` are that middle layer, given folders. |
| **Register C-35** (tier 3, "defer") | "`utils/` package violates Common Closure and Screaming Architecture". (Checked, register `:195`) | No. This proposal is a bounded answer to it for the path. |
| **File or function length** | No ADR, standard or issue sets a limit. (Checked for `docs/ADRs`, `docs/CICs`, `docs/standards` by `command grep`; Read for issues, 01 §4.) | R1 and R2 would be the first. |

---

## 9. What the sources suggest that we should not do here, and when to do nothing

### Not here

| Suggestion | Source | Why not here |
|---|---|---|
| Functions under 20 lines | Martin p. 34 | No evidence, by his own statement. Here it would produce many small functions that share 34 values. Ousterhout §9.8 names exactly that as the failure. |
| Write a function instead of a comment | Fowler ch 3 ("Long Function"); Martin p. 54 | The long comments here record why something must not be changed. A function name cannot carry "do not switch dropout off". |
| A hard limit on file length, failing CI | Martin p. 77, read strictly | It would force a split of `config_initializer.py` and the architecture file, which are fine. Martin himself says it is not a hard rule. |
| A boundary layer between tidy and untidy code | McConnell p. 583, Figure 24-2 | A new layer. STANDARD.md: none without a demonstrated bug. |
| A `utils.py` for shared helpers; a project framework such as Kedro | Nelson ch 8 | Your rule excludes the first. The second is a framework for a problem you do not have. |
| Files at the old paths that re-export the new ones | Common practice, not from these sources | Every module would have two valid paths. A text patch target naming the old path would then stop failing and might patch the wrong name. |
| `ChannelLedger`, `DerivationEngine`, `IVolumeHandler` | ADR-062 §2.2 | Three new abstractions; see section 8. |
| Renaming classes and the role words of ADR-001 ("Custodian", "Sentinel", "biopsy" for a plot) | Ousterhout §14; Martin ch 2 | Ousterhout §17.2 counts for more here: changing a convention that 26 CIC documents and 262 test files use is rarely worth it. New comments can use the plain word. |
| A check in CI for each of the six rules | Ousterhout §17.2 ("Enforce") | Your own rule (`design-preferences.md`, "Remedies"): a check must be worth its cost, because every later change has to pass it. At most one small test for R1 and R3. |

### What the sources say about moving code safely

- **Tests come first.** Fowler ch 2, "Testing": refactoring needs "a comprehensive test suite" that is quick to run; without it, worry about new bugs is "reasonable". Nelson ch 8 says the same. (Checked)
- **One small step, test, commit.** McConnell pp. 580–581: keep refactorings small, one at a time, with a written list of steps and a second list for things noticed but not needed now. Nelson ch 8. (Checked)
- **Small changes are the risky ones when they are treated as trivial.** McConnell p. 581 (Weinberg's data): the chance of a bad change is highest for changes of one to five lines; reviewing one-line changes took one organisation from 55% errors to 2%. An import line is such a change. (Checked)
- **One goal at a time.** Feathers pp. 311–312. Ernst §5.4.2: mixed changes are harder to roll back. Hence: a move and an edit never share a commit. (Checked)
- **Use the tool only.** Feathers p. 294: "When doing automated refactoring without tests, use the tool exclusively." Here that means `git mv` and one mechanical replacement of the module path, and nothing typed by hand in the same commit. (Checked)
- **Not many at once.** Feathers p. 266: "when teams go on a large refactoring binge, system stability breaks down for a little while, even if they are being careful and writing tests as they go." His advice: know the responsibilities, then "break down the class on an as-needed basis". Ernst ch 4: bugs often go up right after a refactoring. (Checked)
- **Stop.** McConnell p. 582: "The number of refactorings that would be beneficial to any specific program is essentially infinite"; spend effort on the 20% that gives 80% of the benefit. Feathers pp. 267–268: sometimes the best thing is to picture the better structure "and then just forget about it". (Checked)

### When not to refactor

- Fowler ch 2, "When Should I Not Refactor?": "If I run across code that is a mess, but I don't need to modify it, then I don't need to refactor it." (Checked)
- Nelson ch 8: no specific reason, no refactoring. (Checked)
- McConnell p. 582: not as a cover for repairing broken code. "Refactoring refers to changes in working code that do not affect the program's behavior." So the #695 fix and the moves must not be one piece of work. PLAN.md already says this. (Checked)

### What is specific to this repo

- **The February move did not cause #695.** It moved the rule unchanged; the overlap came from changing evaluation on 2026-01-28 without changing training (Read, 00). What the refactors cost was your ability to follow the code. Every move costs that once more: what you remember about where things are becomes wrong. That argues for few moves, each read by you.
- **Tests that read the program's text.** 19 test files use `inspect.getsource`. A move can leave such a test passing while it looks at the wrong file (section 5, first "not done" row). (Checked)
- **The weights check works on one machine only** (section 5). (Checked)
- **Line references become wrong.** The register, the ADRs, the CICs and the reports cite `file:line`. After a move the folder in those citations is wrong. They are records of the past and should not be rewritten; searching by class or function name still works. (Inferred)
- **Branches.** 9 of the 12 local branches differ from `development` in package files (Checked: `git diff --name-only development...<branch> -- views_hydranet`; some may already be merged in another form, which I did not check). Each one still in use will conflict with each move.

### Conditions under which I would advise none of the moves

1. You cannot run the weights check on the machine that made the recording. Then B3 and anything touching `train/` cannot be shown to be harmless.
2. Fixing #695, retraining and correcting past results will fill the coming weeks. The moves correct no result.
3. More than one or two branches with package changes are still in use.
4. The moves would be made by an AI session and you would not read each commit. The purpose is that you can read the code; a move you did not see works against it. Each commit above is built to be read in minutes: a list of renames plus import lines.
5. You do not expect to open these files again once the fix is in.

In any of these cases, A1 and B1 can still be done: they change no path, and the syntax-tree check proves the program is the same. If even that is too much now, do nothing and keep section 4 as a reading guide.

---

## 10. Open questions

1. **`forecast/` or `inference/`?** The classes are called `HydraNetInference` and `InferenceOrchestrator`, and ADR-002 says "Inference/Train". Your own words for the path say "forecast". I chose `forecast/`. The name is yours.
2. **Report scripts.** 11 scripts under `reports/` import the three files of B3, 10 import files of B5 (Checked). Update their import lines in the same commit, or leave them as records that ran at an older commit? I would update them: it is one mechanical line each, and a script that no longer imports can no longer be re-run as a check. Files under `reports/` need `git add -f` with each file named.
3. **Where does the cut live after the fix?** If parts 3–4 put it in the manager (which holds the partition table), A2 is dropped. If it stays in training, A2 gives it its file.
4. **Which machine recorded `tests/golden/body_loop_golden.json`, and can you run the test there?** Not known to me.
5. **ADR-062 §2.2:** narrow it to what was built, or keep the decomposition as a plan?
6. **A check in CI for R1 and R3, or a measurement by hand when a move is made?** I would measure by hand.
7. **Which of the 9 branches are still in use?**
8. **The 27 comment blocks of B1 that I did not read one by one.** For each, step 3 of the rule has to be applied. I verified seven.
9. **The census tests of ADR-062** (xfail or green?) were not run.
10. **No test was run in this part.** "Covered by" in section 5 means the test exists and reaches the code, not that I saw it pass.

---

## 11. Absent sources

| Source | Status |
|---|---|
| Adkins, H., Beyer, B., Blankinship, P., Lewandowski, P., Oprea, A., Stubblefield, A. (2020). *Building Secure and Reliable Systems*, ch 6 "Design for Understandability". O'Reilly. ISBN 978-1-492-08312-2. | **Absent.** The library holds only ch 2 and ch 13 (`papers/Adkins2020_SecureReliable_Ch02_…`, `…_Ch13_…`) (Checked). Nothing in this report rests on ch 6. From memory, unverified: the chapter argues that a system is understandable when its invariants can be stated and checked from a small part of the code. The ISBN is from memory, unverified. |
| The studies McConnell cites on routine length (Basili and Perricone 1984; Card, Church and Agresti 1986; Selby and Basili 1991; Lind and Vairavan 1989; Jones 1986) and on comment density (Jones 2000) | Not in the library. Reported here as McConnell reports them (pp. 173–174, 792), not from the originals. |
| `incoming/tech_debt/` in the library | Present; not read for this part. |

Present and read: Ousterhout ch 4, 9, 12–18; McConnell ch 7.4–7.5, 24.4–24.5, 27.3, 31.8, 32.3–32.5; Martin ch 2–5; Nelson ch 8–9; Ernst case C, ch 4, ch 5; Fowler 2e ch 2–3; Feathers ch 16, 20, 22, 23.

---

## What contradicts or adds to the wave-1 reports

- **65 files, not 64.** `find views_hydranet -name '*.py'` and `git ls-files` both give 65 (Checked). Part 2's own table in d.3, plus the eight long files, also adds up to 65. PLAN.md, 01 and 02 say 64. The line total of 17,448 is right.
- **A standard on file layout exists.** 01 §4 says no ADR limits file or function length, which is right. It does not mention `docs/standards/physical_architecture_standard.md`, which sets one class per file and a folder list (section 8).
- **Part 2 on the manager and on `inference_orchestrator.py`: "one job too many".** I agree with the description and do not propose to split either (section 5).
- **#616 is mostly done**, not an open structural problem (section 8).
- Everything else I re-checked in 02 d.2–d.4 agrees: the eight file sizes, the 491-line function, the comment shares, the 17, 9, 3 and 2 long comment blocks, and the 34 files and 60.8% in `utils/`.

---

## Appendix: the measuring commands

Run from the repository root. Read-only.

```python
# measure.py — prints the numbers for R2, R4 and R6.   python measure.py views_hydranet
import ast, io, pathlib, sys, tokenize
long_fn, many_par, no_doc, init_late, blocks, block_lines = [], [], [], [], 0, 0
for f in sorted(pathlib.Path(sys.argv[1]).rglob("*.py")):
    src = f.read_text(); lines = src.splitlines()
    if not lines: continue
    tree = ast.parse(src)
    com = {t.start[0] for t in tokenize.generate_tokens(io.StringIO(src).readline)
           if t.type == tokenize.COMMENT and lines[t.start[0] - 1].lstrip().startswith("#")}
    doc = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(n, clean=False) is not None:
            doc.update(range(n.body[0].lineno, n.body[0].end_lineno + 1))
    if len(lines) > 300 and ast.get_docstring(tree) is None: no_doc.append(str(f))
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            code = sum(1 for i in range(n.lineno, n.end_lineno + 1)
                       if lines[i - 1].strip() and i not in com and i not in doc)
            if code > 200: long_fn.append((code, f.name, n.name))
            k = len(n.args.args) + len(n.args.kwonlyargs)
            if k > 7: many_par.append((k, f.name, n.name))
        if isinstance(n, ast.ClassDef):
            m = [x.name for x in n.body if isinstance(x, ast.FunctionDef)]
            if "__init__" in m and m[0] != "__init__": init_late.append((f.name, n.name))
    run = 0
    for i in range(1, len(lines) + 2):
        if i in com: run += 1
        else:
            if run >= 8: blocks += 1; block_lines += run
            run = 0
print("R2 functions over 200 code lines:", sorted(long_fn, reverse=True))
print("R2 functions with more than 7 parameters:", len(many_par), max(many_par))
print("R4 files over 300 lines without a module docstring:", no_doc)
print("R4 classes whose first method is not __init__:", init_late)
print("R6 comment blocks of 8+ lines:", blocks, "lines in them:", block_lines)
```

```bash
# R1
find views_hydranet -name '*.py' | xargs wc -l | awk '$1>500 && $2!="total"'
# R3
ls views_hydranet/utils/*.py | wc -l; ls views_hydranet/utils/utils*.py
# A1 / B1: is the program the same after a comment-only commit?  Prints True.
python - <<'PY'
import ast, subprocess
f = "views_hydranet/train/training_engine.py"
old = subprocess.run(["git", "show", f"HEAD~1:{f}"], capture_output=True, text=True).stdout
print(ast.dump(ast.parse(old)) == ast.dump(ast.parse(open(f).read())))
PY
# B3-B5: did the files move unchanged?  Each moved file is listed as a rename.
git show --stat -M HEAD
```
