# Part 4 · The hand-over between the pipeline and the model package: who cuts, and what is checked

Written 2026-12-12 by a read-only subagent. This file is the only thing written. No code, test or document in any of the three repositories was changed.

**What was read.** views-hydranet at `d219a1b`, views-pipeline-core at `63384fa`, views-models at `98cfcbd4`, views-stepshifter (two files, for comparison). The book chapters listed in section 3, extracted with `pdftotext` from `/home/simon/dev/library` in this session.

**Labels.** **Checked** = I read the code line or the book page in this session, or ran a read-only command. **Read** = taken from another report in this folder; not verified by me. **Inferred** = my reasoning. An explanation of why something happened is written as a hypothesis with its test (section 7).

**Words used.**
- *Frame*: the table of months × grid cells that views-pipeline-core fetches and writes to disk.
- *Partition table*: the dictionary in `config_partitions.py` that gives, per run type, the first and last month of the training range and of the test range.
- *Run type*: calibration, validation or forecasting.
- *The cut*: the line of code that decides the last month used for training.
- *Handler*: the `VolumeHandler` object that holds the frame as an array inside views-hydranet.
- *Hand-over*: the point where views-pipeline-core gives the frame and the partition table to views-hydranet. The brief calls it "the join".
- *Supplier* and *receiver*: views-pipeline-core supplies; views-hydranet receives. The books say "upstream" and "downstream".
- *Contract*: what the supplier promises to hand over and what the receiver promises to do with it.

---

## 1. Conclusion

1. The model package should keep the cut, and should make it by month number read from the partition table. The other model families already do this (stepshifter **Checked**; the other two **Read** from part 2). The pipeline should not be changed to hand over a cut frame.
2. Option A (cut once in `HydranetManager._train_model_artifact`, using the filter that already exists) is confirmed by my sources for calibration and validation. Two of its edits fix the leak; the rest are guards.
3. Option A needs one correction for forecasting. The partition table's forecasting train end is not always the last month of the frame, so it must not be used as an exact bound there.
4. The smallest check that would have failed on 2026-01-28 is one equality: last month given to training = `partition["train"][1]`. I ran the arithmetic with pipeline-core's own rule: 468 against 456 today, 408 against 396 then.
5. An anti-corruption layer is not justified. The two sides mean the same thing by "month" and "partition". The defect was a private second rule, not a difference in meaning. A plain checked function in the manager is enough.
6. Two additions to Option A come from these sources: a test whose frame range comes from pipeline-core's real rule, and a record of the training months inside each saved model.
7. No schema or version number on the frame would have caught #695. The frame's structure never changed; what its last 48 months meant for the cut did. Only a test or a run-time comparison of months catches that.

---

## 2. The hand-over as it is today

### 2.1 The path, for a calibration run that trains and evaluates

| Step | Repository, file:line | What happens | Kind |
|---|---|---|---|
| 1 | views-models `models/purple_alien/main.py:25-30` | Builds `HydranetManager`, calls `execute_single_run`. | Checked |
| 2 | views-pipeline-core `managers/model/model.py:214` | The base class loads the partition table into `self._partition_dict`. | Checked |
| 3 | views-models `models/purple_alien/configs/config_partitions.py:36-49` | The table: calibration train (121, 456), test (457, 504); validation (121, 504), (505, 552); forecasting train (121, this month − 1). | Checked |
| 4 | views-pipeline-core `managers/configuration/configuration.py:474-491` | The table is also merged into `self.configs`, so `configs["calibration"]["train"]` exists. | Checked |
| 5 | views-pipeline-core `managers/model/model.py:1077-1078`; `modules/validation/core_config_sniffer.py:795-822` | Before any data: train end must be before test start, and test length must equal `time_steps + 12` (48). | Checked |
| 6 | views-pipeline-core `data/partitions.py:82-92` | The month range to fetch: train start to **test end** for calibration and validation; train start to train end for forecasting. | Checked |
| 7 | views-pipeline-core `modules/validation/core_data_sniffer.py:142-167` | The fetched frame must contain exactly those months, with none missing. | Checked |
| 8 | views-pipeline-core `managers/model/model.py:1279-1287`; `modules/dataloaders/dataloaders.py:771-775` | The frame is written to disk. Its path goes to `self._cached_data_path`. The loader keeps `partition_dict`, `month_first`, `month_last` for this run. | Checked |
| 9 | views-pipeline-core `managers/model/model.py:1329` | Calls the hook `_train_model_artifact()` with no arguments. (A hook is a method the parent class calls and the model package fills in.) | Checked |
| 10 | views-hydranet `manager/hydranet_manager.py:279` | `self._run_data_pipeline(viz)`: no bound is passed. | Checked |
| 11 | views-hydranet `manager/hydranet_manager.py:131`, `:183-185`, `:189` | Reads the file at `_cached_data_path`. The filter `month <= partition_bound` is skipped because the bound is `None`. Builds the handler from the whole frame, 121–504. | Checked |
| 12 | views-hydranet `train/train_model.py:55-62`; `train/training_engine.py:1571-1577` | The uncut handler goes to the training loop, the window sampler and the curriculum planner. | Checked |
| 13 | views-hydranet `utils/volume_sampler.py:58-65` | **The cut**: all months minus `len(config["steps"])`. Result 121–468. | Checked (code); range Read (part 2 simulation) |
| 14 | views-hydranet `manager/hydranet_manager.py:381-391` | Evaluation only: reads `self._partition_dict[run_type]["test"]`, filters the frame at the test end, computes the number of origins. (An origin is the last observed month before a forecast starts.) | Checked |

### 2.2 What crosses the hand-over

Three things, all through attributes inherited from the parent class. None is a function argument. **Checked** (`command grep` over `views_hydranet/manager/hydranet_manager.py`).

| Thing | How views-hydranet reads it | Used for training? |
|---|---|---|
| The frame | file path in `self._cached_data_path`, read with `getattr(..., None)` (`:131`) | yes |
| The run configuration, with the partition table inside it | `self.configs` | yes, but the partition keys are never read |
| The partition table | `getattr(self, "_partition_dict", {}).get(run_type)` (`:381`) | **no**, evaluation only |

The loader's own record of what it fetched (`self._data_loader.month_first`, `.month_last`, `.partition_dict`) is not read anywhere in views-hydranet. **Checked** (`command grep`).

### 2.3 What is written down and enforced, and what is not

- Written and enforced by the supplier: which months the frame contains (steps 6 and 7). **Checked.**
- Written by the supplier, and wrong: the hook's contract says "Load training data using self._data_loader" and its example calls `self._data_loader.get_train_data()` (`managers/model/model.py:634`, `:655`). That method exists only in this docstring. **Checked** (`command grep` over `views_pipeline_core/`).
- Written nowhere: that the receiver must train only on `partition["train"]`. **Read** (part 2, a.2); consistent with what I read.
- Stated by both sides, in contradiction: pipeline-core enforces "test length = `time_steps` + 12" (`core_config_sniffer.py:811-822`). views-hydranet's cut is correct only if "test length = `len(steps)`". Each statement is enforced or tested in its own repository (the views-hydranet test is `tests/test_volume_sampler.py:82-87`, **Read** from part 1). **Checked** for the two code lines.
- The other families follow the convention "full frame plus partition table, cut by month number": views-stepshifter takes `self._data_loader.partition_dict` (`manager/stepshifter_manager.py:146-147`) and slices `ts.slice(self._train_start, self._train_end + 1)` (`models/stepshifter.py:26`, `:165`). **Checked.** views-r2darts2 and views-baseline: **Read** (part 2).
- pipeline-core already contains a small class for a train/test pair, `PartitionSet`, which refuses overlapping ranges (`domain/temporal.py:39-72`). Nothing else in pipeline-core uses it. **Checked** (`command grep`).
- No test and no package file in views-hydranet imports pipeline-core's month-range rule or its checks. The test fixtures set `_partition_dict` by hand (`tests/test_lifecycle_integration.py:315-318`) and build their frames by hand. **Checked** (`command grep`).

### 2.4 How forecasting differs

- The frame ends at the train end, because the test months are in the future (`data/partitions.py:84-85`). **Checked.**
- The command-line option `--override_timestep` replaces the frame's last month, for forecasting only (`data/partitions.py:91-92`; passed at `model.py:1284`). The partition table is not changed by it. **Checked.**
- So in forecasting the last month of the frame is `self._data_loader.month_last`, which is what pipeline-core itself uses as the forecast origin (`model.py:1933`). It equals `partition["forecasting"]["train"][1]` only when no override is given. **Checked** by running `resolve_month_range`: with train (121, 563) and override 550 the frame is 121–550.
- pipeline-core skips the test-length check for forecasting (`core_config_sniffer.py:392-393`) and does not require a `test` entry (`model.py:1989-1990`). **Checked.**
- In views-hydranet, forecasting passes no bound and takes the last row as the single origin (`hydranet_manager.py:376-377`). Training for a forecasting run goes through the same step 10–13, so it stops 36 months before the last month. **Checked** (code); the delivered run that shows it is **Read** (part 0).

### 2.5 One run of pipeline-core's rule against the old cut

I imported `views_pipeline_core.data.partitions.resolve_month_range` from the sibling repository (read-only, no bytecode written) and applied "frame end minus 36". **Checked** for the arithmetic; which partition table was in force on 2026-01-28 is **Read** (part 0).

| Case | Frame | Old rule trains to | Partition train end | Equal? |
|---|---|---|---|---|
| calibration today | 121–504 | 468 | 456 | no |
| validation today | 121–552 | 516 | 504 | no |
| calibration on 2026-01-28 (test 397–444) | 121–444 | 408 | 396 | no |
| the old layout, 36-month test set | 121–432 | 396 | 396 | yes |
| forecasting, no override | 121–563 | 527 | 563 | no |

---

## 3. What each source says

### 3.1 Evans (2003), *Domain-Driven Design*, ch. 14 "Maintaining Model Integrity"

The library copy (`full_books/Domain Driven Design.pdf`) has 446 pages and no printed page numbers. I give the section name and the page of that file. **Checked** = read in this session.

- **The defect class.** The chapter opens with two teams that reused one object under different assumptions. "These two groups had different models, but they did not realize it, and there were no processes in place to detect it" (opening, p. 295). **Checked.**
- **Duplicate concepts.** Two elements that represent the same concept: "Every time this information changes, it has to be updated in two places… Except the reanalysis doesn't happen in reality, so the result is two versions of the same concept that follow different rules" (section "Recognizing Splinters", pp. 301–302). **Checked.** **Inferred:** "where training ends" existed twice, as `partition["train"][1]` and as "frame end minus `len(steps)`". This is #695.
- **A bounded context** is the part of the code, and the team, inside which one set of terms and rules applies. A **context map** is a description of the contexts and of what passes between them. Evans asks to "describe the points of contact between the models… Map the existing terrain. Take up transformations later", and to "change only the outright contradictions" until the map is clear (section "Context Map", pp. 304–305). **Checked.**
- **Tests at the boundary.** "Contact points with other BOUNDED CONTEXTS are particularly important to test… They can act as a valuable early warning system, especially reassuring in cases where you depend on the details of a model you don't control" (p. 310). **Checked.**
- **Customer/supplier.** The receiver acts as the supplier's customer in planning, and the two "jointly develop automated acceptance tests that will validate the interface expected", added to the supplier's test suite (p. 316). Evans says it works when both teams answer to the same management, and that otherwise "the downstream is on its own" (pp. 318–319). **Checked.**
- **Conformist.** The receiver adopts the supplier's terms and rules without a translation step: "Eliminate the complexity of translation… by slavishly adhering to the model of the upstream team" (p. 320). The box "Following Isn't Always Bad" says a component with a large interface should be followed, with "adapters… for minor format changes" (p. 320). If chosen, "you must do it wholeheartedly" (section "Choosing Your Model Context Strategy", pp. 338–339). **Checked.**
- **Anti-corruption layer.** A separate layer that offers the other system's functions in the receiver's own terms and translates in both directions; built from facades, adapters and translators (pp. 322–325). It is for a case where the other system has a different conceptual model. It "can become a complex piece of software in its own right" (p. 323), and "the benefits of isolation strategies must be balanced against their costs" (p. 326). Evans' reason for it is that "we think that what we are transporting between systems is primitive data, whose meaning is unambiguous and must be the same on both sides. This assumption is usually wrong" (p. 322). **Checked.**
- **Open host service.** A supplier used by many receivers offers one protocol for all, "except when a single team has idiosyncratic needs. Then, use a one-off translator to augment the protocol for that special case so that the shared protocol can stay simple" (p. 329). **Checked.**

### 3.2 Hohpe & Woolf (2003), *Enterprise Integration Patterns*, ch. 5, 8, 10, 11

The chapter files have no printed page numbers; pages are those of each chapter file. Most of these chapters is about messages sent between running programs through a messaging system. Nothing here is message-based: the hand-over is a file on disk and attributes on one Python object. I list what applies here and what does not.

- **Document Message** (ch. 5, p. 4): the sender "just passes data and lets the receiver decide what, if anything, to do with the data." **Checked.** **Inferred:** this describes the frame. The supplier does not say what to do with it, so the rule "train only on the train range" must live with the receiver or be written down.
- **Content Filter** (ch. 8, p. 13): remove what the receiver does not need, "leaving a more meaningful message and less room for developer mistakes." **Checked.** This is the argument for the supplier handing over an already-cut training frame.
- **Claim Check** (ch. 8, p. 15): store the data and pass a key to it. **Checked.** **Inferred:** `_cached_data_path` is such a key. The pattern says nothing about checking that the stored data is what the key's holder expects.
- **Messaging Gateway** (ch. 10, p. 5): one class holds all code that knows about the supplier's interface, so "the rest of the application code does not." **Checked.** **Inferred:** `HydranetManager` is this class.
- **Selective Consumer** (ch. 10, p. 44): the receiver filters by a value the sender attaches; "the criteria need to be a property of the receivers." **Checked.** This is the argument for the receiver owning the cut, by a value (the month number) that travels with the data.
- **Format Indicator** (ch. 5, p. 28): put a version number in the data so the receiver knows which format it has. **Checked.** Not relevant: the format did not change (section 5).
- **Message History** (ch. 11, p. 10): the data carries a list of where it has been. **Checked.** **Inferred:** the only part that applies here is that a saved model should record what it was trained on.
- **Test Message** (ch. 11, p. 24): send known data through the real processing steps and compare with the expected result. **Checked.** **Inferred:** in this code that is an ordinary test with a known frame.
- **Not relevant** (**Checked** by reading the pattern statements): Command and Event Message, Request-Reply, Return Address, Correlation Identifier, Message Sequence, Message Expiration (ch. 5); Envelope Wrapper, Content Enricher, Normalizer, Canonical Data Model (ch. 8; the last is for many programs with different data formats, and says of itself that it "seems complicated if only a small number of applications participate", p. 23); Messaging Mapper, Transactional Client, Polling and Event-Driven Consumer, Competing Consumers, Message Dispatcher, Durable Subscriber, Idempotent Receiver, Service Activator (ch. 10); Control Bus, Detour, Wire Tap, Message Store, Smart Proxy, Channel Purger (ch. 11).

### 3.3 Ford, Richards, Sadalage & Dehghani (2021), *Software Architecture: The Hard Parts*, ch. 13 "Contracts", pp. 365–380

- A contract is "the format used by parts of an architecture to convey information or dependencies" (p. 366). Contracts range from strict (names, types and order fixed, checked when the software is built) to loose (plain name-value pairs) (p. 367). **Checked.**
- Loose contracts are easier to change but bring "lack of contract certainty, verification, and increased application logic" (p. 369); the ADR at the end of the chapter states the consequence: "More logic to validate contracts must reside in" the two sides (p. 380). **Checked.** **Inferred:** a Python dictionary and a file path are the loosest kind, so the receiver must check what it relies on.
- **Stamp coupling**: passing a large data structure when the receiver needs a small part. Contracts should be kept "at a 'need to know' level" (p. 369, pp. 376–377). **Checked.** This too argues for the supplier handing over only the training months.
- **Consumer-driven contract**: the receiver writes a test of what it needs; the supplier runs that test in its own build (pp. 373–375). Stated costs: "require engineering maturity" (every team must run the tests and act on failures) and "two interlocking mechanisms rather than one" (p. 375). **Checked.**
- "An architect cannot reduce semantic coupling via implementation" (p. 378; also p. 371). **Checked.** **Inferred:** the two sides must agree on what the test range means, whatever format carries it.

### 3.4 Freeman & Pryce (2010), *Growing Object-Oriented Software, Guided by Tests*, ch. 8 "Building on Third-Party Code", pp. 69–71

- "Don't mock types you can't change" (p. 69). Two risks: the tests become complicated, and "we have to be sure that the behavior we stub or mock matches what the external library will actually do… Even if we get it right once, we have to make sure that the tests remain valid when we upgrade the libraries" (p. 70). **Checked.**
- "Write an adapter layer": a thin set of objects that use the third-party code and present it in the application's own terms. "We keep this layer as thin as possible… We test these adapters with focused integration tests to confirm our understanding of how the third-party API works" (p. 70). **Checked.**
- For plain values from the third party: "They might be so fundamental that we just use them directly", or translate them (p. 71). **Checked.**
- **Inferred:** the manager is the adapter. The month ranges are the kind of value that is used directly. The missing piece is the focused test that runs the adapter against the real third-party rule.

### 3.5 Newman

The plan names "Newman ch 9". Newman (2020), *Monolith to Microservices*, has six chapters and no chapter 9. **Checked** (chapter list in the library folder). The chapter on contract tests is ch. 9 "Testing" of Newman (2021), *Building Microservices*, 2nd ed., which the library holds as chapter files without printed page numbers. I read that and the related part of its ch. 5.

- **Structural and semantic breakage** (2021, ch. 5, section "Structural Versus Semantic Contract Breakages", p. 26). Structural: a field is removed or added. Semantic: "the structure… remains the same but the behavior changes in such a way as to break consumers' expectations." And: "By using schemas… we can catch structural breakages. Catching semantic breakages requires the use of testing" (section "Should You Use Schemas?", p. 27). **Checked.** **Inferred:** #695 is a semantic breakage in this sense. No column, type or key changed.
- "If you are consuming data from a schemaless API, you still have expectations… I'd argue that you do have a schema, but it's just totally implicit rather than explicit" (ch. 5, p. 28). **Checked.**
- **Contract tests** (2021, ch. 9, section "Contract Tests and Consumer-Driven Contracts", pp. 21–24): the receiving team "writes tests that describe how it expects an external service will behave"; these "should pass when you run your own stubs, just as they should the real external service". In the consumer-driven form the supplier runs them on every build. It needs "good communication and trust"; "if both parties are in the same team (or are the same person!), then this shouldn't be hard." **Checked.**
- **Tolerant reader** (ch. 5, p. 30): the receiver ignores fields it does not need. **Checked.**
- **Database view** (2020, ch. 4, pp. 128–130): the supplier gives each receiver "a limited projection" that hides "information it shouldn't have access to." **Checked.** A third argument for a supplier-side cut.

### 3.6 Kleppmann (2017), *Designing Data-Intensive Applications*, ch. 4 "Encoding and Evolution", pp. 111–139

- Backward compatibility: new code can read old data. Forward compatibility: old code can read new data (p. 112). "Compatibility is a relationship between one process that encodes the data, and another process that decodes it" (p. 128). **Checked.**
- The writer's description of the data and the reader's description need not be identical, only compatible, and the reader must be able to find out which description the writer used; for a large file, "the writer of that file can just include the writer's schema once at the beginning of the file" (pp. 123–125). **Checked.**
- "Data outlives code" (p. 130): what is stored stays in its old form after the code is replaced. Storing something is "sending a message to your future self" (p. 129). **Checked.**
- **What the chapter does not cover:** every compatibility rule in it is about fields and types. It has nothing on a field that keeps its name and type while the meaning of its range changes. **Checked** by reading the section list; **Inferred** that this is the #695 case. The parts on Thrift, Protocol Buffers, Avro encodings, remote calls and message brokers (pp. 113–127, 131–138) are not relevant here.
- **Inferred:** two things apply here. A saved model is stored data that outlives the code that made it, so it should contain its own description (its training months). And the check for compatibility belongs where the reader meets the writer's output.

---

## 4. Recommendations for this code

Ordered. Each one names what it removes. The list ends at R6.

**The five questions, answered first.**

- **Who owns the cut?** The model package. *Case for the pipeline*: Content Filter (3.2), "need to know" contracts (3.3) and database views (3.5) all say a receiver that never holds the test months cannot train on them. *Case for the model package*: Selective Consumer (3.2), Conformist and Open Host Service (3.1). *For this setup* (**Inferred** from Checked facts): pipeline-core serves several families with one protocol, "full frame plus partition table", and at least stepshifter relies on it; evaluation needs the frame to the test end in the same run; the owner controls only views-hydranet. Evans' Open Host rule applies: keep the shared protocol, and do the one receiver-specific step on the receiver's side. views-hydranet is a Conformist that did not conform in one place. The fix is to conform there.
- **How is a change on one side detected on the other?** By the receiver comparing, at each run, the last month it is about to train on with the supplier's partition table (R3), and by one test that takes the frame range from the supplier's real rule (R4). A change of meaning cannot be detected by a schema (3.5).
- **Smallest check that would have failed on 2026-01-28.** `last training month == partition[run_type]["train"][1]`. Table 2.5: 408 ≠ 396. It would also have failed from 2025-01-07, when the disagreement first existed and was still harmless (**Read**, part 0, for the date).
- **What should the model package assert?** Three things, no more: (a) a partition entry exists for a calibration or validation run, otherwise stop; (b) after the cut, the last month present equals the train end exactly; (c) when evaluating, the model's recorded last training month is before the first test month. It should **not** re-check the whole month range of the frame, the test length, or the number of origins against 13: pipeline-core checks the first two (steps 5 and 7), and views-hydranet already derives the third from the table (`hydranet_manager.py:388`).
- **Anti-corruption layer or plain checked function?** Plain checked function. See section 5, item 1.

| # | What, where | Cost | Can be undone | Repo | Bug source it removes |
|---|---|---|---|---|---|
| R1 | Cut by month number in the manager. `hydranet_manager.py::_train_model_artifact` (`:279`) passes `partition_bound=partition["train"][1]` for calibration and validation. `_run_data_pipeline` (`:103`) loses the default `None`, so every caller states its bound. `volume_sampler.py::get_train_volume` (`:58-65`) is deleted; its two callers (`volume_sampler.py:126`, `training_engine.py:1577`) use the handler they were given. This is Option A, items 2, 3 and 5. | About 15 lines in 3 files. No new concept; one rule removed. The tests and documents that state the old rule must change in the same commit (**Read**: part 1, section 2). | Yes, one commit. | views-hydranet | The second, private definition of where training ends (3.1, duplicate concepts). Also the curriculum planner counting over test months (**Read**: part 2, N3), because it then receives a cut handler. |
| R2 | Forecasting: state `partition_bound=None` explicitly for a forecasting training run, and do not compare against `partition["forecasting"]["train"][1]`. The frame for forecasting is already only the train range (2.4). | 0 lines beyond R1. | Yes. | views-hydranet | Prevents a wrong stop when `--override_timestep` is used (2.4). **This is a decision for Simon, not an engineering detail:** once R1 removes the old rule, forecasting models train on the latest 36 months, which they never did (**Read**: part 0). Keeping the old behaviour for forecasting would mean keeping the old rule for one run type. |
| R3 | One check beside the filter, `_run_data_pipeline` after `:185`: if a bound was given and the last month present is not equal to it, stop with a message naming the run type, the bound and the month found. Option A, item 4. | About 5 lines, 1 file. No new concept. | Yes. | views-hydranet | A frame that ends before the train end would otherwise train on less without a message. It is also the run-time check that fails if the two sides disagree again (3.3: a loose contract must be checked by its receiver). |
| R4 | One test at the hand-over that uses the supplier's real rule: in the new file Option A names (`tests/test_training_partition_boundary.py`), build the fixture frame's month range with `views_pipeline_core.data.partitions.resolve_month_range(run_type, partition, None)`, with a partition whose test length differs from `len(steps)`; run the real `_run_data_pipeline` and `VolumeHandler`; assert the months handed to training are exactly the train range. | About 40 lines, 1 test file, 0 production lines. One test-time import of a pure function. pipeline-core is already a required dependency (`pyproject.toml:34`); the function is importable in the installed 3.3.4 (**Checked**). | Yes, delete the file. | views-hydranet | Fixtures that encode views-hydranet's own belief about what the pipeline hands over (3.4, the second risk). Today every training test uses a hand-built handler in which all months are training months (**Read**: part 2, c.2). |
| R5 | Record the training months in the saved model. `train/train_model.py` (sidecar written at `:127-128`; a sidecar is the small JSON file saved beside the weights): add first and last month, read from the handler's month channel, not from the config. `hydranet_manager.py::_setup_evaluation`: if the record exists and its last month is not before the first test month, stop; write the record into the emission manifest. | About 15 lines in 2–3 files. No new concept (sidecar and manifest exist). Details belong to part 6. | Yes. Old models lack the field. | views-hydranet | (i) No saved model can be asked what it was trained on, which is why earlier checks read the config instead (**Read**: part 1, section 1). (ii) After R1, evaluation still loads "the latest artefact for the run type" (`hydranet_manager.py:301-315`, **Checked**), which can be a model trained before the fix (3.6, "data outlives code"). **Decision for Simon:** what to do when the record is missing. My recommendation: warn and write "unknown" into the manifest, do not stop, because old models are needed to measure the effect of the leak. |
| R6 | File one issue on views-pipeline-core, text only: the hook contract at `managers/model/model.py:631-658` names a method that does not exist. Ask that it state the real hand-over: the frame covers the months from `resolve_month_range`; the model must train only on `partition[run_type]["train"]`; in forecasting the last month is `_data_loader.month_last`. | One issue. 0 lines for us. | Yes. | views-pipeline-core (issue only; Simon decides whether to file) | The half of the contract that is written nowhere (2.3). It is the cheapest form of Evans' customer/supplier relation: the rule is written where the authors of the other families read it. |

**Stopping point.** After R6 the hand-over has one definition of the training end, one run-time check, one test against the supplier's rule, and a record in each model. Nothing further is recommended from these sources.

**Considered and not recommended now.** An assertion in `_setup_evaluation` that the months of the computed origins are `test_start − 1 … test_start − 1 + (n − 1)`. It is the same class of defect (a position counted from the end of the array, `utils/utils_orchestration.py:31-40`), but no wrong result has been shown there; part 2 found it correct today. It stays with the open risk C-272 (**Read**: part 1).

**Option A's helper `_partition_for_run_type`.** My sources neither require nor forbid it. Two inline lookups that stop when the entry is missing are equally correct. Either way the `getattr(self, "_partition_dict", {}).get(run_type)` form at `:381` should go, because a missing table then means "no bound" (assertion (a) above).

**Files that are fine as they are for this question.** `utils/volume_handler.py` (no month-based slicing method is needed; the filter acts on the table before the handler is built), `utils/curriculum.py`, `utils/utils_orchestration.py`, `utils/data_fetcher.py`, and all of views-pipeline-core and views-models.

---

## 5. What the sources suggest that we should NOT do here, and why

1. **An anti-corruption layer** (Evans, 3.1): a module with its own partition class and a translator from pipeline-core's dictionary. Cost: a new module, a class, its tests, and a second vocabulary for the same thing. Rejected. Evans builds one when the two sides have different conceptual models. Here both sides mean the same by month number, train range and test range; the only conversion is month number to array position, which Evans calls a minor format change that an adapter handles (p. 320). #695 was not a foreign meaning entering views-hydranet. It was views-hydranet not using the shared meaning.
2. **Our own partition value object** (Option B in the earlier reading). Rejected, with a reason that reading did not have: pipeline-core already has `PartitionSet` (2.3). A second one in views-hydranet would be a new duplicate concept, the defect class itself. If one is ever wanted, use the supplier's.
3. **Moving the cut into pipeline-core** (Content Filter, "need to know" contracts, database view). Rejected for now. It changes a shared repository and the hand-over for every family, and evaluation still needs the full frame, so there would be two hand-overs per run. It removes no bug source that R1 does not remove.
4. **Consumer-driven contracts with tooling** (Pact, a contract broker; Hard Parts pp. 373–375, Newman ch. 9), or adding views-hydranet's tests to pipeline-core's build (Evans p. 316). Rejected: a second mechanism in a second repository's build, with the stated cost of "engineering maturity". R4 gives the detection inside views-hydranet's own suite. What is given up: the failure appears when views-hydranet's tests run against a new pipeline-core, not at the moment pipeline-core changes.
5. **An explicit schema, a version number on the frame, or a typed object across the repositories** (Newman's explicit schemas; Format Indicator; Kleppmann's schema evolution; a strict contract in the Hard Parts sense). Rejected: none of them would have failed on 2026-01-28. Columns, types and keys did not change. Newman says this himself (3.5). A strict contract would also force the two repositories to change together (Hard Parts p. 370).
6. **Re-checking in views-hydranet what pipeline-core already checks** (the full month range of the frame, the test length). Rejected: a duplicate check that every later change must also satisfy. The design preferences name this pattern (a validator that grew from 17 to 111 guards).
7. **Being tolerant about the fields we rely on.** Newman's tolerant reader is right for fields a receiver does not use. It is wrong for the partition entry: "no entry, so no bound" is the same silent outcome as #695.
8. **The message patterns listed as not relevant in 3.2.** They solve problems of delivery, routing and format between running programs. None of those problems exists here.

---

## 6. Where the sources disagree with each other, or with Option A

**With each other.**
- *Who filters.* Hohpe & Woolf (Content Filter), Hard Parts (stamp coupling) and Newman 2020 (database view) put the filter with the supplier. Hohpe & Woolf (Selective Consumer) and Evans (Conformist, Open Host Service) leave it with the receiver. The deciding facts here are that the supplier is shared and that the same run needs the uncut frame for evaluation.
- *Whose build runs the contract test.* Evans (customer/supplier), Hard Parts and Newman 2021 put the receiver's test in the supplier's build. Evans and Newman both add that this needs a supplier with a reason to keep it passing. GOOS puts the test in the receiver's own suite, against the real third-party code. For one person and a shared supplier, the GOOS form is the one that will keep being run.
- *Schemas.* Newman 2021 is strongly for explicit schemas; Hard Parts calls strict contracts brittle. For this defect the dispute does not matter (section 5, item 5).
- *Kleppmann.* The chapter treats compatibility as a property of encodings. Evans (p. 322) and Hard Parts (p. 378) say the difficulty is the meaning, which no encoding fixes. For #695 Evans and Hard Parts describe the case; Kleppmann contributes two narrower points (3.6).

**With Option A.**
- *Agrees:* where the cut goes (the manager), which number it uses for calibration and validation, removing the default `None`, the check beside the filter, and rejecting Options B and C.
- *Something smaller exists:* the two edits in R1 (pass the bound; delete `get_train_volume`) are the whole fix. The other Option A items are guards. They are worth having (R3), but should be labelled as guards so that the fix can be reviewed on its own.
- *Disagrees, forecasting:* Option A (its section 4.6) lets forecasting training "follow the partition (121, `month_last`)", and its check (item 4) requires the last month present to equal the bound. With `--override_timestep` the frame ends at the override month, not at the partition's train end (2.4), so that check would stop a valid run. For forecasting the bound must be `None` (R2), or come from `_data_loader.month_last`.
- *Disagrees, forecasting, second point:* Option A's section 4.6 offers a way to "keep forecasting unchanged" by passing `None`. That does not hold once its own item 5 deletes `get_train_volume`: with the rule gone, `None` means the whole frame, so forecasting models gain their latest 36 months either way. The choice has to be put to Simon as it is (R2).
- *Adds:* Option A's test T1 uses a frame with hand-chosen months 1–40. GOOS's second risk applies to it: the fixture states what views-hydranet believes the pipeline hands over. R4 takes the range from the pipeline's own rule. This is two lines of fixture, not a different test.
- *Adds:* Option A has no record of training months in the saved model (R5). Its tests guard the code. They cannot say anything about models already on disk.
- *Not required by my sources:* the helper `_partition_for_run_type` (section 4).

---

## 7. Open questions, as hypotheses with tests

| # | Hypothesis | Kind | Test that would settle it |
|---|---|---|---|
| Q1 | The R4 test would have failed at commit `5851a9c` (2026-01-28) and also at its parent. | Inferred from the arithmetic in 2.5 (Checked) and the dates in part 0 (Read) | Check out each commit in a scratch worktree, add the test body, run it with the partition table of that date. |
| Q2 | On the path views-hydranet uses for evaluation (streaming), pipeline-core does not compare the months of the emitted forecasts with the partition table. | Checked only for `model.py:1396-1500`: the call `_assert_predictions_in_step_window` is on the other branch (`:1500`). I did not read the later metric stage. | Read `model.py:1500-1606` and `managers/evaluation/stage.py`; then emit one origin shifted by a month in a test and see whether pipeline-core refuses it. |
| Q3 | With `--saved`, the frame views-hydranet reads from disk is still checked against the month range. | Not checked | Read the `use_saved` branch in `modules/dataloaders/dataloaders.py:797-958`; run with a saved file one month short. |
| Q4 | `--override_timestep` has been used for a HydraNet forecasting run. | Not known. It appears in no views-hydranet code or test (`command grep`). | Ask Simon; search the run logs of delivered forecasts. Decides how much R2's caveat matters in practice. |
| Q5 | The hook docstring names `get_train_data()` because a supplier-side "give me the training data" method was planned or removed. | Hypothesis | `git log -S get_train_data` in views-pipeline-core. If it once existed, its removal is the date the supplier stopped offering a cut. |
| Q6 | The first pipeline-core release that contains `data/partitions.py` is later than 3.0.0, so R4 needs the lower version limit in `pyproject.toml:34` raised. | Checked only that 3.3.4 has it; commit `d691ded` (2026-07-24) is the latest change to that rule | `git tag --contains d691ded` in views-pipeline-core. |
| Q7 | views-r2darts2 and views-baseline are not affected, because they cut by month number. | Read (part 2); I checked only stepshifter | An R4-style test in each, outside this investigation. |

---

## 8. Absent sources

**None of the six named sources is absent.** Notes on what was found, so the citations can be verified:

- Newman "ch 9" is not in Newman (2020), *Monolith to Microservices* (O'Reilly, ISBN 9781492047841), which has six chapters. It is ch. 9 of Newman (2021), *Building Microservices*, 2nd ed. (O'Reilly, ISBN 9781492034025; both Newman ISBNs are from memory, unverified), present as `papers/Newman2021_Microservices_Ch09_Testing.pdf`. I also read part of its ch. 5 and of ch. 4 of the 2020 book.
- Evans: `full_books/Domain Driven Design.pdf` is a converted copy without the printed page numbers. Page numbers in 3.1 are pages of that file and will not match a printed copy (Addison-Wesley, ISBN 0321125215).
- Hohpe & Woolf and Newman 2021: the chapter files have no printed page numbers; the pages given are pages of each chapter file.
- I read Evans ch. 14 from its opening through "Open Host Service" and the part of "Choosing Your Model Context Strategy" on external systems. I did not read "Published Language", "Unifying an Elephant" or "Transformations".

**Mentioned by the sources, not in the library, not read** (from memory, unverified):
- Fowler, M. (2011). "TolerantReader". martinfowler.com/bliki/TolerantReader.html. Newman 2021 ch. 5 cites it.
- Robinson, I. (2006). "Consumer-Driven Contracts: A Service Evolution Pattern". martinfowler.com/articles/consumerDrivenContracts.html. The origin of the consumer-driven contract idea used by Hard Parts and Newman.
- Gamma, Helm, Johnson & Vlissides (1994). *Design Patterns*. Addison-Wesley, ISBN 0201633612. Adapter and Facade, which Evans and GOOS build on; part 3 of this investigation covers that book.
