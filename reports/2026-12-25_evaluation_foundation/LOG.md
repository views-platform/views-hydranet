# Log

- 2026-12-25: plan accepted by Simon, who asked for a full plan with a pre-registration and a definition of done.
  Drafts written. No exam result exists.
- 2026-12-25, before the freeze: the first version of the rule for the strength of clustering chose rho = 0 for sb,
  although the recorded spread between blocks was 3.4 against 1.0 without clustering. The candidates (0, 0.05, ...)
  were too far apart and "closest" could round down. Changed to finer candidates and "smallest that is at least as
  large". Only this spread had been computed, no measure had been scored.
- 2026-12-25, before the freeze: an independent reader (a separate agent with a clean context, which did not open the prepared
  data) checked the draft. It found the formulas and forecasts right and the decision rule and the tests not good enough.
  All eight points it wanted fixed were fixed:
  1. QS99 and MCR, which have no level, could make any level judgeable. Now they are only reported per type.
  2. A measure that prefers a weakly wrong forecast stayed in. Now it is out.
  3. CRPS "from any deaths up" ignored a single death: it counted from 1, so 0 and 1 were the same. Now it counts from
     level - 1. **The same mistake is in `../2026-12-24_scaling_plan/scoring.py`, so every CRPS labelled "any deaths" in the
     scaling results of 24 and 25 December leaves out single deaths, and the other levels start one death too high.**
     Those tables are not corrected here. Part 2 recomputes what it uses.
  4. Between equal sets the one with more draws was chosen. Now the one with the fewest.
  5. A failed control did not stop the decision. Now no table is written and the decision code stops.
  6. COUNT could cover errors of place that it was excused from. Now it cannot.
  7. 14 of the reader's 22 deliberate code breaks went unnoticed. New tests, worked out by hand, were written.
  8. A rounding fault at the 35% limit. Shares are now rounded to nine decimals.
  C5 was a prediction and not a control, and is now P1. Predictions that were true by construction were removed. The
  other remarks are stated in the text.
- Deliberate breaks after the fixes: 38 different breaks, 37 caught. The one not caught only changed the order of a list, which
  changes no result.
- Strength of shared luck chosen by the rule of section 6: sb 0.02, ns 0.05, os 0.1.
- **FREEZE:** the commit that adds this line. Nothing in `PREREGISTRATION_1.md`, `forecasts.py`, `measures.py`, `exam.py` or
  `decide.py` changes after it, except by a dated amendment made before the exam is read.
- 2026-12-25 02:19: first start with 8 workers was stopped for lack of memory (about 2.2 GB per worker). No score file existed.
  Restarted 02:21 with 3 workers. Same code, same random seeds.
- 2026-12-25 08:28: exam finished, 72 of 72 units, 3 workers. Read 10:45: frozen files unchanged against dfffac4, controls passed.
  Result in `part1/RESULT.md`. P2 and P8 wrong, the other six right. `part1/predictions.py` and `part1/tables.py` were written
  after the exam and only read its output.
- 2026-12-25: findings written into the evaluation document (`../2026-09-30_evaluation_learning_report.md` section 9f), with dated notes at
  the older statements they change. Two sentences in `part1/RESULT.md` were too broad and are corrected there. The list of measures is
  not yet accepted by Simon.
- 2026-12-25: Simon asked directly whether gate and body can be scaled for the next FAO forecast. `../2026-12-25_fao_too_low/README.md` answers it
  with an exploratory comparison in both directions. It used exact Brier before Simon accepted the list of measures, and it saw the numbers part 3
  was to be pre-registered on. Part 3 on these two runs can therefore only confirm, not test.
