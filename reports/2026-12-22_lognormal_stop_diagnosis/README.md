# Why the lognormal rehearsal stopped in its first forecast month (#829, #810)

**Question.** calm_lognormal (40 lessons, seed 42, views-hydranet 0.3.0) stopped at origin 335, month 1, on the size limit of ADR-082. 19 cells drew more state-based deaths than the limit of 1.75e7. Which cells were they, and what spread `s` did the model give them? Two candidates:

1. **The data asks for a wide spread.** Recorded sizes in cells that were quiet the year before pull towards a very wide spread (fitted best `s` up to 5.7 for state-based violence, `reports/2026-12-19_lognormal_decisions/DECISIONS.md` section 4).
2. **Cells the body's loss never reads.** The loss reads only cells with deaths, so in other cells the spread is whatever the network gives. The training plot of the predicted mean was infinite from lesson 1 (#829).

**What the script records** (`diagnose_first_month.py`), in the first forecast month only, with the model's own evaluation:
- `m` and `s` per cell and target, the gate, the drawn and delivered deaths, the limit per target;
- for each cell, in how many of the months fed to the model before the forecast it had a death;
- per target: the cells above the limit with their `m`, `s`, gate and history; the spread's quantiles over all cells and over cells the gate lets through; how many cells the gate lets through had no death in any input month; and the expected number of cells above the limit per month, from `1 - Phi((ln limit - m) / s)`.

Reading: if the cells above the limit had deaths in their input and an `s` near the fitted 2 to 6, candidate 1. If they had no death in any input month, or an `s` far above what any fit gave, candidate 2.

**How it runs.** On a pod, because the laptop cannot run HydraNet on the global grid. With the rehearsal's artefact in `models/calm_lognormal/artifacts/` and the 0.3.0 venv of `pod_run_model.sh`:

```
cd <views-models>/models/calm_lognormal
DIAG_OUT=/workspace/diag WANDB_MODE=offline <venv>/bin/python <path>/diagnose_first_month.py -r calibration -e -sa
```

The run is expected to stop on the size limit exactly as the rehearsal did; the files are written just before that. Output: `$DIAG_OUT/first_month.npz`, `$DIAG_OUT/summary.json`, and the summary in the log between `=== DIAG SUMMARY ===` lines.

**Checked before any pod (2026-12-22):** on a small CPU forecast from the package's tests (`tests/test_lognormal_body.py` helpers), the script's copy of the draw found the same cells above the limit as the package's own stop message (18 of 30). Nothing in the package is changed; the script wraps two methods at run time.

## Result of the first run (2026-12-22, pod)

The stop reproduced exactly (origin 335, month 1; 19 state-based cells above 1.7515e7). The spread is the cause, in cells with deaths: state-based, cells the gate lets through (708), median `s` 5.11, largest 19.5; all 19 cells above the limit had deaths in 5 to 152 input months. The count above the limit matches the model's own `m`, `s` (19 against 17.4 expected). Fits to recorded sizes gave about 1.4 to 2.1. Detail on #829; files in views-models `reports/2026-12-21_lognormal_rehearsal/calm_lognormal/stop_diagnosis/`.

## Second round: why does training widen the spread?

Three explanations, each with a reading that would show it:

1. **The spread pays for a poorly placed median.** If the median `m` is far from the recorded sizes, the likelihood is highest with a wide `s`. Reading: `s_wanted` (the one spread that makes the recorded deaths most likely given the model's own `m`) rises with the model's `s` over the lessons.
2. **Something else in training widens it** (the optimiser, the curriculum's late lessons, single windows). Reading: the model's `s` rises far above `s_wanted`, or rises in steps at particular lessons.
3. **The forecast's network mode widens it**, not training: BatchNorm uses saved statistics in the forecast and the statistics of each batch in training, and the forecast runs MC-dropout. Reading: the first forecast month's `s`, in the cells with a death in the origin month, shrinks when BatchNorm uses the month's own statistics (`DIAG_MODE=bn_batch`) or when dropout is off (`DIAG_MODE=no_dropout`).

Scripts:
- `watch_training.py`: a 40-lesson training of calm_lognormal (same config and seed as the rehearsal) that writes, after every lesson, the spread and median in the training windows' death cells, `s_wanted`, the same by recorded size, and the spread in cells without deaths. Tested on a small CPU training (tests' loop config): rows written per lesson; `s_wanted` recovers known spreads from 20,000 draws (1.5 → 1.496, 4.0 → 4.09, 0.7 → 0.715).
- `diagnose_first_month.py` with `DIAG_MODE` (`as_forecast`, `bn_batch`, `no_dropout`) and `DIAG_EXIT_AFTER=1`. Tested on a small real network with BatchNorm and dropout: `no_dropout` leaves 0 of 15 dropout layers on and repeats exactly; `bn_batch` changes the output; each ends after the first month.

Pod commands (calm_lognormal, the 0.3.0 venv; `total_lessons` 40 on the pod's checkout, as `--rehearsal 40` sets it):

```
cd <views-models>/models/calm_lognormal
DIAG_OUT=/workspace/watch WANDB_MODE=offline <venv>/bin/python <path>/watch_training.py -r calibration -t
# with the REHEARSAL's artefact (not the one just trained) in artifacts/:
for MODE in as_forecast bn_batch no_dropout; do
  DIAG_OUT=/workspace/diag_$MODE DIAG_MODE=$MODE DIAG_EXIT_AFTER=1 WANDB_MODE=offline \
    <venv>/bin/python <path>/diagnose_first_month.py -r calibration -e -sa
done
```

## Round 2 result (2026-12-22)

Full tables: issue #829, comment of 2026-12-22. Outputs: views-models `reports/2026-12-21_lognormal_rehearsal/calm_lognormal/stop_diagnosis_2/`.

- The body's log-scale median `m` does not depend on cell size: at lesson 40 (sb) it is 0.31 for cells with over 100 deaths and 0.08 for cells with 1–3 deaths. One shared spread (2.9–3.5) covers both, so it is too wide for the small cells (best 1.6) and still short for the large ones (best 5.0).
- The spread peaked near lessons 24–28 (sb median 6.7) and fell to 3.1 by lesson 40.
- Turning off MC dropout in the forecast cuts the cells above the ADR-082 limit 5–8 times; BatchNorm batch statistics make it about 3–4 times worse.
- Reading: hypothesis 1 (the spread pays for a median that does not know the size), with hypothesis 3 adding the extreme cells.
