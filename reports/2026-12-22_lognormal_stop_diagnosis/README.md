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
