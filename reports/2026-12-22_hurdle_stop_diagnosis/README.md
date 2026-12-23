# Why the hurdle rehearsal stopped in its first forecast month (views-models#828)

**Question (Simon, 2026-12-22):** is there a bug or an error behind the stop, before a 300-lesson run?

**What happened.** tidal_lantern (zero-truncated NB body, views-hydranet 0.3.1, 40 lessons, seed 42)
stopped at origin 335, month 1, on the ADR-082 size limit: one ns draw of 1.909e6 against a limit of
1.669e6 (3 of 259,200 cells above). The control copper_kettle (NB body, same everything else) finished,
but its ns draws reach 712 times the largest ns training value (1.189e6 at the 10th origin), and in
every origin 14 to 24 of 37 million ns draws are above 10,000.

**Two candidates, each with the reading that would show it:**

1. **A bug in the draw.** The exact sampler of #441 (new in 0.3.1) draws more large values than the
   model's own `(mu, theta)` imply. Reading: in the `sampler_check` rows, the share of fresh draws
   above the limit is far from `p_over_formula`, or the draws' mean is far from the family's mean;
   or the count of cells above the limit is far above `expected_cells_above_limit_open`.
2. **The model's parameters ask for it.** A few cells get a very small `theta` (spread), so the
   distribution itself has a very long tail. For the truncated body this is stronger: as `theta`
   goes to 0 the zero-truncated NB becomes the logarithmic distribution, whose draws reach about
   `mu/theta`. Example (checked on CPU): `mu` = 3, `theta` = 1e-4 gives P(Y > 10,000 | Y > 0) = 8%.
   Reading: the cells above the limit have tiny `theta`, and the observed count matches the expected.

Also recorded: whether those cells had any death in the months fed to the model, and the same in two
network modes (MC dropout off; BatchNorm on the month's own statistics), which changed the lognormal's
count 5 to 8 times (reports/2026-12-22_lognormal_stop_diagnosis).

**Script:** `diagnose_nb_first_month.py`, which wraps `HydraNetInference._draw_month` at run time
(nothing in the package changes). It works for both arms (`nb` and `truncated_nb`).

**Checked on the laptop before any pod (2026-12-22, CPU, views-hydranet 0.3.1):**
- the tail formula against scipy's exact NB and zero-truncated NB survival: largest relative error
  0.2% on six settings with limits 1e4 to 1.7e6; limits below 1e4 are refused (there it is off by half);
- on a synthetic month, for both families: the planted cell above the limit is found; in a cell with
  P(Y > 1e5) of 1.2% (nb) and 9.9% (truncated_nb), 20,000 package draws give 1.20% and 9.77% (within 1 SE);
- a sampler that multiplies draws by 3 is seen (2.05% against 1.22%; 17.5% against 9.9%).

**Pod commands** (one pod; each run ends after the first month, so a few minutes each after data load):

```
for M in tidal_lantern copper_kettle; do
  cd <views-models>/models/$M      # with that model's REHEARSAL artefact (.pt and .pt.config.json) in artifacts/
  for MODE in as_forecast no_dropout bn_batch; do
    DIAG_OUT=/workspace/diag_${M}_$MODE DIAG_MODE=$MODE DIAG_EXIT_AFTER=1 WANDB_MODE=offline \
      <0.3.1 venv>/bin/python <path>/diagnose_nb_first_month.py -r calibration -e -sa
  done
done
```

Output per run: `first_month.npz`, `summary.json`, and the summary in the log between
`=== DIAG SUMMARY ===` lines.

## The 300-lesson tidal_lantern stop (2026-12-23)

The 300-lesson run (views-models `reports/2026-12-23_hurdle_300/tidal_lantern/`, model
`calibration_model_20261223_022822.pt`) stopped in forecast month 6, not month 1: origin 335,
pass 0, trajectory 0, on `lr_ns_best`, 4.2278e6 at row 154, column 388, one cell above 1.669e6.
`DIAG_MONTH` picks the month inspected (default 1, the earlier behaviour). Months 1 to 5 run
unchanged, each from its own seeded stream, so month 6 sees the same fed-back draws as the run.

```
cd <views-models>/models/tidal_lantern   # with the 300-lesson .pt and .pt.config.json in artifacts/
for MODE in as_forecast no_dropout bn_batch; do
  DIAG_OUT=/workspace/diag300_$MODE DIAG_MODE=$MODE DIAG_MONTH=6 DIAG_EXIT_AFTER=1 WANDB_MODE=offline \
    <0.3.1 venv>/bin/python <path>/diagnose_nb_first_month.py -r calibration -e -sa
done
```

Output per run: `month_6.npz` (the earlier runs wrote `first_month.npz`), `summary.json`.
Tested on CPU: the month selector picks only `pass 0, trajectory 0, month 6` (not month 16 or 36,
another pass or trajectory, or the correlated-gate label); `DIAG_MONTH=0` is refused.
