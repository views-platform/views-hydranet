# The hurdle experiment: written plan (story E4, #833)

**Status:** arms, composition and rehearsal set by the owner on 2026-12-22. Exploratory, frozen softly. Package: views-hydranet 0.3.1. Configs requested in views-models#828.

## Question

Does a proper hurdle put more of the recorded deaths in the cells where they happen than the NB body does?
- The hurdle is a gate trained on every cell, plus a zero-truncated NB size part trained only on cell-months with deaths, both divided by the same number of cells.
- The NB body (`#722`, `#831`) puts about a tenth of the recorded deaths in the largest cells and about a quarter in total.

## What was tried before, and what is new (checked 2026-12-22, epic #832)

- Training the size loss only on cell-months with deaths, only on windows with an event, or on padded windows was tried in June and July 2026. All of it was point bodies or the plain NB loss on a subset. The network always saw every cell (loss mask only).
- A zero-truncated NB hurdle was trained twice: M45 (2026-08-24, 4 seeds) and amber_kestrel (2026-10-13). Both divided the size loss by each window's count of cells with deaths (#755), with the size term 35× the gate term. Both drew forecasts with the faulty sampler (#441).
- New in 0.3.1:
  - the textbook loss, Σ log Bernoulli over all cells plus Σ log f_trunc over cells with deaths, both divided by N, at weight 1 each (#755, #752);
  - exact draws (#441).
- The NB control trains on the same package, so it gets the new plain-sum loss weights too (#752).

## Arms (set by the owner)

| arm | body | everything else |
|---|---|---|
| N (control) | `nll_softplus_nb` | calm_binomial: `UpsampleConv2`, `threshold_gate` 0.20, `body_supervision='all'`, frozen balancer, seed 42, calibration partition, `land_gaul` |
| H (hurdle) | `nll_softplus_truncated_nb` | identical to N |

- **Both arms:** `diagnostic_visualizations: True` (the owner's requirement), `dump_body_mean: True`, `views-hydranet==0.3.1`.
- **First a 40-lesson rehearsal of each arm on a pod.** The 300-lesson runs need the owner's yes again after the rehearsal has been read.

## Stated before any run

- A run stopped by the size limit of ADR-082 is a result, not a failed run.
- One seed per arm. Run-to-run variance is not measured (C-372), so a small difference cannot be told from noise.
- A 40-lesson model is a rehearsal. Its numbers show whether the run works and what it looks like, not which body is better.
- The NB control keeps its own known faults (#733, #754: the spread at its floor).

## What is read

Every statistic is reported:
- for **every forecast step, 1 to 36**, with nothing pooled over time;
- for **sb, ns and os separately**, with nothing summed across types;
- for **each of the 13 origins separately**, with the across-origin spread beside it, never only a pooled number.

The statistics:
1. Level by cell group: forecast against recorded deaths in the 10 largest cells, the next 90, other active cells, and quiet cells. Read from the distribution's own mean (`dump_body_mean`) and from the delivered draws.
2. Level by the cell's deaths in its last known month (0, 1–3, 4–100, more than 100): gated mean against recorded.
3. Counts above 10, 100 and 1,000: forecast chance against the recorded share.
4. Where the recorded count falls inside the forecast distribution (PIT).
5. The score on cells with deaths, and the score on all cells.
6. Occurrence: AP and Brier of the gate.
7. World totals with intervals, against recorded.
8. The visual diagnostics of both arms, read side by side.

## What would count against the hurdle (named in advance)

- **M45's failure, checked by name:** AP at step 18 lower than the control's, and false-positive size at step 18 higher.
- Level in the 10 largest cells no better than the control's at most steps and types.
- Level in quiet cells far above the recorded one.
- A stop on the size limit.

## Not decided here

- Seeds beyond 42.
- The evaluation scripts (#808) are validated on made-up forecasts before they read either model.
