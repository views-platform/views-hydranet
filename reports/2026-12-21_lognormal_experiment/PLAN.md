# The lognormal experiment: written plan (story C2, #809)

**Status:** set by the owner on 2026-12-21 (arms as proposed below). Exploratory, frozen softly. Package: views-hydranet 0.3.0. Configs requested in views-models#825.

## Question

Does the lognormal size body (`nll_softplus_lognormal`, ADR-083) put the right level of deaths in the right cells, where the negative binomial body puts about a tenth in the largest cells (#722)?

## Arms (set by the owner)

| arm | body | everything else |
|---|---|---|
| control | `nll_softplus_nb` | as `violet_visitor` today: `UpsampleConv2`, threshold gate at 0.20, 300 lessons, no scheduled sampling, 4 passes x 4 trajectories |
| lognormal | `nll_softplus_lognormal` | identical to the control |

- Five seeds per arm (42 to 46), the calibration partition, the same released package version for both arms.
- First a 40-lesson rehearsal of one model per arm on a pod. Its log is read for a silent failure of the BatchNorm step (#753, now recorded beside the model, #817) before the full runs are asked for.

## Stated before any run

- A run stopped by the size limit of ADR-082 is a result, not a failed run.
- The arms differ in two things at once: the body, and the cells its loss reads. The NB is trained on all cells; the lognormal is trained only on cells with deaths, divided by all cells.
- The NB control keeps its own known faults (#733, #754).

## What is read (every statistic per kind of violence, at forecast steps 1, 6, 12, 18, 24, 36; never pooled)

1. Level by cell group: forecast against recorded deaths in the 10 largest cells, the next 90, other active cells, and quiet cells. Read from the distribution's own mean and from the delivered draws.
2. Counts above 10, 100 and 1,000: forecast chance against recorded share.
3. Where the recorded count falls inside the forecast distribution.
4. The score on cells with deaths.
5. World and country totals with intervals.
6. The order of cells, and agreement between seeds.

## What would count against the lognormal body

- Level in the 10 largest cells no better than the control's at most steps and kinds of violence.
- A level in quiet cells far above the recorded one (it overshoots there in the fits; to watch).
- Runs stopped by the size limit in more than one seed.

## Not decided here

- Whether to add a third arm (the truncated lognormal is dropped; a mixture is the owner's next candidate if this fails).
- The evaluation scripts (C1, #808) are validated on made-up forecasts before they read a model.
