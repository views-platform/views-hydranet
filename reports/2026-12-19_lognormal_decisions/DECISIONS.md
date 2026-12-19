# Decisions for the two lognormal bodies (story #801), draft 1, 2026-12-19

**Status:** draft 1. Nothing here is built. Each decision below has its math, its pseudocode where code follows from it, and a simulation that was run; every script is in this folder and prints the numbers quoted. Two decisions are the owner's and are marked so.

**The two bodies** (math page: `../2026-12-18_forecast_level_check/LOGNORMAL_SIZE_PART_math.md`). `Z` is lognormal, `ln Z ~ Normal(m, s^2)`. Body P, "plain": a recorded count `y` means `y-1 < Z <= y`. Body T, "cut at 1": `Z` kept only above 1, and `y` means `y <= Z < y+1`. Both are the "how many, given at least one" part; the gate is not changed.

**Data used.** Recorded deaths, the 64,742 land cells, cell-months with at least one death. Fit on months 133 to 456, read on months 457 to 562, which the fit never saw. Cell groups, set each month from the mean of the 12 months before: the 10 largest cells, the next 90, other cells with any death in those 12 months, cells with none. `x = log(1 + that 12-month mean)`. No model of ours is involved.

**Labels for a weakness:** *stops the arm*, *to solve in the implementation*, *to watch in evaluation*.

## Summary

| # | Decision | Proposal | Whose |
|---|---|---|---|
| 1 | Which numbers the network outputs | `m` and `s` for both bodies, with `m` taken as it comes and softplus on `s`. This needs one sentence added to ADR-079 Rule 1. The alternative that keeps the rule as it is: `tau` and `s` for Body T. Not option 2 of the math page. | owner |
| 2 | What the size loss is divided by | The number of all cells of the window, so that every death cell counts the same. Fixed in the code, no setting. | session, reported |
| 3 | Starting values | One constant for all three kinds of violence: `m = 0`, `s = 2`. | session, reported |
| 4 | The size limit | Its chance is computed from a trained model's own numbers before a pod forecast is paid. With the fitted numbers it is negligible for Body P and not negligible for Body T in non-state violence. | to watch |
| 5 | What is delivered and fed back | The whole-number draw (Body P: rounded up; Body T: rounded down). It is the sample of the distribution the loss fits. The plan said the continuous draw. | owner |
| 6 | Names | `nll_softplus_lognormal` and `nll_softplus_lognormal_cut_at_1`. | owner |

## 1. Which numbers the network outputs

### Math

For Body T the math page names three options. With `lam(a) = phi(a)/Phi(a)`:

- option 1: `tau = E[ln Z | Z >= 1] = m + s*lam(m/s)` and `s` (or `c = 1/s^2`). `tau > 0` and `s > 0` always, and every pair `(m, s)` has exactly one pair `(tau, s)`: `a + lam(a)` is increasing in `a = m/s` and runs over all positive numbers.
- option 2: `alpha = -m/s^2` and `c = 1/s^2`. `alpha` is positive only when `m < 0`.
- option 3: `tau` per cell, and `s` as one learned number per kind of violence.

A fourth, which the math page did not list for Body T: `m` and `s` themselves. `m` can be negative. ADR-079 Rule 1 says every output of a body gets softplus. Two facts about that:

- `log(expm1(softplus(r))) = r` exactly. So "the positive number `log(1 + e^m)` through softplus" and "`m` taken as it comes" are the same function. For Body P `e^m` is the median of `Z`.
- Softplus applied to `m` itself would force `m > 0`. Then no cell could have a typical event of one death: in cells with no recent deaths the fits below put `m` at -7.6 to -16.6 for Body T and at -0.25 to 0.13 for Body P.

### Pseudocode (only option 1 needs any)

    activate(raw):                     # option 1
        tau = softplus(raw[..., 0]);  s = softplus(raw[..., 1])
        a   = solve  a + lam(a) = tau/s      # Newton from a = tau/s; lam(a) = sqrt(2/pi)/erfcx(-a/sqrt2)
        m   = s*a                            # gradient: da/d(tau/s) = 1/(1 - lam(a)*(a + lam(a)))
    activate(raw):                     # m and s
        m = raw[..., 0];  s = softplus(raw[..., 1])

Checked (`lognormal_np.a_from_ratio`, `d1_descent.a_from_ratio_t`): over `m/s` from -2,000 to 40 the solve returns `tau/s` to a relative error of 3e-11, and the gradient agrees with finite differences to 5 digits. The gradient factor is 402 at `tau/s = 0.05` and 1 at `tau/s = 8`.

### Simulation A: what each choice can express, on recorded data

`d1_outputs_on_recorded_data.py`, results in `results/d1_flexible.*`. The numbers before the activation are a broken line through 7 knots in `x`. Expected deaths divided by recorded deaths, read months:

| kind | outputs | 10 largest | next 90 | other active | none recent | log score |
|---|---|---|---|---|---|---|
| state-based | T: `m`, `log s` (reference) | 1.89 | 0.88 | 0.97 | 0.76 | -2.9098 |
| state-based | T: `tau`, `s` | 1.92 | 0.88 | 1.04 | 0.79 | -2.9117 |
| state-based | T: `tau`, `c` | 1.82 | 0.88 | 1.05 | 0.89 | -2.9113 |
| state-based | T: `alpha`, `c` (option 2) | 1.2e12 | 567 | 1.26 | 0.69 | -2.9676 |
| state-based | T: `tau`, one `s` (option 3) | 2.88 | 1.17 | 1.01 | 0.45 | -2.9190 |
| state-based | P: `m`, `s` | 2.08 | 0.98 | 0.98 | 0.64 | -2.9164 |
| non-state | T: `m`, `log s` (reference) | 1.83 | 1.66 | 1.99 | 3.33 | -2.4419 |
| non-state | T: `tau`, `s` | 1.82 | 1.67 | 3.15 | 4.65 | -2.4442 |
| non-state | T: `tau`, `c` | 1.82 | 1.67 | 4.15 | 12.74 | -2.4441 |
| non-state | T: `alpha`, `c` (option 2) | 105 | 5.64 | 2.31 | 2.55 | -2.5032 |
| non-state | T: `tau`, one `s` (option 3) | 3.45 | 3.43 | 1.80 | 1.20 | -2.4828 |
| non-state | P: `m`, `s` | 2.10 | 1.82 | 1.92 | 1.78 | -2.4490 |
| one-sided | T: `m`, `log s` (reference) | 6.31 | 0.44 | 1.33 | 1.06 | -2.1567 |
| one-sided | T: `tau`, `s` | 6.64 | 0.42 | 2.42 | 1.45 | -2.1557 |
| one-sided | T: `tau`, `c` | 6.27 | 0.41 | 2.66 | 2.02 | -2.1553 |
| one-sided | T: `alpha`, `c` (option 2) | 11,686 | 0.69 | 1.83 | 1.09 | -2.1635 |
| one-sided | T: `tau`, one `s` (option 3) | 7.27 | 0.92 | 1.28 | 0.62 | -2.1674 |
| one-sided | P: `m`, `s` | 6.52 | 0.41 | 1.30 | 0.83 | -2.1572 |

Cell-months with 1,000 deaths or more in the 10 largest cells, state-based: recorded 122; expected 174 to 188 under every choice.

What this shows:

- **Option 2 cannot be built under Rule 1.** In the 10 largest cells the fitted `m` is 5.0 (state-based), so `alpha` would be negative. Held positive, the fit pushes the spread to 5.2 and the expected deaths to 1e12 times the recorded. Label: this option is dropped.
- **`m, s` and `tau, s` and `tau, c` express the same distributions**, as the math says. Their numbers in the two large groups agree to within 7%.
- **Option 3 is a restriction, and it costs most where the question is.** Its log score is the lowest of the choices that work, in all three kinds, and the 10 largest cells are further off (2.88 against 1.89; 3.45 against 1.83; 7.27 against 6.31). It is better in the quiet groups of non-state violence.
- *To watch in evaluation:* **every lognormal overshoots the 10 largest cells in months it has not seen**: about 1.9 times (state-based), 1.8 times (non-state), 6.3 times (one-sided), and Body P the same. The NB in use returns about a tenth there (#722). The upper end of the lognormal is heavier than the recorded sizes of the largest cells.
- *To watch in evaluation:* **in the quiet groups the expected deaths of Body T are not pinned down.** Fits with the same log score to two decimals give 3.3, 4.7 and 12.7 times the recorded deaths (non-state, cells with no recent deaths). The reason is the tie between `m` and `s` the math page describes: with nearly all values at 1 to 3, a very negative `m` with a very wide `s` fits as well as a moderate pair, and the two differ only far out. Body P does not have this tie.

A first run with a straight line in `x` (4 numbers, `results/d1_straight.*`) mixed two things, the choice of outputs and how straight each output is in `x`, and is kept only as a record. Its one clean result is the same failure of option 2.

### Simulation B: how fast gradient descent reaches the right level

`d1_descent.py`, results in `results/d1_descent.*`. Made-up data from a known Body T (78,385 cell-months at the recorded `x` values); a small network on `x`; Adam; every choice starts at the same distribution; 3 seeds. Expected deaths divided by the true expected deaths in the 10 largest cells, smallest and largest of the 3 seeds:

| outputs | 500 steps | 2,000 | 5,000 | 20,000 |
|---|---|---|---|---|
| `m`, `s` | 2.50 to 3.02 | 0.86 to 0.91 | 0.92 to 0.98 | 0.92 to 1.03 |
| `tau`, `s` | 0.39 to 0.42 | 0.69 to 0.78 | 0.90 to 1.00 | 0.90 to 0.97 |
| `tau`, `c` | 0.41 to 0.42 | 0.69 to 0.77 | 0.91 to 1.00 | 0.92 to 0.97 |
| `tau`, one `s` | 0.47 to 0.51 | 0.77 to 0.92 | 1.17 to 1.24 | 1.27 to 1.33 |

In the other three groups all of the first three are within 7% from 2,000 steps on. No gradient was non-finite in any run.

What this shows: the three choices that express the same distributions also reach the right level at about the same speed. The math page's worry that `m, s` is slow along its tie did not show as a disadvantage here; at 2,000 steps `m, s` was the closest. Option 3 settles 27 to 33% too high in the 10 largest cells, because the truth's spread differs between cell groups and one number cannot follow it.

### The decision (the owner's)

Simulations A and B leave no measured difference between `m, s` and `tau, s`. What differs is what has to be built and what has to be said:

- **`m` and `s`.** Nothing to solve, no extra gradient factor, the same two numbers for both bodies. It needs one sentence added to ADR-079 Rule 1, because `m` is a position on the log scale and must be able to be negative. The session's recommendation.
- **`tau` and `s`.** Rule 1 stays as it is. Costs: a solve inside every forward pass, its gradient (a factor of 402 at `tau/s = 0.05`, and larger below that, where nearly all events are one death), and their tests. Body P would still output `m`.
- **Option 3** stays possible with either, as a restriction for later: it is the one choice that removes the unpinned far tail of Body T (section 4), at a cost in the large cells.

## 2. What the size loss is divided by (#755), and the balance with the gate (#752)

### Math

Per window and month the loss of gate and size, written as one likelihood, is `sum over all cells of the gate's term + sum over death cells of the size term`. Divided by the number of cells of the window, the size part is `(sum over death cells) / (all cells)`. Dividing by the number of death cells instead gives every window-month with deaths the same weight: one death cell alone in its window then weighs as much as 50 that share a window.

### Simulation

`d2_denominator.py`, results in `results/d2.*`. The flexible fit of section 1, with each death cell weighted as the two denominators weight it. Stand-in for a window: the 32 x 32 tile of the grid the cell lies in (the real windows are drawn at random around events). Expected deaths divided by recorded deaths in the 10 largest cells, read months:

| kind | body | all cells | death cells |
|---|---|---|---|
| state-based | T | 1.89 | 9.88 |
| state-based | P | 2.08 | 49.8 |
| non-state | T | 1.83 | 2.48 |
| non-state | P | 2.10 | 2.51 |
| one-sided | T | 6.31 | 302 |
| one-sided | P | 6.52 | 3.81 |

The share of the weight the 10 largest cells carry changes little (state-based: 2.9% to 2.4%), but the fitted spread there rises (Body T, state-based: 1.41 to 2.08), and the expected deaths rise with it. In five of the six rows the level in the 10 largest cells is worse when the loss is divided by the number of death cells.

### Settled by the session

- The size loss of the two new bodies is divided by the number of all cells of the window. Fixed in the code; not a setting. (The truncated NB keeps its setting and its default; existing bodies are not changed.)
- A window-month without deaths gives a size loss of 0 that is still connected to the network's graph.
- *To watch in evaluation:* the balance. The package multiplies a body's loss by 0.5 and a gate's loss by 1.0 when the balancer is frozen (#752). That is shared code, used by every existing body, and is not changed here. With the denominator above, the median death cell shares its tile-month of 1,024 cells with 10 to 22 death cells, so the size loss is of the order of 0.03 to 0.06 per window-month before the 0.5. Whether the 0.5 matters for the level cannot be told without the network; the experiment reads the level by cell group at every step.

## 3. Starting values

The network's head starts every cell and all three kinds of violence at one constant per output. `d3_d4_start_and_limit.py`, results in `results/d3_d4.out`: loss per cell-month with deaths at the start, beside the loss of the fitted curve.

| start | state-based T / P | non-state T / P | one-sided T / P |
|---|---|---|---|
| fitted curve | 2.72 / 2.73 | 2.67 / 2.68 | 2.40 / 2.40 |
| `m = 0, s = 2` | 2.90 / 2.96 | 2.80 / 2.82 | 2.54 / 2.48 |
| `m = 0, s = 1.5` | 2.98 / 3.10 | 2.85 / 2.94 | 2.53 / 2.56 |
| `m = 0, s = 0.69` (a zero bias) | 5.32 / 5.37 | 4.95 / 5.01 | 4.11 / 4.16 |

**Settled by the session:** `m = 0, s = 2` (for option 1: `tau = 1.60, s = 2`). It is within 9% of the fitted loss for both bodies and all three kinds, so one constant is enough. A zero bias is not usable: the loss starts at twice the fitted value, with single cells at 64 to 169.

## 4. The size limit of ADR-082

A forecast stops when one drawn value is above 1,000 times the largest value of that kind in the training months: 3.6e7 (state-based), 1.7e6 (non-state), 2.1e8 (one-sided). Nothing is bounded.

`d3_d4_start_and_limit.py`. Chance that a forecast of 36 months x 16 trajectories is stopped, if the model's numbers were those of the flexible fit and a value were drawn in every cell-month that had deaths:

| kind | T: `m`, `log s` | T: `tau`, `s` | T: `tau`, `c` | T: `tau`, one `s` | P: `m`, `s` |
|---|---|---|---|---|---|
| state-based | 3e-9 | 1e-6 | 7e-6 | 2e-6 | 2e-11 |
| non-state | 2e-3 | 1.5e-2 | 5e-2 | 2e-4 | 3e-6 |
| one-sided | 2e-5 | 5e-5 | 8e-5 | 8e-7 | 2e-5 |

For Body T with a spread per cell, almost all of the chance in non-state violence comes from the quiet groups, where the fitted spread is 4 to 9.5: the unpinned far tail of section 1. Three fits with the same log score to two decimals differ by a factor of 24 in this chance.

For a single cell that is open in every month of every trajectory (576 draws), state-based, the chance that this cell alone stops the forecast:

| median size | s = 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|
| 100 | 4e-15 | 5e-8 | 9e-5 | 6e-3 |
| 1,000 | 8e-10 | 5e-5 | 8e-3 | 0.13 |
| 10,000 | 1e-5 | 0.012 | 0.26 | 0.84 |

- *To watch in evaluation:* Body T in non-state violence. At 0.2 to 5% per forecast, an arm of 65 forecasts would see at least one stop with a chance of 12 to 96%. A stop is a result, not a failed run.
- *To solve in the implementation:* before a pod forecast is paid, this chance is computed from the trained model's own numbers at the first forecast month (gate probability, `m`, `s` per cell). Story B5 does it for the 30-lesson models.

## 5. What is delivered and fed back (the owner's)

The plan said: the continuous draw. The loss, however, fits a distribution over whole numbers: Body P's `y` is `Z` rounded up, Body T's is `Z` rounded down. The sample of that distribution is the whole number. The network was trained on inputs `log1p(recorded whole number)`.

`d5_fed_back_value.py`, results in `results/d5.out`: one draw per cell-month with deaths in the read months. Mean of `log1p(value)` in cells with no recent deaths:

| kind | recorded | P continuous | P whole | T continuous | T whole |
|---|---|---|---|---|---|
| state-based | 1.30 | 0.95 | 1.23 | 1.41 | 1.28 |
| non-state | 1.27 | 1.16 | 1.41 | 1.57 | 1.45 |
| one-sided | 1.19 | 0.93 | 1.23 | 1.43 | 1.30 |

With Body P, 31 to 44% of continuous draws are below 1: input values the network never saw in training. In five of the six body-and-kind pairs the whole-number draw is closer to the level of recorded inputs.

**The session's recommendation:** deliver and feed back the whole-number draw. The delivered value is then the value that was fed back, a whole number in deaths, as for the NB bodies. The review of 2026-12-18 found no material difference between the two in a made-up forecast, so this rests on consistency with the loss and with the training inputs, not on a measured gain.

## 6. Names (the owner's)

ADR-081's format is `<loss>_<activation>_<emit>`, every part spelled out. Proposal: `nll_softplus_lognormal` (plain) and `nll_softplus_lognormal_cut_at_1`. The existing `nll_softplus_truncated_nb` is cut at zero; "truncated" alone would not say where the lognormal is cut.

## 7. What the session predicted, and what happened

Written in each script before it ran.

- Option 2 "gives well under half of the recorded deaths in the 10 largest cells": wrong in direction. It fails, but by giving far too many.
- "`tau, s` and `tau, c` within 10% of the reference in every large group" (straight-line run): wrong; they were at 0.34 against 1.64. The cause was the set-up, not the outputs, and the flexible run replaced it.
- "`m, s` below 0.9 of the truth at 5,000 steps": wrong; it was at 0.92 to 0.98.
- "Under the death-cell denominator the 10 largest cells carry less than half the share of weight": wrong; the share falls by a sixth. "Their level moves by more than 10%": right, by far more.
- "Option 3 more than 20% off in the 10 largest cells": right.

## 8. Files

`cells.py` (the table of cell-months with deaths), `lognormal_np.py` (the two bodies in numpy), `d1_outputs_on_recorded_data.py`, `d1_descent.py`, `d2_denominator.py`, `d3_d4_start_and_limit.py`, `d5_fed_back_value.py`, and `results/`. The first argument of every script is the cache file `cells.py` writes; it is not in the repository. Input data: the pull of 2026-12-13 named in `cells.py`.
