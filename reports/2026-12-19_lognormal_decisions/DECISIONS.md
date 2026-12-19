# Decisions for the two lognormal bodies (story #801), draft 2, 2026-12-19

**Status:** draft 2, after an independent review of draft 1 (section 8 lists what it changed). Nothing here is built. Each decision below has its math, its pseudocode where code follows from it, and a simulation that was run; every script is in this folder and prints the numbers quoted. Three decisions are the owner's and are marked so.

**The two bodies** (math page: `../2026-12-18_forecast_level_check/LOGNORMAL_SIZE_PART_math.md`). `Z` is lognormal, `ln Z ~ Normal(m, s^2)`. Body P, "plain": a recorded count `y` means `y-1 < Z <= y`. Body T, "cut at 1": `Z` kept only above 1, and `y` means `y <= Z < y+1`. Both are the "how many, given at least one" part; the gate is not changed.

**Data used.** Recorded deaths, the 64,742 land cells, cell-months with at least one death. Fit on months 133 to 456, read on months 457 to 562, which the fit never saw. Cell groups, set each month from the mean of the 12 months before: the 10 largest cells, the next 90, other cells with any death in those 12 months, and quiet cells (none). `x = log(1 + that 12-month mean)`. No model of ours is involved.

**Labels for a weakness:** *stops the arm*, *to solve in the implementation*, *to watch in evaluation*.

## Summary

| # | Decision | Proposal | Whose |
|---|---|---|---|
| 1 | Which numbers the network outputs | Body T: `tau` and `s`, softplus on both, as ADR-079 Rule 1 asks. Body P: `m` and `s`, where `m` taken as it comes is the same function as softplus on `log(1 + e^m)`. Not option 2 of the math page. | owner |
| 2 | What the size loss is divided by | The number of all cells of the window, so that every death cell counts the same. Fixed in the code, no setting. It rests on the math; the simulation is mixed. | session, reported |
| 3 | Starting values | One constant for all three kinds of violence: `m = 0`, `s = 2`. | session, reported |
| 4 | The size limit | In quiet cells the recorded sizes want a very heavy tail from Body T. Its chance of a stop is about 1 in 25,000 to 1 in 250 per forecast from those cells alone, in every kind of violence, before any effect of feeding draws back. For Body P it is below 1 in 10 million. Computed from a trained model's own numbers before a pod forecast is paid. | to watch |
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
- Softplus applied to `m` itself would force `m > 0`. For Body P that forbids a cell in which more than half of the events are one death (`P(y = 1) = Phi(-m/s)`). For Body T it does not forbid such a cell (`m = 0.01, s = 0.3` gives 98% ones), but it forbids what the recorded sizes of quiet cells ask for: a very negative `m` with a wide `s` (section 4).

### Pseudocode (only option 1 needs any)

    activate(raw):                     # option 1
        tau = softplus(raw[..., 0]);  s = softplus(raw[..., 1])
        r   = tau/s
        a   = Newton on a + lam(a) = r, from a = r            if r >= 0.03;   lam(a) = sqrt(2/pi)/erfcx(-a/sqrt2)
              -(1/r - 2r)                                     if r <  0.03    # series; Newton loses its slope there
        m   = s*a                            # gradient: da/d(tau/s) = 1/(1 - lam(a)*(a + lam(a)))
    activate(raw):                     # m and s
        m = raw[..., 0];  s = softplus(raw[..., 1])

Checked (`lognormal_np.a_from_ratio`, `d1_descent.a_from_ratio_t`): over `m/s` from -100,000 to 40 the solve returns `m/s` to a relative error of 2e-6, and the gradient agrees with finite differences to 5 digits. The gradient factor is 402 at `tau/s = 0.05`, 2,502 at 0.02, and 1 at 8. *To solve in the implementation:* draft 1 used Newton everywhere and returned NaN at `tau/s = 0.0001` (found by the review); the series branch repairs it, and the production code needs its own accuracy test across the join at 0.03.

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
- **`m, s` and `tau, s` and `tau, c` reach the same distributions by the math** (one pair for every pair). This table does not test that: between the knots the three are different curve families, so their differences in the table come from the set-up. In the two large groups they agree to within 7%; in the quiet groups they do not, and section 4 reads the quiet cells without any curve.
- **Option 3 is a restriction, and it costs most where the question is.** Its log score is the lowest of the choices that work, in all three kinds, and the 10 largest cells are further off (2.88 against 1.89; 3.45 against 1.83; 7.27 against 6.31). It is better in the quiet groups of non-state violence.
- *To watch in evaluation:* **every lognormal overshoots the 10 largest cells in months it has not seen**: about 1.9 times (state-based), 1.8 times (non-state), 6.3 times (one-sided), and Body P the same. The NB in use returns about a tenth there (#722). The upper end of the lognormal is heavier than the recorded sizes of the largest cells.
- *To watch in evaluation:* two single numbers in the table are not what they seem. One-sided, next 90, 0.44: one cell-month of 59,729 deaths is 66% of the recorded deaths of that group. Non-state, quiet cells, above 3: the recorded mean of such cell-months is 12.0 in the fit months and 5.5 in the read months.

A first run with a straight line in `x` (4 numbers, `results/d1_straight.*`) mixed two things, the choice of outputs and how straight each output is in `x`, and is kept only as a record. Its one clean result is the same failure of option 2.

### Simulation B: how fast gradient descent reaches the right level

`d1_descent.py`. Made-up data from a known Body T (78,385 cell-months at the recorded `x` values of state-based deaths); a small network on `x`; Adam; every choice starts at the same distribution; 3 seeds; no gradient was non-finite in any run. Two truths.

**Truth 1, the straight-line fit** (quiet cells: `m = -1.3, s = 1.7`; results in `results/d1_descent.*`). Expected deaths divided by the true expected deaths in the 10 largest cells, smallest and largest of the 3 seeds:

| outputs | 500 steps | 2,000 | 5,000 | 20,000 |
|---|---|---|---|---|
| `m`, `s` | 2.50 to 3.02 | 0.86 to 0.91 | 0.92 to 0.98 | 0.92 to 1.03 |
| `tau`, `s` | 0.39 to 0.42 | 0.69 to 0.78 | 0.90 to 1.00 | 0.90 to 0.97 |
| `tau`, `c` | 0.41 to 0.42 | 0.69 to 0.77 | 0.91 to 1.00 | 0.92 to 0.97 |
| `tau`, one `s` | 0.47 to 0.51 | 0.77 to 0.92 | 1.17 to 1.24 | 1.27 to 1.33 |

In the other three groups the first three choices are within 7% from 2,000 steps on. Option 3 settles 27 to 33% too high in the 10 largest cells, because the truth's spread differs between cell groups and one number cannot follow it.

**Truth 2, the flexible fit** (quiet cells: `m = -7.6, s = 3.1`, where `m` and `s` are tied most strongly; added after the review; results in `results/d1_descent_flexible_truth.*`). At 20,000 steps:

| read | `m`, `s` | `tau`, `s` |
|---|---|---|
| expected deaths / true, 10 largest | 0.89 to 1.13 | 0.76 to 0.88 |
| expected deaths / true, quiet cells | 0.74 to 0.75 | 0.73 to 0.77 |
| cell-months of 1,000 or more / true, other active | 0.38 to 0.50 | 0.88 to 0.94 |
| cell-months of 1,000 or more / true, quiet cells | 0.14 to 0.16 | 0.32 to 0.34 |
| loss (the truth cannot be beaten) | 2.7234 to 2.7241 | 2.7233 to 2.7235 |

At 5,000 steps the 10 largest cells stood at 0.70 to 0.76 (`m`, `s`) and 0.77 to 0.88 (`tau`, `s`), and the loss of `tau`, `s` was lower in every seed at 500, 2,000 and 5,000 steps.

What this shows:

- On the easy truth the choices that reach the same distributions also reach the right level at about the same speed.
- On the hard truth neither has reached it after 20,000 steps. `tau`, `s` is ahead where the tie matters: the far tail of the quiet groups, at about twice the share of the truth, and the loss. In the 10 largest cells neither is consistently closer.
- So the worry of the math page, that `m, s` is slow along its tie, is real in the hard case. Draft 1 said the opposite from the easy truth alone.
- *To watch in evaluation:* a small network on one input stands in for the real one here. How many steps the real network needs is not known from this.

### The decision (the owner's)

- **`tau` and `s` for Body T.** The session's recommendation in draft 2. ADR-079 Rule 1 stays as it is, and it is the faster choice where `m` and `s` are tied. Costs: a solve inside every forward pass with a second branch for small `tau/s`, its gradient (a factor of 402 at `tau/s = 0.05` and 2,502 at 0.02), and their tests.
- **`m` and `s` for Body T.** Nothing to solve. It needs one sentence added to Rule 1, and it is slower along the tie in the hard case.
- **Body P outputs `m` and `s` in either case.** `m` taken as it comes equals softplus on the positive number `log(1 + e^m)`, and `e^m` is the median of `Z`. The new decision record for the lognormal bodies says so in these words.
- **Option 3** (one `s` per kind of violence) stays possible later as a restriction: it removes the freedom of a single cell's spread (section 4), at a cost in the large cells.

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

The share of the weight the 10 largest cells carry changes little (state-based: 2.9% to 2.4%), but the fitted spread there rises (Body T, state-based: 1.41 to 2.08), and the expected deaths rise with it. In five of the six rows the expected deaths of the 10 largest cells are further from the recorded when the loss is divided by the number of death cells.

The script's second measure reads the other way (found by the review). Cell-months of 1,000 deaths or more in the 10 largest cells, state-based, recorded 122: expected 174 (Body T) and 187 (Body P) with all cells, 136 and 137 with death cells. On this measure the death-cell denominator is closer in four of the six rows. The large numbers in the table above come from the curve's last knot: 90 cell-months above `x = 6.5` in the fit months decide it, and they serve 252 cell-months in the read months that hold 58% of the group's deaths (the reviewer's count).

So the simulation does not settle this. The decision below rests on the math: with the number of all cells, the loss of gate and size is one likelihood in which every death cell counts once.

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

### The quiet cells alone

`d4b_quiet_cells_alone.py`, results in `results/d4b.out`; added after the review. Every cell-month with deaths in a cell with no death in the 12 months before has `x = 0` exactly, so one pair `(m, s)` is the whole model for that group and no curve is involved. 48 to 50% of these cell-months are one death (40% in non-state) and 62 to 72% are one to three; the largest are 2,400, 1,653 and 131,883.

Body T, the loss above the best of the grid (1.92 units is the usual 95% range for one number), and the chance that a forecast of 36 months x 16 trajectories is stopped by a draw in these cells:

| `s` | state-based: loss, chance | non-state: loss, chance | one-sided: loss, chance |
|---|---|---|---|
| 2.0 | 182, 5e-17 | 86, 1e-9 | 290, 1e-20 |
| 3.0 | 30, 2e-9 | 4.0, 6e-5 | 91, 2e-11 |
| 3.6 | 11, 1e-7 | **0**, 9e-4 | 55, 4e-9 |
| 4.4 | 2.3, 3e-6 | 2.8, 6e-3 | 32, 2e-7 |
| 5.7 | **0**, 4e-5 | 9.7, 3e-2 | 16, 5e-6 |
| 9.5 | 2.3, 5e-4 | 21, 0.15 | 4.5, 1e-4 |
| 20 | 4.9, 2e-3 | 28, 0.28 | 0.6, 5e-4 |
| 30 | 5.4, 2e-3 | 29, 0.31 | **0**, 6e-4 |

| | state-based | non-state | one-sided |
|---|---|---|---|
| Body T at its best: `m`, `s` | -28, 5.7 | -7.2, 3.6 | no best: the loss still falls at `s = 30` |
| Body T, chance of a stop per forecast | 4e-5 | 9e-4 | 5e-4 to 6e-4 |
| Body T, expected value of one draw | 12.5 | 19.6 | 3,111 at `s = 30`, and rising with `s` |
| Body P at its best: `m`, `s` | 0.06, 1.87 | 0.50, 1.99 | -0.05, 2.11 |
| Body P, loss against Body T's best | +6.6 | -22.8 | -14.1 |
| Body P, chance of a stop per forecast | 2e-16 | 3e-8 | 1e-15 |
| recorded mean, fit months / read months | 7.7 / 8.6 | 12.0 / 5.5 | 51.5 / 8.1 |

What this shows:

- **In quiet cells the recorded sizes pull Body T towards a power law.** With half the values at 1 and a few very large ones, the best fit has a very negative `m` and a wide `s`. In one-sided violence the fit has no end: the loss keeps falling as `s` grows, towards a power law whose expected value is infinite (exponent 0.91). Label: *to watch in evaluation.*
- **The chance of a stop from these cells alone is about 4e-5 to 4e-3 per forecast for Body T** (the best fits, and non-state's 95% range upwards), in every kind of violence. Over 65 forecasts that is a chance of 0.3% to 23% of at least one stop. For Body P it is below 1e-7.
- **Body P fits the quiet cells better than Body T in non-state and one-sided violence**, and worse in state-based.
- *To watch in evaluation:* the expected value of Body T in quiet one-sided cells is not a usable number. The evaluation (story C1) reads counts above thresholds and where the recorded value falls inside the distribution there, not the mean.

### With a fitted curve, and what that table is worth

`d3_d4_start_and_limit.py`, results in `results/d3_d4.out`: the same chance if the model's numbers were those of the flexible fit of section 1, one draw in every cell-month that had deaths.

| kind | T: `m`, `log s` | T: `tau`, `s` | T: `tau`, `c` | T: `tau`, one `s` | P: `m`, `s` |
|---|---|---|---|---|---|
| state-based | 3e-9 | 1e-6 | 7e-6 | 2e-6 | 2e-11 |
| non-state | 2e-3 | 1.5e-2 | 5e-2 | 2e-4 | 3e-6 |
| one-sided | 2e-5 | 5e-5 | 8e-5 | 8e-7 | 2e-5 |

The review showed that the Body T columns are set by the shape each curve takes near `x = 0`, not by the data of the quiet cells: the state-based curve holds `s = 3.1` there, 30 units of loss worse than the quiet cells' own best, and the two `tau` fits of non-state hold 6.2 and 9.5, which are 12 and 21 units worse. Draft 1 read "0.2 to 5% per forecast" for non-state from this table; that range is withdrawn in favour of the table above.

For a single cell that is open in every month of every trajectory (576 draws), state-based, the chance that this cell alone stops the forecast:

| median size | s = 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|
| 100 | 4e-15 | 5e-8 | 9e-5 | 6e-3 |
| 1,000 | 8e-10 | 5e-5 | 8e-3 | 0.13 |
| 10,000 | 1e-5 | 0.012 | 0.26 | 0.84 |

### What none of these numbers hold

Every chance above takes recorded months as the model's input. In a forecast the model's own draws are its input from month 2 on. The reviewer ran a toy of that (`review/t7.py`, `review/t8.py`; not repeated by the session): one cell fed its own draws through the fitted state-based curve from `x = 6.5`, the curve continued in a straight line above its last knot. After 36 months the median `x` was 9.1, and 31% of the paths had crossed the size limit, against a chance of 1e-14 with fixed inputs. A fitted curve is not our network, so the 31% is not a forecast of anything. It shows that the chances above are a floor, not an estimate.

- *To solve in the implementation:* before a pod forecast is paid, the chance is computed from the trained model's own numbers at the first forecast month (gate probability and the two numbers per cell), and the largest drawn value as a multiple of the largest training value is read from a full 36-month forecast of the 30-lesson model (story B5). The package already logs that multiple for every forecast.
- A stop is a result, not a failed run.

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
- "`m, s` below 0.9 of the truth at 5,000 steps": wrong on the easy truth (0.92 to 0.98), right on the hard truth (0.70 to 0.76).
- "Under the death-cell denominator the 10 largest cells carry less than half the share of weight": wrong; the share falls by a sixth. "Their level moves by more than 10%": right, by far more.
- "Option 3 more than 20% off in the 10 largest cells": right.

## 8. What the independent review changed in draft 1

One reviewer, who did not write the page, was asked to find what is wrong or unsupported. Scripts as run: `review/`. Confirmed by the reviewer: the formulas of `lognormal_np.py` against 60-digit sums (relative error at most 1e-6, also at `m = -210, s = 14.45`), the solve's gradient, every branch of the output maps, the arithmetic of the chances, the rounding directions, and that every number of draft 1 matched its result file. Changed:

1. **The chances of a stop** (section 4). Draft 1's Body T numbers came from the shape of a curve, not from the quiet cells. The session repeated the reviewer's fit of the quiet cells alone and it stands; section 4 is rewritten around it.
2. **"Express the same distributions"** (section 1). True by the math, not tested by Simulation A, whose curve families differ between knots. The sentence that the quiet groups are "not pinned down because of the tie" is removed; the quiet cells' own fit replaces it.
3. **The speed of gradient descent** (section 1). Draft 1 concluded "no measured difference" from one truth. On the truth where `m` and `s` are tied strongly, `tau, s` is ahead. The session repeated the run with 3 seeds and 20,000 steps; the recommendation changed from `m, s` to `tau, s`.
4. **The denominator** (section 2). "Worse in five of six rows" holds for expected deaths and reverses for cell-months of 1,000 or more. The decision now rests on the math.
5. **Feeding draws back** (section 4) was left out entirely.
6. **Smaller:** the statement that `m > 0` forbids one-death cells is false for Body T; the solve returned NaN at `tau/s = 0.0001`; two single numbers in the table of Simulation A needed their context.

Not checked by anyone: the page's reading of ADR-082's limit against the code (the decision record is not on this branch; the limit and factor are taken from the release notes of 0.1.19 and the forecast log of story #788).

## 9. Files

`cells.py` (the table of cell-months with deaths), `lognormal_np.py` (the two bodies in numpy), `d1_outputs_on_recorded_data.py`, `d1_descent.py`, `d2_denominator.py`, `d3_d4_start_and_limit.py`, `d4b_quiet_cells_alone.py`, `d5_fed_back_value.py`, `results/`, and `review/` (the reviewer's scripts, kept as run). The first argument of every script is the cache file `cells.py` writes; it is not in the repository. Input data: the pull of 2026-12-13 named in `cells.py`.

The fits of section 1 and the first descent run were made before the repair of the solve for small `tau/s`. `d3_d4_start_and_limit.py`, which evaluates every fitted curve again, gives identical output after the repair.
