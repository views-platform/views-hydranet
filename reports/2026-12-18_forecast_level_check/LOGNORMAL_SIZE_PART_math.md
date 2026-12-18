# The lognormal size part: math and pseudocode (draft 2, 2026-12-18, after three independent reviews)

**Status:** draft 2. Draft 1 was checked by three independent reviewers (probability; numerical implementation; training and month-by-month forecasting). Their corrections are worked in below and listed in section 10. Nothing here is built. No design decision is taken by this page; open decisions are in section 8.

**What it is for.** In the largest cells the count part of the model returns about a tenth of the recorded deaths (views-hydranet issue #722). Simon allowed a lognormal test arm. This page states it precisely enough to be built and tested.

**Ground rules (Simon's).** The gate is not changed. What is fed back each month is a sample from the distribution. No bounding or clamping as a fix. No teacher forcing. One distribution for all three kinds of violence. Results per step (1, 6, 12, 18, 24, 36) and per kind of violence, never pooled. Each kind of lognormal is its own `body` value with no other new setting. Built to production standard. Continuous forecast values are acceptable.

**Labels used for every weakness:** *stops the arm* (only with a measured failure of a proper implementation that the implementation cannot avoid), *to solve in the implementation*, *to watch in evaluation*. Nothing on this page is in the first group.

## 1. Setting

For one cell, one month and one kind of violence, `y` is the recorded number of deaths, a whole number `>= 0`. The network already outputs a gate probability `p = P(y >= 1)`. The size part adds a distribution for "how many, given at least one".

Notation: `Z` is lognormal, `ln Z ~ Normal(m, s^2)`. `Phi`, `phi`: standard normal distribution function and density. `u(x) = (ln x - m)/s`. `S(x) = P(Z >= x) = 1 - Phi(u(x))`. `lambda(a) = phi(a)/Phi(a)`.

## 2. The two bodies

Both are a lognormal `Z` that produces a continuous value. They differ in where the lognormal starts. In both, a recorded whole number is treated as an interval of `Z`, not as a point (section 3 says why).

**Body P, "plain".** `Z` is an ordinary lognormal on all positive numbers. A recorded count `y` means `y - 1 < Z <= y`, so `y = 1` stands for every `Z` up to 1.

    P(y = k) = S(k-1) - S(k),  k >= 1,  S(0) = 1        P(y >= k) = S(k-1)        P(y = 1) = Phi(-m/s)

- Continuous draw: `z = exp(m + s*e)`, `e ~ Normal(0,1)`. It can fall between 0 and 1. Whole-number draw: `z` rounded up.
- Mean of `z`: `exp(m + s^2/2)`. Mean of the whole-number draw lies between that and that plus 1.
- (This is "Form B" of draft 1. Reviewer 1 showed it is the plain lognormal rounded up.)

**Body T, "cut at 1".** `Z` is a lognormal kept only above 1. A recorded count `y` means `y <= Z < y + 1`.

    P(y = k) = [S(k) - S(k+1)] / S(1),  k >= 1,  S(1) = Phi(m/s)        P(y >= k) = S(k)/S(1)

- Continuous draw: `z >= 1` (sampler in section 5). Whole-number draw: `z` rounded down.
- Mean of `z`: `exp(m + s^2/2) * Phi(m/s + s) / Phi(m/s)`. Mean of the whole-number draw is lower by 0.44 to 0.46 at the fitted numbers.
- (This is "Form A" of draft 1.)

All formulas in this section were derived again by reviewer 1 and confirmed to 37 digits; both samplers were confirmed on 10 million draws per parameter set by reviewer 2.

## 3. Loss

The size loss is the negative log-likelihood of the interval that holds the recorded count, on cell-months with `y >= 1` only.

**Why intervals, not points.** Measured by reviewers 1 and 2: with a point likelihood (the density at `ln y`) on whole-number data,
- the plain lognormal recovers 0.31 to 0.74 of the true mean and 0.0004 to 0.12 of the true count above 1,000, even on data drawn from a lognormal and rounded; and a cell whose value is always 1 can drive the spread to 0 and the loss to minus infinity;
- the lognormal cut at 1 has no finite best fit at all on our recorded data (the numbers run away).
With intervals both have a finite best fit, and the loss is never below 0. Label: *to solve in the implementation*; solved by this choice.

**Exact gradients** (reviewer 1; autograd agrees to 6 digits), Body T:

    d(-log P)/dm = lambda(m/s)/s - [phi(u_y) - phi(u_{y+1})] / (s*[S(y) - S(y+1)])
    d(-log P)/ds = -(m/s^2)*lambda(m/s) - [u_y*phi(u_y) - u_{y+1}*phi(u_{y+1})] / (s*[S(y) - S(y+1)])

For `y` above about 10 these are close to `[lambda(m/s) - u]/s` and `(1 - u^2)/s - (m/s^2)*lambda(m/s)` with `u = u(y + 1/2)`: the pull on the centre is the error in log deaths divided by `s^2`. Draft 1 gave these limits without saying they are 20 to 65% off at `y = 1, 2`, where 55 to 68% of the data sit. Body P has the same form without the `lambda` term for `y >= 2`, and its own term at `y = 1`: `d/dm = +lambda(-m/s)/s`.

For comparison, the NB in use today: `d(-log NB)/d(log mu) = -(y - mu)*theta/(theta + mu)` (confirmed). It goes to zero for every cell when `theta` goes to zero. Whether that explains the low level in large cells is a guess and is not tested.

**Stable evaluation** (reviewer 2; tested against 80-digit references). The form in draft 1, `L(a) + log1p(-exp(L(b) - L(a)))`, is not usable: it gives NaN gradients on the first batch, minus infinity for counts far below the centre, and wrong gradients far in the tail (the derivative of `torch.special.log_ndtr` is wrong there). The stable form:

    log_sf(u):            u > 1 :  -u^2/2 + log(erfcx(u/sqrt2)/2)          else: log_ndtr(-u)
    log_interval(ua, h):  log[Phi(ua + h) - Phi(ua)],  h = log1p(1/y)/s > 0
        lo = ua if ua + h/2 >= 0 else -(ua + h);   c = lo + h/2            # always take the side with the small tail
        h*max(1,c) < 0.1 :  -c^2/2 - log(sqrt(2 pi)) + log(h) + log1p(h^2*[(c^2-1)/24 + h^2*((c^4-6c^2+3)/1920 + h^2*(c^6-15c^4+45c^2-15)/322560)])
        lo >= 1          :  -lo^2/2 + log(erfcx(lo/sqrt2)/2) + log(-expm1(-h*c + log(erfcx((lo+h)/sqrt2)/erfcx(lo/sqrt2))))
        else             :  log_sf(lo) + log(-expm1(log_sf(lo+h) - log_sf(lo)))

Measured: float64, 0 non-finite values and 0 wrong gradients on 4,000 random and 48 extreme cases; worst error 1.7e-10. The formula is evaluated only on the cells with `y >= 1` (indexed first), in float64. Cost for a full 360 x 720 x 3 grid: 9 ms.

**Denominator and balance** (reviewer 3). The loss is formed per month and per kind of violence. Written as one likelihood of gate and size, the size term is the sum over cell-months with deaths divided by the number of ALL cells. Dividing by the number of cell-months with deaths instead gives a lone event the weight of a whole month with many events. Both are zero, with zero gradient, in a month without deaths. The package's balancer, when frozen, weights the size loss 0.5 and the gate loss 1.0. These are the session's to settle with a simulation and to report; they are not exposed in the config.

## 4. Which two numbers the network outputs

*To solve in the implementation.* For Body T the data pin down one quantity well and one poorly (reviewer 1):

- well determined: `tau = E[ln Z | Z >= 1] = m + s*lambda(m/s)`, the typical log size of an event (relative standard error 0.2 to 0.5% pooled);
- poorly determined: the curvature `c = 1/s^2`, how fast the tail thins (2 to 10%). The mean depends on it, and goes to infinity as `c` goes to 0.
- `m` and `s` themselves are almost perfectly tied together (correlation -0.98 to -0.999), and gradient descent is slow along that tie: after 5,000 steps the implied mean was 0.77 of the truth; after 50,000 it was right (reviewer 2).

Options, with formulas in reviewer 1's report:
1. Output `(tau, c)` or `(tau, s)`. Both numbers are positive, so both get softplus, which is what ADR-079 Rule 1 requires. Their estimates are uncorrelated (+0.02 to +0.03).
2. Output `(alpha, c)` with `alpha = -m/s^2`: closed forms both ways, and `c -> 0` is exactly a power law.
3. Output `tau` per cell and learn `c` as one number per kind of violence. Then per-cell noise cannot reach the mean through `c`.

For Body P, `m` and `s` are weakly tied (-0.24 to -0.36) and the likelihood is concave. `m` can be negative; the positive number `exp(m)` (the median of `Z`) can be output through softplus instead, which keeps Rule 1.

*To watch in evaluation.* Maximum likelihood for any lognormal matches the level of log deaths, not the level of deaths. Nothing in the loss forces totals to be right. The level by cell group is checked at every step. (The NB's loss does force the pooled total, and the NB models are at a tenth in the largest cells, so this property does not decide the outcome.)

## 5. Drawing a sample

Exact, no rejection loop, no bound on the result. Computed in float64 inside the family (float32 cannot reach the far tail: its normal draws never exceed 5.77 standard deviations) and returned in the caller's number type.

    Body P:   e = randn(float64);   z = exp(m + s*e)
    Body T:   U uniform on the OPEN interval (0,1): (floor(rand * 2^52) + 0.5) * 2^-52
              E = -log1p(-U);   u1 = -m/s;   lam = sqrt(2/pi) / erfcx(u1/sqrt2)
              d = (E/lam) * (1 - E*(lam - u1)/(2*lam))                 if E*(lam - u1) < 1e-5*lam
                  Q(log_sf(u1) - E) - u1                               else, u1 <= 30
                  4 Newton steps on d*(u1 + d/2) + log(R(u1)/R(u1+d)) = E        else;  R(u) = erfcx(u/sqrt2)
              z = exp(s*d)                                              # >= 1 by construction
              Q(logp) = -ndtri(exp(logp)) if logp < -ln 2 else ndtri(-expm1(logp))

`d >= 0` is the distance above the cut, so `z >= 1` is a property of the formula. Measured (reviewer 2): 50 million chosen uniform values times 11 parameter sets, 0 draws below 1, 0 non-finite. The sampler of draft 1 returned an infinite value once in about 20 million draws in float32 (an exact zero from the uniform generator); in the package that becomes a NaN in every cell and stops the run. Label: *to solve in the implementation*; solved.

*To watch in evaluation.* The mean of draws does not converge for a heavy tail: at the pooled one-sided numbers a 1% standard error needs about 4e10 draws (reviewer 2). Levels are therefore judged from the distribution's own mean and from counts above thresholds, not from the mean of the delivered draws.

## 6. Pseudocode (corrected; run as a prototype class by reviewer 2)

    class <Lognormal family>(DistributionFamily):              # contract: views_hydranet/distributions/base.py
        n_params = 2                                             # per cell and kind of violence
        activate(raw):        require raw.shape[-1] == 2;  return ONE tensor [..., 2] of the two positive numbers
        log_prob(params, y):  section 2 through log_interval;  y whole number >= 1;  float64
        nll(params, target, *, weight=None):
                              y = round(expm1(target.double()));  require y.shape == params.shape[:-1]
                              pos = y >= 1;  p = params[pos].double()     # the formula never sees a zero cell
                              num = sum(-log_prob(p, y[pos]) * weight[pos])
                              return num / den in params.dtype;  a graph-connected 0 when den == 0
        sample(params, k, generator):   section 5;  returns [..., k], count space, continuous
        mean(params):         exact: first 100 terms plus integral remainder with its two correction terms
        prob_positive(params): ones                                # the gate owns "whether"
        initial_raw_bias(priors): the starting values of the two numbers, from data-derived priors

Corrections to draft 1 in this block: the masked `where` did not keep zero cells out of the gradient (NaN); `activate` must return one tensor; `nll` must honour `weight`; `initial_raw_bias` was missing (the class could not be created, and the network calls it); `mean()` is called by the package at every forecast step, so it must be finite and cheap; the remainder of the mean needs two correction terms.

Not in the family, and needed before a body can be selected: an entry in `DISTRIBUTION_REGISTRY` and `FAMILY_N_PARAMS`, in `_LIVE_DISTRIBUTIONS`, and a row in `BODY_NAMES` (ADR-081: a row is the owner's decision; each row declares that its output estimates the target, so the size limit of ADR-082 applies).

## 7. What the package does today in the forecast (read in the code by reviewer 3; the first two points checked by the session)

1. **What is fed back and what is delivered are different draws.** Inside the forecast one draw per cell is composed with the gate and fed back as `log1p` (`HydraNetInference._sample_feedback`). The forecast returns only the per-month numbers of the distribution; afterwards `to_cube_samples` draws new values from them, with other random generators, and those are delivered. So one delivered draw is not one connected 36-month path, and the size limit of ADR-082 sees delivered values only. This holds for the NB bodies too. Whether it should change is Simon's decision (section 8).
2. **A negative fed-back value is silently set to zero**: `torch.log1p(draws.clamp(min=0.0))`, also in the training-time twin. It cannot act on a count or on a lognormal draw. Proposal: replace it by a check that stops the run.
3. The optional cap on fed-back values, `feedback_clamp_log1p`, is off by default. With a lognormal body the config should refuse it.
4. The network is called one month at a time with a recurrent state; a fed-back value is the next month's input and persists only through that state. Every model in use freezes the cell state during the forecast (`freeze_recurrent: 'cell'`).
5. Training inputs are recorded months. The forecast runs 36 months on the model's own samples. In open cells (gate above the threshold) a positive value is fed back every month; recorded histories mix months with and without deaths.
6. Nothing on the feedback or delivery path assumes whole numbers.

## 8. Open decisions (Simon's)

1. Which two bodies. Proposed: Body P and Body T.
2. Whether a delivered draw should be the connected path that was fed back (section 7, point 1).
3. The names of the new `body` values.
4. The arms of the experiment.

## 9. What the reviews measured about the 36 months (reviewer 3, made-up data, no space, a small model)

- A sample fed back does not make the level explode: the 10 largest cells stayed at 0.98 to 1.15 of the true level through step 36 when the model's memory was long.
- The mean fed back grows in every run (2.4 to 35 times at step 36). Reason: `log1p` of a mean exceeds the mean of `log1p` by about `s^2/2` each step.
- The kind of lognormal, and continuous against whole-number feedback, made no material difference in the rollout.
- *To watch in evaluation:* the result depended on how long the model remembers a cell's level. With short memory the 10 largest cells fell to 0.51 to 0.63 by step 36 and smaller open cells grew. Whether the real network behaves like the long or the short case is unknown. Three checks on a trained network need no training: scale the input history and read the change in the centre; fill the gaps in an open cell's history and read the change; the level by cell group per step.
- The size limit never fired. Its chance per draw depends on the spread in single open cells: for a cell with median 1,000 against a largest training value of 30,000, about 3e-12 at `s = 1.5`, 1e-7 at `s = 2`, 3e-4 at `s = 3`.

## 10. What the reviews corrected in draft 1

Formulas of the two forms, their means, the samplers as probability statements, the NB gradient, and every number in the table of fits: confirmed. Corrected: the limit gradients (stated range of validity; `u` at `y + 1/2`); "no special term" for the second form (it has one at `y = 1`); the example of two equivalent parameter pairs (wrong pair; the tie is the curve of constant `tau`); the loss formula (unstable, replaced); the masked loss (NaN, replaced); the sampler (infinite draw, replaced); the mean's remainder (two terms added); the pseudocode against the package contract (four gaps); the forecast pseudocode (fed-back and delivered draws are not the same object); the chance of hitting the size limit (right for pooled numbers, far larger for a single wide cell).

## 11. Recorded data, pooled (fitted and checked on the same data; reviewer 1 reproduced all of it)

Cell-months with at least `t` deaths, and mean deaths per cell-month with deaths:

| | t = 100 | 1,000 | 10,000 | mean |
|---|---|---|---|---|
| state-based, recorded | 3,729 | 269 | 12 | 21.3 |
| Body T | 3,839 | 283 | 11.3 | 22.3 |
| Body P | 3,400 | 117 | 1.1 | 16.3 |
| non-state, recorded | 619 | 11 | 0 | 10.4 |
| Body T | 730 | 34.8 | 0.8 | 13.0 |
| Body P | 643 | 13.9 | 0.1 | 11.0 |
| one-sided, recorded | 641 | 66 | 11 | 29.5 |
| Body T | 711 | 65.8 | 4.9 | 17.6 |
| Body P | 510 | 11.1 | 0.1 | 8.6 |

On months 457 to 562 with centre and spread as straight lines in the cell's 12-month level (a quick test, not a network), expected over recorded deaths, whole period: Body T 1.24 / 2.09 / 32.9; Body P 0.75 / 1.74 / 0.82 (state-based / non-state / one-sided). *To solve in the implementation:* Body T's total (section 4). *To watch in evaluation:* Body P's far tail.

A third kind named by reviewer 1, the lognormal rounded to the nearest whole number and cut at 1/2, sits between the two in every respect. Not proposed for the first build.

## 12. Sources

Scripts of the session: `lognormal_tail_fit.py`, `lognormal_by_cell_group.py` in this folder. Reviewers' scripts and outputs (session scratch folders, not in the repository): `review_math/`, `review_numerics/`, `review_rollout/`.
