# ADR-082: A forecast far outside what the training data supports is refused

**Status:** Accepted. Implemented (views-hydranet issues #707, #710 and #711); amended 2026-12-19, see below.
**Date:** 2026-12-14 · accepted 2026-12-14
**Deciders:** Simon Polichinel von der Maase
**Tracking:** views-hydranet issues #707, #710 and #711; views-models issue #810

---

## Amendment 2026-12-19 (story #787) — a distribution body's draws are checked before they are fed back

A distribution body feeds back what it draws. Until 2026-12-19 the rule looked at a forecast only
after all passes of an origin were finished, so a draw above the limit had already been fed back
for the rest of its 36 months.

The rule is now also applied to every drawn value of a distribution body before that value is fed
back (`refuse_draw_beyond` in `utils/training_support.py`). The run stops at the first value above
the limit, and the message names the origin, the pass, the trajectory, the month, the target, the
grid row and column, the value and the limit. The limit itself is unchanged. The checks by the
orchestrator after each origin stay, for every body that estimates its target.

For this the forecast object must be given the largest training values, and it cannot be built for
a distribution body without them.

## Summary (read this first)

A HydraNet model that diverges can produce values that are finite but absurd. Since pull request
#709 a forecast with an infinite or NaN value is refused. A forecast with a value of 7.6e37 is not.

This ADR adds one more refusal, and no bound:

> A forecast is refused when any value is larger than a **factor** times the **largest value of
> that target in the model's training data**.

- The rule does not depend on what the target is. It works for counts, and for any other
  non-negative quantity HydraNet may forecast later.
- The form of the rule (a multiple of the training maximum) has a precedent in the literature.
- The size of the factor can be derived. A published result gives the chance that a correct
  forecast would be refused, as a function of the factor and of how heavy the target's tail is.
- Our own history sets a lower limit for the factor: in April 1994 the real data exceeded
  everything before it by a factor of 90.

The factor is decided: 1000, with each target compared with its own training maximum. The maximum is
computed when the forecast is made, every draw is compared, the factor is a required configuration field with no default, and
ranking bodies are not covered. No decision is open (section 6).

---

## 1. Context

**What happened.** On 2026-12-13 a model trained for 30 lessons instead of 300 produced a
forecast with 32 infinite values. The run reported success. Pull request #709 closed that: a
forecast is now refused if any value is NaN or infinite after the inversion to the target's own
units, and in point mode again after the collapse over draws.

**The gap that is left.** The same forecast held finite values up to 7.6e37 deaths in one grid
cell in one month. A forecast with such values and no infinite ones would still be delivered.

**Why not a physical limit.** "More deaths than people on Earth" would catch it, but only for
counts of deaths. HydraNet may forecast scores, indices or other quantities. The owner's
proposal (2026-12-14) is to use the training data itself as the reference.

**Why not a bound.** A model that produces such values is broken. Clamping or replacing the
values hides that. ADR-003 (fail loud, no silent correction) already rules it out, and so does
the argument of Maraun (2016): post-processing cannot repair a model that does not represent the
process.

---

## 2. Decision

1. **Reference value.** For each regression target, the largest value of that target in the
   months the model was trained on, in the target's own units (before any transform). It is
   computed when the forecast is made, from the data of that run, over the months the model
   records as its training months (owner, 2026-12-14). It is not saved with the model, so no
   existing model has to be trained again.
2. **Rule.** After the inversion to the target's own units, every forecast value of that target
   is compared with `factor × reference value`. Every draw is compared, and in point mode the
   collapsed value as well (owner, 2026-12-14). These are the values the finite check of #709
   already looks at. If any value is larger, the run stops with a
   `RuntimeError` that names the target, the value, the reference value and the factor. No frame
   is produced for that origin.
3. **Nothing is changed.** No value is clamped, replaced or dropped.
4. **The factor is 1000** (owner, 2026-12-14). It is one number for all targets. Each target is
   compared with its own training maximum, so each target has its own limit.
   **The number is not written in this repository.** It is read from a required configuration
   field with no default (owner, 2026-12-14). A model whose body estimates its target and whose
   configuration does not state the field is refused when the configuration is built, and the
   error names the field. The field is `max_forecast_to_training_ratio`.
5. **Ranking bodies are not covered** (owner, 2026-12-14). The rule applies only to a body whose
   output estimates the target (`output_estimates_target`, ADR-081). A ranking body's scores are
   not on the target's scale, so there is no training value to compare them with. The ranking
   models are experiments and are not finished, so no rule is made for them now.
   - The finite check of #709 still runs for a ranking body.
   - A run with a ranking body says in its log that this rule was not applied, and why.
   - Before a ranking model is used for anything delivered or reported, a rule for its scores
     is decided and this ADR is amended (section 9). Tracked in issue #711.
6. **Non-negative targets only.** A multiple of a maximum means something only for a quantity
   that cannot be negative. Today no forecast value can be negative: every body ends in a
   softplus (the only implemented activation), and each inverse transform maps a non-negative
   number to a non-negative number. If HydraNet is ever given a target or a body that can be
   negative, **this ADR is amended before that is built** (section 9). Until then, a run whose
   training data holds a negative value of a target, or whose training maximum is zero, stops
   with an error, so the case cannot arise unnoticed.

Pseudocode, at the place where the finite check of #709 runs:

```
for each regression target j of a body that estimates its target:
    reference_j = max of target j over model.train_months  # own units, from this run's data
    limit_j     = factor * reference_j
    if any forecast value of target j > limit_j:
        log the error and raise RuntimeError               # ADR-008
```

---

## 3. Why a multiple of the training maximum

| What the source says | Source | Where in the source |
|--------------------------------------------------------|------------------------|--------------------|
| A prediction counts as extrapolation when its leverage exceeds `k × the maximum over the training data`; "a typical value of k is 1". Defined on the model's inputs. | Ash, Lancaster and Gotwalt (2022) | Section 2.1 |
| The limit of where a spatial model can be trusted is a threshold taken from the training data itself (the 0.95 quantile of a dissimilarity index). Defined on the inputs. | Meyer and Pebesma (2021) | Abstract and methods of the preprint |
| There is "no clear and universal definition or metric" for where a regression model applies. | Khurshid, Loganathan and Duvinage (2024) | Abstract |
| A two-layer ReLU network is proven to become linear away from its training data, and ReLU networks are shown in experiments not to follow most nonlinear targets there. | Xu et al. (2021) | Theorem 1; Figure 4 |
| Expectations about the data should be written as a schema, built from statistics of the training data, and checked automatically. | Breck et al. (2017) | Test "Data 1" |

**What the sources do not give.** Every one of them applies its limit to a model's inputs. None
applies a training-derived limit to a model's outputs. Applying it to outputs is this ADR's own
step. It is justified by what the limit is for: an output thousands of times larger than
anything the model was trained to produce is not a prediction the training supports.

---

## 4. How large the factor must be

**The risk of a small factor.** Our targets are heavy-tailed. A real future month can exceed
everything in the training data. A factor that is too small would refuse a correct forecast.

**The published result.** Gouet, López and Sanz (2012) study exactly this event and call it a
*geometric record*: an observation more than `k` times the largest of all earlier ones. For
independent observations with a Pareto tail `P(X > x) = x^(-α)`:

- the chance that observation `n+1` is a geometric record is exactly `k^(-α) / (n+1)`
  (their section 2.5);
- the number of geometric records among the first `n` observations grows as `k^(-α) · log n`
  (their section 2.3.1, equation 1);
- for exponential or lighter tails, and for any bounded quantity, only finitely many geometric
  records ever occur (their section 2.3.4 and Theorem A.1).

Wergen (2013, section 4.3, equation 68) reports the same rate in a review of record statistics.

With tail shape `ξ = 1/α`, the chance that a truthful forecast of `m` months, after `n` training
months, contains a value above the limit is about

```
k^(-1/ξ) × ln(1 + m/n)
```

**Worked for our setting** (`n` = 443 training months, `m` = 36 forecast months; ξ over the
range measured in section 5):

| Tail shape ξ | factor 10 | factor 100 | factor 1000 |
|---|---|---|---|
| 0.65 | 0.23% | 0.0065% | 0.0002% |
| 1.0 | 0.78% | 0.078% | 0.0078% |
| 1.2 | 1.15% | 0.17% | 0.025% |

Each number is the chance that a correct forecast would be refused. They are calculated from the
formula, not measured.

**For a target without a heavy tail** the same factor refuses a correct forecast even more
rarely, never more often. That is what makes one rule usable for other kinds of target.

**What the result assumes and our data does not satisfy.** Independent observations from one
continuous distribution. Our cell-months are dependent in time and space, more than 99.5% of them
are zero, and the process is not stationary. The formula is a guide to the order of magnitude. The
history in section 5 is the check that does not need these assumptions.

---

## 5. What our own data shows

Measured on 2026-12-14. Population: cell-months of the global grid (64,818 cells), months
121 to 563, raw counts, one target at a time.

| | state-based (`sb`) | non-state (`ns`) | one-sided (`os`) |
|---|---|---|---|
| Largest value, months 121–456 (calibration training) | 24,979 | 1,653 | 212,551 |
| Largest value, months 121–563 (forecasting training) | 39,105 | 1,653 | 212,551 |
| Tail shape ξ, Hill estimate over the top 100 to 3,000 values | 0.65 to 0.93 | 0.51 to 0.75 | 0.95 to 1.20 |
| Largest jump, after the first 12 months | 1.65 (month 234) | 1.43 (month 151) | **89.8 (month 172)** |
| Largest jump after the first 120 months | 1.57 (month 512) | none | none |

A *jump* is the largest value of a month divided by the largest value of all earlier months.

- **Month 172 is April 1994.** The largest one-sided value that month was 89.8 times the largest
  in the 51 months before it. A model trained to March 1994 that forecast April 1994 correctly
  would have been refused by a factor of 10, and passed by a factor of 100 with little room.
- Month 512 is August 2022 (state-based, 1.57). Month 234 is June 1999 (state-based, 1.65).

**Healthy and broken models, same measure** (largest delivered value divided by the largest
training value of that target):

| Model | Largest ratio |
|---------------------------------------------------------------------------|-------------------------|
| Five models trained for 300 lessons (four sampling models, one count model), 13 calibration origins each | at most 0.076 |
| The 30-lesson forecast of 2026-12-13 | at least 10^32 |

So in the runs we have, any factor between 1 and 10^30 separates healthy from broken. The factor
does not need tuning for that. It needs to be large enough not to refuse the truth, and April
1994 says that means well above 10.

Not measured: individual draws. The delivered files hold one value per cell-month.

---

## 6. Decisions taken

All by the owner on 2026-12-14. No decision is open.

| Decision | Taken | Where in this ADR |
|------------------------------|--------------------------------------------------|----------------|
| The factor | 1000, one number for all targets, each target against its own training maximum. April 1994 leaves a factor of 100 a margin of only 1.1. | Section 2, point 4 |
| Where the training maximum comes from | Computed when the forecast is made, over the months the model records as its training months. No model has to be trained again. | Section 2, point 1 |
| Which values are compared | Every draw, and the collapsed value in point mode. | Section 2, point 2 |
| Where the factor is written | A required configuration field with no default. | Section 2, point 4 |
| Ranking bodies | Not covered. Tracked in issue #711. | Section 2, point 5 |
| Negative targets | Not possible today. The ADR is amended if that changes. | Section 2, point 6; section 9 |

---

## 7. Consequences

**Benefits**

- A diverging model is refused even when no value is infinite.
- The rule needs no knowledge of what the target means.
- The factor has a derivation and a historical check, not only a judgement.

**Costs**

- Every HydraNet model in views-models whose body estimates its target must state the factor in
  its configuration: 32 of the 37 model configurations on views-models `development` on
  2026-12-14 (the other 5 are ranking models). The pod scripts install the newest 0.1.x release
  by themselves, so the order matters: the configurations first, the release with this rule
  after. A configuration can carry the field before the release without effect, because
  unknown configuration keys are accepted unless they are one edit away from a known field.
  Tracked in views-models and in this repository (see References).

- One more place where a run can stop. A correct forecast of an event far beyond anything in
  the training data would be refused. With the factor of 1000 the formula puts that below 0.03%
  per forecast for our heaviest tail.
- The rule rests on the training maximum, which is a single observation. One wrong value in the
  input data would raise the limit and weaken the rule. It would not cause a false refusal.
- A model that is wrong by less than the factor is not caught. This rule finds divergence, not
  bad forecasts.

---

## 8. Validation

- **Green.** A forecast whose largest value is just below the limit is delivered unchanged.
- **Beige.** A forecast with one value just above the limit is refused: at any time step, cell,
  target, draw and origin, on the batch and the streaming path, in point mode with a mean and
  with a median. Training data with a negative value of a target, or a training maximum of zero, stops
  the run.
- **Red.** An independent reviewer plants bugs in the check, as was done for #709.
- **Draws, before the rule is switched on.** Not measured so far: whether a healthy sampling
  model ever makes a single draw above the limit. The saved files hold one value per cell-month.
  This is measured on the first pod run with the rule, with the rule reporting and not
  refusing, and the rule is switched on only if no healthy draw exceeds the limit.
- **History.** The check is run on the real history: a forecast equal to the truth of each
  month, with the reference taken from the months before it, must pass for every month after
  the first 120 with the chosen factor.

---

## 9. When this ADR must be amended

This ADR is written for what HydraNet forecasts today. It must be amended, before the change is
built, if any of these becomes true:

- **A target or a body that can be negative.** The rule in section 2 has no meaning there. An
  additive form exists in the literature: a value counts when it exceeds the previous maximum by
  a fixed amount instead of a fixed multiple (Wergen 2013, section 4.2). It needs a scale, which
  this ADR does not define.
- **A ranking model is to be used for anything delivered or reported.** Ranking bodies are
  outside this ADR (section 2, point 5; issue #711). A rule for their scores comes first.
- **An activation other than softplus is implemented.** The statement that no forecast value can
  be negative rests on it.

---

## 10. What this ADR does not claim

- That any source applies such a limit to model outputs. None found does.
- That the formula in section 4 holds for our data. Its assumptions are not met.
- That the rule finds a model that is merely poor.
- Anything about a run with the rule in place. None exists.

---

## References

- Ash, J., Lancaster, L. and Gotwalt, C. (2022). A method for controlling extrapolation when
  visualizing and optimizing the prediction profiles of statistical and machine learning models.
  arXiv:2201.05236.
- Breck, E. et al. (2017). The ML Test Score.
- Cirillo, P. and Taleb, N. N. (2016). On the statistical properties and tail risk of violent
  conflicts. Physica A 452, 29–45. (Tail shape of about 1.5 for whole
  wars; not used in the tables above, which use our own cell-month data.)
- Eliazar, I. (2005). On geometric record times. Physica A 348, 181–198.
- Gouet, R., López, F. J. and Sanz, G. (2012). On geometric records: rate of appearance and
  magnitude. J. Stat. Mech. P01005.
- Khurshid, S., Loganathan, B. K. and Duvinage, M. (2024). Comparative evaluation of
  applicability domain definition methods for regression models. arXiv:2411.00920.
- Maraun, D. (2016). Bias correcting climate change simulations: a critical review.
- Meyer, H. and Pebesma, E. (2021). Predicting into unknown space? Estimating the area of
  applicability of spatial prediction models. Methods in Ecology and Evolution. Preprint
  arXiv:2005.07939 read; the journal version was not.
- Wergen, G. (2013). Records in stochastic processes: theory and applications. J. Phys. A 46,
  223001.
- Xu, K. et al. (2021). How neural networks extrapolate: from feedforward to graph neural
  networks. ICLR.

In this repository: ADR-003 (fail loud), ADR-008 (how errors are raised), ADR-081 (which bodies
estimate their target), pull request #709 (the finite check), issue #707, issue #711 (ranking bodies are not covered), and issue #710 (the
model configurations must state the factor before the rule is released).

In views-models: [issue #810](https://github.com/views-platform/views-models/issues/810), the
configuration change itself.
