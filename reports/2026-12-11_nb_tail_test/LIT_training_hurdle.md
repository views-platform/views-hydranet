# How to train and use a hurdle (two-part) model in a deep autoregressive network

Date: 2026-12-11. Scope: HOW to train and use the gate + zero-truncated body, not which distribution.
This extends `reports/2026-12-11_nb_tail_test/LITERATURE.md` and does not repeat it.

## Labels used

- **Read (source, place)**: I read the passage in this session.
- **Read in-house (file)**: taken from a views-hydranet report this session. In-house reports are
  themselves secondary; where they cite a paper I did not re-read, I say so.
- **Not in library, from knowledge**: from my training knowledge, not checked against a PDF. DOI or
  arXiv id given; DOIs marked "unverified" may be wrong.
- **Inferred**: my own reasoning. Not a finding of any paper.

## Sources searched

- Library DB `~/dev/library/library_system/index.db` (title, abstract and full-text chunk search).
- `incoming/` (not ingested): `deephud/` (Cannon 2008), `conflict_studies/papers/03_hurdle_prior_art/`
  (Fritz 2024, Bodentien 2024), `incoming/` root (Randahl & Vegelius 2022; GradNorm, RotoGrad,
  LDC-MTL, SIMS, StruMPL, STEM, an MTL survey).
- In-house: `reports/2026-10-13_composition_arm_outcome/OUTCOME.md`,
  `reports/2026-10-15_loss_balance_method_review.md`, `reports/2026-08-24_truncated_nb_dossier/results/VERDICT.md`,
  `reports/2026-10-16_pos_weight_arm_outcome/OUTCOME.md`, `views_hydranet/utils/config_initializer.py`.

---

## 0. What the in-house record already settled (so this report does not redo it)

All **Read in-house**, from the files named:

- **The "35×" was a denominator artefact, not a property of the hurdle.** The truncated-NB body loss
  was averaged over *positive cells only*, the gate over *all cells*. Per step: body 5.19 per
  positive cell vs gate 0.074 per cell; positive fraction in the sampled 32×32 windows median 0.0045
  (`2026-10-13_composition_arm_outcome/OUTCOME.md`, table near line 225 and "290× was the wrong number").
- **Dividing the body term by the number of cells (option "A") is the unbiased estimate of the
  hurdle log score's body term**; dividing by the per-step positive count is a ratio estimator that is
  biased and high-variance (for `ns`, 61% of windows average under one positive)
  (`2026-10-15_loss_balance_method_review.md` §2.4). That option now exists in code as
  `body_nll_denominator` (`config_initializer.py:152`).
- **Kendall's 1/2 on the body has no derivation for an NB NLL**; `is_regression=False` plus the
  all-cell denominator gives exactly the joint hurdle NLL (method review §1.2).
- **Only ~11.3% of parameters are shared** (encoder, bottleneck, ConvLSTM core, BatchNorm); body and
  gate have separate ~400k-parameter decoders. Under AdamW a constant weight on a loss has no effect
  on parameters only that loss touches (method review §2.1, numerically verified there).
- **The trunk gradient-conflict test (gradient norms and cosine on the shared 11%) was proposed and
  never run.** Checked: `command grep -rln` for "gradient conflict / PCGrad / cosine.*shared" in
  `reports/` returns only the review and its prereg.
- **The gate's logits are compressed** (over-states small risks, under-states large ones);
  `pos_weight` shifts only the intercept and cannot fix this (`2026-10-16_pos_weight_arm_outcome/OUTCOME.md` §0).
- **The training loop is teacher-forced**: config comment "The main training loop stays
  teacher-forced either way" (`config_initializer.py`, pushforward block, around line 390). Rollout at
  inference feeds back a sample (`rollout_feedback`, ADR-070). ⚠️ I flag this because Simon has
  ruled out teacher forcing; I do not know whether that ruling covers the training loop or only
  measurements.

---

## 1. Joint likelihood vs separate parts; shared vs separate trunks; stop-gradient

### 1.1 What the factorisation does and does not license

- **Read (Mullahy 1986, §2 around eq 16, library chunk 4–5):** the Poisson-hurdle log-likelihood is
  `Λ = Λ₁(β₁) + Λ₂(β₂)`, "a loglikelihood function for the binary (zero/positive) outcome and … a
  truncated-Poisson model. Thus, the ML estimates of β₁ and β₂ can be obtained by separate
  maximization." **And (same paper, testing section):** when β₁ = β₂ the full log-likelihood is
  *more efficient* than either component alone (appendix A), and the Hessian is no longer
  block-diagonal.
- **Inferred:** in a network with a shared trunk, β₁ and β₂ are *not* disjoint. Then:
  - Separate maximisation is no longer equal to the joint MLE. The sum of the two terms is still the
    exact joint log-likelihood; nothing about the factorisation says to stop gradients.
  - Mullahy's efficiency remark is the principled argument *for* sharing: if the same features
    predict onset and size, the joint fit borrows strength. If they do not, sharing costs capacity.
    Which case holds is empirical.
  - **Stopping gradients is a modelling choice, not a consequence of the factorisation.** Stopping
    the body's gradient into the trunk gives "the trunk is the gate's representation; the body is fit
    by conditional MLE on those features". Each head still minimises a proper score for its own
    sub-problem, so the forecast stays a valid hurdle; the body just cannot shape the features.

### 1.2 What the deep hurdle papers actually do

| paper | shared layers | loss | weights between parts | size loss masked to y>0? | stop-grad between parts | AR? |
|---|---|---|---|---|---|---|
| Musat 2026 (Switch-Hurdle) | one decoder state `h_t` feeds a "shared hurdle head": `p⁺=σ(w_pᵀh)`, `μ,α=softplus(·)` (eqs 8–10) | BCE + truncated-NB NLL ("hurdle NLL", eq 15) + load-balancing aux | none stated between BCE and truncated NLL; λ_aux on routing only | yes, by the truncated likelihood | none (stopgrad only in the MoE router, eq 2) | yes; feeds `log(1+ŷ_{t−1})`; "teacher forcing with a scheduled ratio" |
| Zhang 2025 (Hurdle-IMDL) | one U-Net, two parallel 1×1-conv branches for p and μ (§3.3, Fig 2) | NLL = Σ_i (DryT + WetT + LogNormT + CorrT) over **all N pixels** (eq 16) | none; σ fixed as a hyperparameter | yes: `I[R_i>0]` on size terms | none | no (retrieval) |
| Kong 2020 (Deep Hurdle Nets) | shared encoder → MVP (zero part) and MLND (positive part) MLPs | sum of both NLLs + L1 penalty tying the two covariance matrices (§4.1) | none | yes | none | no |
| Damato 2025 (local vs global) | one network, one distribution head HSNB(π,r,p) | full HSNB NLL (one likelihood) | none | implicitly (shifted NB on y−1 for y>0) | none | yes, gluonts DeepAR-style ancestral sampling, 200 paths |
| Cannon 2008 (Bernoulli–gamma net) | one hidden layer feeds all three outputs at all sites | NLPD summed over t and sites (eq 12) | none | yes, by the density | none | no (downscaling) |
| Wilson 2022 (DEMM) | one layer feeds all mixture parameters | (1−λ)·NLL + λ·RMSE (eq 21) | λ only between NLL and RMSE | yes | none | no |

All **Read** (Musat §3.3–3.5 and Table caption; Zhang §2.1–2.2, §3.3, §4.3; Kong §3, §4.1, §5.5;
Damato "Hurdle-shifted negative binomial" and App. A/C; Cannon §3a, eqs 9–12; Wilson eq 21).

Findings from that table:

- **Read:** no deep hurdle paper I found weights the two parts against each other, and none stops
  gradients between them. All sum the parts of one likelihood over all observations.
- **Read (Zhang 2025 §4.3):** one U-Net estimating p and μ jointly beats "two separate models"
  estimating them sequentially at every rain threshold (ETS 0.33 vs 0.10 at 0.1 mm/h). ⚠️ Retrieval,
  not forecasting; their σ is fixed, so the scale problem we had cannot arise there.
- **Read (Kong 2020 §5.5, Table 2):** removing the shared encoder (case 1) worsens both ACC and
  zRMSE. ⚠️ There is no ablation of "shared encoder vs two encoders".
- **Read (Cannon 2008 §1):** the older practice was separate models, because a single ANN for the
  conditional mean "performed poorly when dry days were modeled at the same time as wet days"
  (Schoof and Pryor 2001). The density network solves this by giving each part its own output.
- **Read:** non-deep conflict hurdles train the parts as **separate models**: Fritz 2024 (three
  separately estimated GAMs, §2), Randahl & Vegelius 2022/2024 (transition classifier on all data;
  size regressions per state), Bodentien 2024 (window-based NB and truncated NB, no covariates).
  So does actuarial frequency–severity pricing: "expected losses are often estimated by
  independently modeling the frequency and severity" (Holvoet 2025, §1, Read).
- **Read (Lin 2017 RetinaNet §4, "Inference"):** the detection analogue of a hurdle: one backbone,
  a classification subnet trained on all anchors and a box-regression subnet trained only on
  positive anchors; the two subnets "use separate parameters".
- **Read (STEM, arXiv 2308.13537, Table 6 and text):** in multi-task recommenders, a stop-gradient
  that keeps each task's embeddings task-specific improved AUC by 0.005–0.008; without it "the
  embeddings are essentially shared". **Read (StruMPL, arXiv 2605.19931, abstract):** stop-gradients
  on the propensity and imputation heads were "necessary for joint optimisation to recover
  IPW-weighted stationary points while keeping the loss bounded". Both are recent and both use
  stop-gradients *to keep one head from distorting another's representation*.

### 1.3 Options, judged

| option | principled | state of the art | robust |
|---|---|---|---|
| **A. Joint hurdle NLL, shared trunk, separate heads** (current architecture, all-cell denominator) | ✅ exact MLE of the hurdle; Mullahy efficiency if sharing is true | ✅ what every deep hurdle paper does | ⚠️ trunk allocation depends on gradient magnitudes; our two failures happened here (but with the biased denominator) |
| **B. Separate networks** (gate net, body net) | ✅ Mullahy: identical to joint MLE when parameters are disjoint | ⚠️ standard in statistics/actuarial; not what recent deep papers do; Zhang's two-model arm lost | ✅ no interference at all; doubles compute; body cannot borrow onset features |
| **C. Shared trunk, stop the body's gradient into the trunk** | ✅ each head still proper (Inferred, §1.1) | ⚠️ used for analogous reasons in STEM and StruMPL, not in any hurdle paper found | ✅ the body can never dominate the trunk; gate keeps the shared 11% |
| **D. Two-phase: train gate+trunk, freeze, then train body head** | ✅ same as C at convergence (Inferred) | ⚠️ common fine-tuning practice, not hurdle-specific | ✅ simplest to debug; loses joint efficiency |

**Inferred recommendation for this model.** Run A with the all-cell denominator first, because it is
the exact likelihood and the in-house review shows the old failure came from the denominator. Keep
C as the fallback if the shared-trunk gradient test (§2) shows the body's gradient dominates. The
in-house "Harrell dissent" (gate-only and body-only single-task arms) is the direct test of whether
sharing helps at all; it is Mullahy's efficiency question in network form.

---

## 2. Balancing a dense BCE term and a sparse positive-only NLL

### 2.1 The principled baseline: one likelihood, one denominator

- **Inferred (derivation):** write the per-cell hurdle log score as
  `S = BCE(π; 1{y>0}) + 1{y>0}·[−log f₊(y)]`. Its expectation is minimised at the true π and the true
  conditional law f₊. Multiply the second term by any constant w > 0: the π part is unchanged, and
  `w·P(y>0)·E[−log f₊(Y) | Y>0]` is still minimised at the true f₊. **So a constant weight on the
  size term keeps the score proper**, because the weight multiplies a separate block of parameters.
  This is *not* the Gneiting–Ranjan impropriety (which concerns weighting the *whole* score by w(y);
  in-house review §2.3 cites Thm 1, not re-read by me).
- **Inferred:** so the weight is not a question of correctness of each head at its optimum. It only
  matters (a) for how the **shared** parameters are split between the two tasks and (b) for the
  variance of the stochastic gradient. Both are optimisation questions.
- **Read (Lin 2017 §4, "the total focal loss … normalized by the number of anchors assigned to a
  ground-truth box"):** RetinaNet divides *both* terms by the same count (positive anchors).
  **Read (Ren 2015 Faster R-CNN §3.1.2):** the classification term is divided by N_cls = 256 (the
  mini-batch) and the positive-only regression term by N_reg ≈ 2,400, "the number of anchor
  locations", i.e. **all locations, not positives**, then λ = 10; results are insensitive to λ "in a
  wide range" (Table 9).
- **Inferred:** the rule these share is: **divide both terms by the same, non-random count**. Then
  their ratio equals the ratio in the true joint likelihood. Our failure was dividing them by
  *different* counts, one of which is random.

### 2.2 Adaptive weighting methods

- **Read (Kendall 2018 §3.2, eqs 5, 8, 10):** the weights come from a Gaussian likelihood with a
  free noise scale σ (regression) or a softmax temperature (classification). **Inferred:** our NB
  body already has its own dispersion, so a second learned scale is redundant. If σ is optimised out
  in closed form the objective becomes a sum of `log L_i`, i.e. each task's gradient is divided by its
  current loss. That is the scale-invariant scalarisation SIMS argues for (**Read**, arXiv 2609.12599,
  abstract: "scale invariance uniquely determines this transformation to be logarithmic"). It moves
  the fit away from the joint MLE. In-house history: an unregularised trainable balancer caused the
  C-113 runaway (Read in-house, method review §1.1).
- **Read (Chen 2018 GradNorm, §3, eqs 1–2):** sets per-task weights so that each task's gradient
  norm on the *last shared layer* matches the average times `r_i^α`, where r_i is the task's relative
  inverse training rate. Its stated rationale: imbalances "manifest as imbalances between
  backpropagated gradients". **Inferred:** this is the right *diagnostic* quantity for us (norms on the
  shared 11%); as a training method it adds a hyperparameter α and moves away from the MLE.
- **Read (Yu 2020 PCGrad, §2.2):** conflict is harmful only when three things coincide: conflicting
  gradients (negative cosine), a large difference in gradient magnitudes, and high curvature ("tragic
  triad"). PCGrad projects one task's gradient off the other's only when the cosine is negative.
  **Inferred:** with no conflict it equals plain summation, so it cannot hurt the MLE much, but it is
  only warranted if the cosine on the shared trunk is actually negative, which we have never measured.
- **Read (Kurin 2022, abstract; Xin 2022, abstract):** two large studies find that plain summation
  ("unitary scalarization") with standard regularisation matches or beats specialised multi-task
  optimisers, and that those optimisers "do not yield any performance improvements beyond what is
  achievable via traditional optimization approaches".
- **Read (LDC-MTL arXiv 2502.08585, RotoGrad arXiv 2103.02631, incoming):** newer balancing methods
  exist (bilevel loss-discrepancy control; rotating shared features). Both are evaluated on vision
  and recommendation benchmarks; neither on likelihood-based two-part models.

### 2.3 Options, judged

| option | principled | state of the art | robust |
|---|---|---|---|
| **Joint NLL, both terms over all cells, weight 1** | ✅ exact likelihood, unbiased estimator | ✅ every deep hurdle paper; Faster R-CNN's normalisation | ✅ no tuning; in-house measured ratio drops from 35.2× to ≈0.23× (review §3, "A (0.225)") |
| Both terms over positives (RetinaNet) | ✅ same ratio as above | ✅ detection standard | ⚠️ global scale becomes random per step (in effect a random learning rate); bad when a window can have 0 positives |
| Fixed hand weight w on size term | ✅ still proper (§2.1) | ✅ common | ⚠️ one more hyperparameter; under AdamW it acts only on shared params |
| Kendall uncertainty weighting | ❌ derivation does not apply to an NB NLL | ⚠️ popular, but Kurin/Xin find no gain | ❌ already caused a runaway here |
| GradNorm | ⚠️ heuristic; moves away from MLE | ⚠️ 2018, superseded | ⚠️ α to tune |
| PCGrad / CAGrad / Nash-MTL | ⚠️ heuristic; PCGrad ≈ sum when no conflict | ✅ recent MTO line | ⚠️ Kurin/Xin: no reliable gain; per-task backward passes |
| **Stop-grad from the body into the trunk** | ✅ each head proper (§1.1) | ⚠️ analogous use in STEM, StruMPL | ✅ removes the balance question for the trunk entirely |

**Inferred bottom line.** Use the joint NLL with one all-cell denominator. Before adding any
balancer, run the free diagnostic the in-house review already specified (gradient norms and cosine
on the shared parameters). Only if the body's gradient norm dominates *and* the cosine is negative
is there anything to balance; then stop-grad (C) is simpler and more robust than any adaptive
weighting.

---

## 3. The positive-only body must give values everywhere the gate could fire

### 3.1 Is this a selection problem? Mostly no.

- **Read (Chen & Roth 2024, App. D):** two-part models "strike us as a reasonable approach if the
  goal is to model the conditional expectation function of observed outcomes Y", but not for
  causal effects on the intensive margin. Heckman (1979) is cited there for explicit modelling of
  both margins with a parametric joint distribution.
- **Inferred:** Heckman's selection model is about a *latent* outcome Y* that exists for all units
  and is observed only when a *different* latent index crosses zero; the errors of the two are
  correlated. In a hurdle the "selection" is `Y > 0` itself, a deterministic function of the outcome.
  The body's target, `Y | Y>0, X`, is exactly what the positives estimate. There is no unobserved
  selection to correct for in forecasting.
- **Inferred:** the part of "selection on the outcome" that *does* bite is truncation. A plain NB
  fitted only to positives learns a distorted μ and θ because it reserves mass for zero. The
  **zero-truncated likelihood is the selection correction** for this case (the classical result is
  truncated-regression MLE vs OLS on positives; Hausman & Wise 1977, not in library). In-house
  attempts that "restricted training to violent cells" with a non-truncated body are this failure.

### 3.2 The covariate shift is real but self-weighting, if the gate is calibrated

- **Inferred (derivation):** the body is trained on inputs drawn from `p(x | Y>0) ∝ π(x)·p(x)`.
  The composed forecast uses the body at x with weight π(x) (the hurdle puts mass π(x) on the
  positive part). So the error that the body's extrapolation contributes to the expected score is
  `E_x[π(x)·Δ(x)]`, where Δ is the body's excess score at x. That expectation is under exactly the
  distribution the body was trained on. **With a calibrated gate, positive-only training is already
  the correctly weighted (importance-weighted) fit**; no covariate-shift correction in the
  Shimodaira (2000) sense is needed.
- **Inferred:** this breaks in two ways, both of which happened in-house:
  1. **The gate over-fires.** Then the forecast uses the body at many x with weight far above the
     true π(x), in regions with few training positives. The truncated_nb verdict shows the
     magnitude on false positives rising from +3.5–6 at step 1 to +34–109 at step 18 across four
     seeds (Read in-house, `2026-08-24_truncated_nb_dossier/results/VERDICT.md`, guardrail table).
  2. **Autoregressive inputs move out of the training distribution.** At rollout the body sees
     sampled histories, not true ones. This is exposure bias, not selection (see §4, §5).
- **Inferred:** the zero-truncated NB has a benign floor: as μ → 0 its mean tends to 1. The damage
  comes from the network emitting *large* μ at false positives, which points at the inputs (a fed-back
  sampled positive looks like recent violence), not at the truncated likelihood.

### 3.3 Literature on positive-only parts used everywhere

- **Read (Holvoet 2025 §1):** actuarial pricing fits severity on claims only and applies it to every
  policy; the expected loss is frequency × severity. Two robustness devices from that literature:
  (a) the CANN design — a GLM baseline plus a neural correction through a skip connection
  (Wüthrich 2019, cited there), which keeps extrapolation close to a simple smooth model;
  (b) checking the **balance property** at portfolio level, i.e. total predicted loss equals total
  observed loss (Holvoet §4; Denuit, Charpentier & Trufin 2021 on autocalibration, cited there, not
  in library).
- **Read (STEM, arXiv 2308.13537, Related work):** recommendation has the same structure: conversion
  is observed only after a click. "To address sample selection bias and data sparsity", ESMM (Ma
  et al. 2018) and variants (ESM², Multi-IPW, ESCM²) were proposed. **Not in library, from
  knowledge:** ESMM trains P(click) and P(click)·P(convert | click) on *all* impressions, so the
  conditional head receives gradient everywhere through the product. ESCM² (Wang et al. 2022) later
  showed ESMM's conditional estimate is biased and added inverse-propensity and doubly-robust
  regularisers.
  **Inferred:** ESMM's product-on-all-cells loss is, for a hurdle, `−log(π·f₊(y))` on positives and
  `−log(1−π)` on zeros, i.e. **the hurdle likelihood itself**. Joint training of option A already is
  "entire-space" training. The extra IPW/DR machinery is aimed at a causal (counterfactual)
  conversion rate, which, per Chen & Roth, we do not need for forecasting.
- **Read (StruMPL abstract):** when labels are *missing not at random* in a dense regression, AIPW
  pseudo-outcomes with a propensity head correct the bias. **Inferred:** not our case; our "missing"
  body labels are missing because Y = 0, which the truncated likelihood handles.

### 3.4 Practical remedies, judged

| remedy | principled | state of the art | robust |
|---|---|---|---|
| **Zero-truncated likelihood on positives** (not plain NB on positives) | ✅ the correct conditional likelihood | ✅ Musat, Fritz, Bodentien, Xu | ✅ |
| **Fix the gate first** (§4): extrapolation error is weighted by π(x) | ✅ §3.2 derivation | — | ✅ the single biggest lever |
| Shared trunk with the gate (option A) so the body uses onset features learned on all cells | ✅ Mullahy efficiency | ✅ Zhang 2025's single model beat two models | ⚠️ couples failure modes |
| Low-capacity or baseline-anchored body (CANN-style skip from a simple model) | ⚠️ regularisation, not likelihood | ✅ actuarial practice | ✅ bounded extrapolation |
| Balance / autocalibration check: Σ forecast mean = Σ observed, per horizon and per state | ✅ a calibration condition | ✅ actuarial standard | ✅ cheap monitor |
| Heckman correction / IPW / doubly robust | ❌ targets a different estimand | ✅ in causal recsys | ⚠️ adds a propensity model |

---

## 4. Gate calibration over a multi-step autoregressive horizon

### 4.1 Why it over-fires

- **Read in-house:** the current gate is roughly right in total over the horizon (±35%) but 3.4× too
  many active cells in previously quiet cells at step 1 (task brief; I did not re-read that report).
  The gate's logits are compressed: small risks over-stated, large under-stated (pos_weight outcome §0).
- **Inferred (simple branching arithmetic, not run on data):** with an onset probability o (quiet
  cell becomes active) and a continuation probability c (active stays active), the fraction of active
  cells settles at `a* = o / (1 − c + o) ≈ o / (1 − c)` when o is small. So:
  - an onset probability 3.4× too high gives about 3.4× too many active cells once the chain has
    settled, even if c is right;
  - if the continuation probability is also pushed up, because a fed-back sampled positive (often of
    full size, since the body is truncated) looks like real recent violence, the factor `1/(1−c)`
    grows: c = 0.6 gives 2.5, c = 0.8 gives 5;
  - step 1 shows only the onset error; by step 18 both errors have compounded. This matches the
    8–22× at step 18 in the old hurdle attempts and the in-house note that the body's own zeros were
    "an accidental brake". Removing the zeros from the body removes the brake.
  This is a hypothesis to test by splitting the gate's over-firing into onset and continuation per
  horizon, not a finding.
- **Read (Bengio 2015, Lamb 2016, Vlachas 2023 abstract):** a network trained on true histories and
  run on its own outputs suffers exposure bias, compounding with horizon. Our training loop is
  teacher-forced (§0), so this applies.

### 4.2 Remedies

**(a) Markov-switching gate: separate onset and continuation logits.**
- **Read (Xu 2023 §3.1, eqs 6–8):** a two-state Markov chain on presence; `logit(p01)` (reemergence)
  and `logit(p11)` (persistence) have **separate** covariate effects, and persistence also depends on
  `log(y_{t−1}+1)`. With observed presence (hurdle version) the likelihood splits into the transition
  part and a zero-truncated NB.
- **Read (Xu 2023 §5, Figure 6 text):** for 1–4 week ahead forecasts by simulation from the posterior
  predictive, "NB, NBH, and ZINB models are close to each other in prediction. However, they are all
  significantly worse than our Markov switching zero-inflated and hurdle models by a large gap at
  each forecast horizon." **The plain hurdle did not help; the separate onset/persistence logits did.**
- **Read (Randahl & Vegelius 2022, "Covariate sets" and state definitions; Randahl 2024 §2):** four
  observed states (peace, escalation, war, de-escalation); transitions modelled by a classifier
  conditional on the current state (probability forests in 2024), on all data; size modelled only in
  escalation and war (quantile forests). For 15-month forecasts they **simulate the Markov chain**
  1,000 times and draw sizes conditional on the simulated state.
- **Inferred, for our network:** this needs no new distribution. The gate head emits two logits per
  cell; the active one is chosen by the cell's previous state (observed at step 1, sampled after).
  It is still a hurdle likelihood (BCE on all cells, each cell contributing to one of the two logits).
  Benefit: onset and continuation can be calibrated separately, and onset is where our error is.

**(b) Post-hoc recalibration per horizon (and per previous state).**
- **Read (Guo 2017, abstract and §4):** temperature scaling, a one-parameter variant of Platt scaling,
  is a strong post-hoc fix for over-confident networks. **Inferred:** our gate is the opposite
  (under-dispersed), so a temperature below 1 or a two-parameter Platt map `σ(a·logit + b)` with a > 1
  is needed. Intercept-only fixes (pos_weight, class weights) cannot help; in-house measured exactly
  that.
- **Read (Fritz 2024 §2, "Platt scaling for calibrated predictions"):** conflict precedent; the last
  available month is held out and a logistic model with a smooth effect of the raw prediction is
  fitted. ⚠️ Fritz's model is direct per lead time, so one calibrator per lead is natural there.
- **Read (Gneiting 2005 EMOS, abstract and §3):** post-processing in weather is fitted per lead time
  (48-h forecasts) on a sliding training window, by minimum-CRPS estimation.
- **Read (Dimitriadis 2024 triptych, abstract):** CORP reliability diagrams use isotonic regression
  (PAV) and decompose a score into miscalibration (MCB) and discrimination (DSC). Isotonic
  recalibration is the nonparametric option; it cannot change discrimination.
- **Inferred, specific to autoregression:** a calibrator applied *inside* the rollout changes what is
  fed back, which changes the next step's inputs. So fit calibrators **sequentially**: fit step 1 on
  free-running output, apply it, roll forward, fit step 2, and so on. A calibrator applied only to the
  emitted output leaves the internal dynamics wrong and makes the emitted probabilities inconsistent
  with the sampled paths. Fit on free-running rollouts, never on one-step teacher-forced outputs.

**(c) Class weights and focal loss.**
- **Read in-house (method review §2.3, citing Gneiting & Ranjan 2011 Thm 1, not re-read):** weighting
  the BCE by `pos_weight = w` makes the gate's optimum ≈ w·p, an improper target.
- **Read (Lin 2017 §3–4):** focal loss `−α(1−p_t)^γ log p_t` with γ = 2, α = 0.25 was designed to make
  a detector's *ranking* (AP) robust to 100k easy negatives; it also initialises the class bias to a
  prior π = 0.01. **Not in library, from knowledge:** focal loss is not a strictly proper scoring
  rule; its minimiser is a distorted posterior (Charoenphakdee et al. 2021, arXiv 2011.09172), while
  Mukhoti et al. 2020 (arXiv 2002.09437) find it *improves* calibration of over-confident nets. Either
  way it is not a way to get honest probabilities without a recalibration step afterwards.
- **Inferred:** the bias-initialisation half of Lin's recipe is useful and proper (in-house already
  has a logit-bias init); the loss half is not.

### 4.3 Options, judged

| option | principled | state of the art | robust |
|---|---|---|---|
| **Separate onset / continuation logits** (Markov-switching gate) | ✅ still a hurdle likelihood | ✅ Xu 2023, Randahl 2022/2024, Malyshkina 2009 (statistics, not deep) | ✅ targets the measured error (quiet-cell onset) |
| **Sequential per-horizon Platt (slope + intercept), per previous state**, fitted on free-running rollouts | ✅ proper-score fit of 2 params | ✅ EMOS per lead time; Fritz Platt | ✅ cheap, no retraining |
| Per-horizon isotonic (PAV) | ✅ | ✅ CORP | ⚠️ needs many positives per horizon × state bin; can be non-smooth |
| Temperature scaling only | ✅ | ✅ | ⚠️ cannot fix intercept and slope at once |
| pos_weight / class weights | ❌ improper | — | ❌ intercept only; failed in-house |
| Focal loss | ❌ improper | ✅ in detection | ❌ needs recalibration anyway |
| Train on own samples (scheduled sampling, DAgger-style) | ⚠️ SS is inconsistent (Huszár 2015, cited in-house) | ✅ Musat uses SS | ❌ in-house: SS and ITF lowered AP at all horizons in a dose-dependent way |

---

## 5. What to feed back, and how to score a hurdle

### 5.1 Feedback

- **Read (Salinas DeepAR, §3):** at prediction, "a sample ẑ_{i,t} ∼ ℓ(·|θ_{i,t}) is drawn and fed back
  for the next point"; repeating gives joint sample paths ("ancestral sampling"). **Read (Damato 2025,
  App. C):** the same, 200 paths, with the HSNB hurdle head. **Read (Randahl 2024 §2):** simulate the
  state chain, then draw the size conditional on the simulated state. **Read (Xu 2023 §4.1):** K-step
  forecasts by simulation from the posterior predictive. **Read (Musat 2026 §3.3):** feeds back
  `log(1+ŷ_{t−1})`; whether ŷ is a sample or a mean is not stated.
- **Read in-house (memory note on Epic #193, ADR-070):** feeding back the mean "blooms" 9/9; feeding
  back a sample stays bounded 9/9.
- **Inferred:** for a hurdle, the consistent feedback is the **composed draw**: draw occurrence from the
  gate, and if positive draw from the zero-truncated body. This gives sample paths from the model's
  own joint law. The mean `π·E[Y|Y>0]` is a non-integer value the model never saw in training, and
  is the input that bloomed.
- **Inferred:** two hurdle-specific risks:
  1. Every false-positive occurrence becomes a full truncated draw (≥ 1, often more) fed back as
     "recent violence". The dense NB's own zeros used to hide many of these. So moving to a hurdle
     makes the rollout **more** sensitive to onset over-firing. Fix §4 before or together with §1–2.
  2. With a Markov-switching gate, the previous *state* (0 or 1) must also be the sampled one. That
     is what Randahl 2024 does.
- **Inferred, an option not found in the literature:** feed back the sampled state and size, plus the
  gate probability as an extra deterministic channel. That gives the network a noise-free signal of
  how certain the last step was. It changes the input distribution relative to training, so it would
  need training with the same channel. Untested; flagged only as a possibility.

### 5.2 Scoring

- **Read (Czado 2009 §2–3):** for counts use a non-randomised PIT histogram, marginal calibration
  diagrams and proper scores (log score, ranked probability score).
- **Inferred (identity):** for integer outcomes CRPS equals the ranked probability score,
  `Σ_k (F(k) − 1{y ≤ k})²`. For a hurdle `F(0) = 1 − π`, so the k = 0 term is **exactly the gate's Brier
  score**; the terms for k ≥ 1 score the body weighted by π. (In-house review §4.5 states the same
  point.) This lets one split a hurdle's CRPS into "gate" and "body" contributions per horizon.
- **Read (Fritz 2024 Tables 1–2):** a three-stage hurdle is close to, and in most months slightly
  worse than, the all-zero forecast on CRPS, but better on the log score (IGN) and the mean interval
  score. **Read (Bodentien 2024 §4):** the hurdle never beats the plain NB on average CRPS in any of
  four variants or six test years. ⚠️ Bodentien's NB and hurdle are fitted on the last w months per
  country, with no covariates, so the truncated part sees very few positives.
- **Inferred, why hurdles lose on CRPS here:** with >99% zeros, the all-zero forecast scores
  `CRPS = y`, which is 0 on almost every cell. Any forecast that spreads mass onto positives pays
  `E|X|` on every zero cell. A hurdle with a truncated body pays roughly π·E[Y|Y>0] per zero cell,
  so in quiet cells its cost is driven by the gate's π; an over-firing or under-dispersed gate makes
  the hurdle lose on CRPS while winning on the log score. Reporting the Brier (k = 0) term separately
  shows whether a CRPS loss is the gate or the body.
- **Read (Arnold 2024, in the memory index; not re-read):** `CRPS = MCB − DSC + UNC`; recalibration
  removes MCB only. Use it to tell whether a hurdle's CRPS loss is fixable by §4(b).
- **Not in library, from knowledge:** Kolassa 2016 (IJF, DOI 10.1016/j.ijforecast.2015.12.004)
  shows for intermittent retail counts that point-forecast error measures reward forecasts biased
  toward zero, and recommends proper scores on the full predictive distribution.

| scoring choice | principled | state of the art | robust |
|---|---|---|---|
| Log score per horizon | ✅ strictly proper, matches training | ✅ Fritz IGN, Czado | ⚠️ dominated by rare large misses |
| CRPS = RPS per horizon, split into k = 0 (gate Brier) and k ≥ 1 (body) | ✅ | ✅ VIEWS standard | ✅ the split makes losses attributable |
| Non-randomised PIT + reliability (CORP) per horizon and per previous state | ✅ | ✅ | ✅ |
| Point metrics (MAE, WAPE) | ❌ reward the zero forecast | used by Musat | ❌ |

---

## Ranked answers, per criterion

These rankings are **Inferred**, built on the readings above.

### Most principled

1. **One joint hurdle NLL**: BCE (weight 1, pos_weight 1) on all cells plus zero-truncated NB on
   positives, **both divided by the same all-cell count**. Exact likelihood (Mullahy 1986).
2. **Markov-switching gate** (separate onset and continuation logits), inside the same likelihood
   (Xu 2023 eqs 7–8).
3. **Composed sample feedback** (gate draw, then truncated draw): ancestral sampling from the
   model's own joint law (DeepAR, Damato, Randahl 2024).
4. **Sequential per-horizon, per-state Platt recalibration** fitted by a proper score on free-running
   rollouts (EMOS logic, Guo 2017, Fritz 2024).
5. Score with log score and CRPS, split k = 0 / k ≥ 1, per horizon (Czado 2009).

### Most state of the art (what recent deep work does)

1. Joint NLL on a shared trunk with separate heads, no weights, no stop-gradient (Musat 2026, Zhang
   2025, Kong 2020, Damato 2025, Wilson 2022).
2. Ancestral sample feedback at inference (DeepAR; Damato 2025).
3. Scheduled sampling in training (Musat 2026). ⚠️ In-house evidence against it for this model.
4. Stop-gradients between task-specific parts (STEM 2023, StruMPL 2026): recent, but not yet used in
   a hurdle paper that I found.
5. Adaptive balancers (GradNorm, PCGrad, LDC-MTL, SIMS): active research, with two large studies
   (Kurin 2022, Xin 2022) finding no reliable gain over plain summation.

### Most robust (least likely to fail the way the earlier attempts failed)

1. **Fix the gate's onset calibration first**: separate onset logit plus per-horizon, per-state Platt
   with a slope. The measured error is there, and §3.2 shows the body's extrapolation error is
   weighted by the gate's π.
2. **All-cell denominator** for the body term. It removes the 35× imbalance and the
   zero-or-one-positive lottery, with no new hyperparameter.
3. **Run the free shared-trunk gradient diagnostic** (norms and cosine on the shared ~11%). If the
   body dominates and the cosine is negative, **stop the body's gradient into the trunk** rather than
   adding a learned balancer (the in-house learned balancer already caused a runaway).
4. **Monitor per horizon**: active-cell ratio split by previous state, magnitude on false positives,
   and a balance check (Σ forecast mean vs Σ observed).
5. Keep the shared trunk only if the single-task arms (gate-only, body-only) show that sharing helps;
   otherwise separate networks are the safest option.

---

## Papers missing from the library

| paper | why it matters here | id |
|---|---|---|
| Heckman 1979, "Sample selection bias as a specification error", Econometrica 47(1) | the selection model a hurdle is often confused with | DOI 10.2307/1912352 |
| Duan, Manning, Morris & Newhouse 1983/1984, two-part vs sample-selection model debate, J. Bus. Econ. Stat. | the classic argument that two-part models need no selection correction for prediction | DOI unverified |
| Leung & Yu 1996, "On the choice between sample selection and two-part models", J. Econometrics 72 | same debate, Monte Carlo | DOI unverified |
| Madden 2008, "Sample selection versus two-part models revisited", J. Health Econ. 27(2) | same debate | DOI 10.1016/j.jhealeco.2007.07.001 (unverified) |
| Hausman & Wise 1977, truncated regression, Econometrica 45(4) | truncated likelihood corrects selection on the outcome | DOI unverified |
| Shimodaira 2000, covariate shift and importance weighting, J. Stat. Plan. Inference 90(2) | the covariate-shift baseline §3.2 argues is not needed | DOI 10.1016/S0378-3758(00)00115-4 |
| Ma et al. 2018, ESMM, SIGIR | entire-space training of a conditional head; equals the hurdle likelihood | arXiv 1804.07931 |
| Wang et al. 2022, ESCM², SIGIR | shows ESMM's conditional estimate is biased; IPW/DR regularisers | arXiv 2204.05125 |
| Zhang et al. 2020, Multi-IPW / Multi-DR, WWW | selection-bias correction for post-click conversion | arXiv 1910.09337 |
| Charoenphakdee et al. 2021, focal loss and class-posterior estimation, CVPR | focal loss is not strictly proper | arXiv 2011.09172 |
| Mukhoti et al. 2020, calibrating networks with focal loss, NeurIPS | the opposite empirical finding on calibration | arXiv 2002.09437 |
| Platt 1999, probabilistic outputs for SVMs | Platt scaling | book chapter, no DOI |
| Zadrozny & Elkan 2002, isotonic calibration, KDD | isotonic recalibration | DOI 10.1145/775047.775151 |
| Kull, Silva Filho & Flach 2017, beta calibration, AISTATS | two-sided calibration map for compressed scores | PMLR 54 |
| Groenendijk et al. 2021, multi-loss weighting with coefficient of variations | uncertainty weighting couples to the global learning rate (cited in-house) | arXiv 2009.01717 |
| Liu et al. 2021, CAGrad, NeurIPS | gradient-conflict method after PCGrad | arXiv 2110.14048 |
| Navon et al. 2022, Nash-MTL, ICML | bargaining-based balancing | arXiv 2202.01017 |
| Ross, Gordon & Bagnell 2011, DAgger, AISTATS | training on own rollouts with true targets | arXiv 1011.0686 |
| Venkatraman, Hebert & Bagnell 2015, "Improving multi-step prediction of learned time series models", AAAI | DAgger for multi-step forecasting | no id verified |
| Denuit, Charpentier & Trufin 2021, autocalibration and Tweedie-dominance, Insurance Math. Econ. | balance/autocalibration check for ML pricing | DOI unverified |
| Kolassa 2016, evaluating predictive count distributions in retail, IJF 32(3) | scoring intermittent counts | DOI 10.1016/j.ijforecast.2015.12.004 |
| Feng 2021, zero-inflated vs hurdle models, J. Stat. Distrib. Appl. | source of Damato's HSNB | DOI unverified |
| Malyshkina 2009 is in the library; Shi & Shi 2024 (deep dependent frequency–severity, Variance 17(1)) is not | dependent two-part neural model | no id verified |

Already in `incoming/` but not ingested, and used here: Cannon 2008 (deephud), Fritz 2024,
Bodentien 2024, Muchlinski 2024 (conflict_studies/03_hurdle_prior_art), Randahl & Vegelius 2022
(incoming root, "Predicting escalating and de-escalating violence…"), GradNorm duplicate
(1711.02257), RotoGrad (2103.02631), LDC-MTL (2502.08585), SIMS (2609.12599), StruMPL (2605.19931),
STEM (2308.13537), MTL survey (2009.09796, not read).
