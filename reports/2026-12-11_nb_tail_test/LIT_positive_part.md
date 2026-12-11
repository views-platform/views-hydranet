# The positive part of a hurdle: which family for Y | Y>0 (2026-12-11)

Scope: the body of a gate × body forecast must put **zero mass at 0**; the gate (Bernoulli, all cells) owns zero vs non-zero. This file extends `reports/2026-12-11_nb_tail_test/LITERATURE.md`; it does not repeat its hurdle-vs-ZI history.

Evidence labels:
- **Read (source, place)**: read in the PDF (or repo file) this session.
- **Not in library, from knowledge**: my own knowledge or a web-search abstract; fetch the paper before relying on it. DOI/arXiv given.
- **Inferred**: my reasoning, not a paper's finding.
- **Checked**: computed this session (script: `scratchpad/code/ztnb_check.py`).

Library coverage, in one line: the library has the deep-hurdle papers (Musat 2026, Kong 2020, Damato 2026, Long 2023, Wilson 2022 DEMM, Wang 2023 DEMMA, Turkmen 2020/2021, Cannon 2008 in `incoming/deephud`, Huang 2023, Zhang 2025) but **none of the discrete heavy-tail literature** (discrete GPD, discrete EGPD, Hitz et al., Naveau 2016 itself), no Poisson–lognormal or Poisson–inverse-Gaussian regression paper, no beta-NB / NB-P count paper.

---

## 0. The zero-truncated NB normaliser: derivation and numerical check

NB with mean μ and size θ: P0 = (θ/(θ+μ))^θ = exp(−θ·log(1+μ/θ)). ZTNB: P(y | y>0) = NB(y)/(1−P0), E[Y|Y>0] = μ/(1−P0).

**μ → 0, θ fixed.** θ·log(1+μ/θ) = μ − μ²/(2θ) + O(μ³), so 1−P0 = μ − μ²(1+1/θ)/2 + O(μ³) and
E[Y|Y>0] = 1 + μ(1+1/θ)/2 + O(μ²) → **1**. The truncated law tends to a point mass at 1 (P(Y=1|Y>0) → 1). Nothing explodes. The expansion needs μ ≪ θ. (Inferred derivation; Checked: θ=1, μ=1e-4 → E=1.0001, P(1|>0)=0.9999; θ=0.05, μ=0.01 → E=1.102.)

**θ → 0, μ fixed.** θ·log(1+μ/θ) ≈ θ·log(μ/θ) → 0, so P0 → 1 and 1−P0 ≈ θ·log(1+μ/θ) → 0, while the numerator μ stays fixed:
E[Y|Y>0] ≈ μ / (θ·log(1+μ/θ)) → **∞**. The truncated law tends to the logarithmic-series distribution with p = μ/(μ+θ) → 1, whose mean diverges. (Inferred derivation; the log-series limit of ZTNB is textbook, Not in library, from knowledge: Johnson, Kemp & Kotz, *Univariate Discrete Distributions*, 3rd ed., Wiley 2005, ISBN 978-0-471-27246-5.)

Checked numbers (float64, exact vs the approximation μ/(θ log(1+μ/θ))):

| μ (pre-truncation) | θ | 1−P0 | E[Y\|Y>0] |
|---|---|---|---|
| 0.01 | 1 | 9.9e-3 | 1.01 |
| 0.01 | 1e-4 | 4.6e-4 | 21.7 |
| 0.01 | 3.6e-6 | 2.9e-5 | 350 |
| 0.1 | 1e-4 | 6.9e-4 | 145 |
| 0.1 | 3.6e-6 | 3.7e-5 | 2,715 |
| 1.0 | 3.6e-6 | 4.5e-5 | 22,161 |

So the "explosion" belongs to **θ → 0**, not to μ → 0. It happens whenever μ/θ is large, even if μ itself is tiny.

**Our repo already measured this.** Read (`views_hydranet/distributions/truncated_negative_binomial.py`, `sample` docstring, issue #441): the delivered all-cell `nb` control has median θ ≈ 3.6e-6, and its analytic E[Y|Y>0] there is 35.1. A `truncated_nb`-trained model had θ ≈ 0.044. The same docstring records that the sampler's floor-to-1 shortcut is wrong when θ is small (it returns 1.02 where the mean is 35.1) and that rejection sampling does not terminate as P0 → 1. Inferred: this is the most likely mechanism behind "ZTNB exploded where conflict was never observed". In never-positive cells no positive count constrains (μ, θ). Any extrapolated small θ then drives μ/(1−P0) up. The 2026-08-24 truncated-NB verdict shows the effect directly as magnitude on the gate's false positives (`mag_on_false_pos` +5 at step 1 rising to +34…+109 at step 18; Read, `reports/2026-08-24_truncated_nb_dossier/results/VERDICT.md`).

**Floating point.** Checked: in float32 the naive 1 − (θ/(θ+μ))^θ returns exactly 0 at μ=1e-8, θ=1, so log(0) gives NaN. The stable form −expm1(−θ·log1p(μ/θ)) returns 1.0e-8, which is correct. The repo uses the stable form plus `clamp_min(1e-6)` (Read, same file, l.143/210). Inferred: the clamp caps E[Y|Y>0] at μ·10⁶ and zeroes the gradient below the cap. It hides the θ → 0 pathology instead of removing it.

**Structural point (Inferred).** ZTNB's parameters (μ, θ) describe a counterfactual untruncated NB whose zeros are never observed. Only the shape of the positives identifies them, and E[Y|Y>0] is a non-linear function of both. A family parameterised directly by the conditional mean of the positives (section 2) has no such hidden direction.

**Tail (Checked).** NB pmf ∝ y^(θ−1)·p^y: a power law with exponent near −1, cut off exponentially at scale ≈ 1/(−log p). Local log-log slopes for μ=50, θ=0.05 are −0.94, −0.96, −1.00, −1.20, −2.03 at y = 2…2000. A discrete GPD with ξ = 0.8 has slopes −1.85 … −2.25 (asymptote −(1+1/ξ) = −2.25). So a small-θ NB is *too flat* in the middle and then falls off a cliff. Every NB-based body (ZTNB, shifted NB, NB mixtures) has an exponential tail, ξ = 0.

---

## 1. Zero-truncated NB (ZTNB)
- **What:** P(y) = NB(y; μ, θ)/(1−P0), y ≥ 1. The classic hurdle count part (Mullahy 1986; Cragg 1971).
- **(1) Principled:** high. It is a proper likelihood, and the hurdle likelihood factorises into gate × ZTNB with disjoint parameters (Read in earlier summary; Cragg C-791). Weakness: the parameters live on a counterfactual scale (section 0). Read (Xu 2023 §2, eqs 1–4): a hurdle with a ZT count part implicitly assumes perfect detection. If the presence/absence state is real but under-reported, a ZI model is the coherent choice, and the reporting probability is not identifiable.
- **(2) State of the art:** in current deep use. Read (Musat 2026 eqs 11–14): Switch-Hurdle Transformer, BCE + truncated-NB NLL, M5 and 200k+ SKUs; "the hurdle head is modular and can be swapped with any count distribution". Read (Bodentien 2024, App. A.2): VIEWS challenge, TNB with moment plug-in. Inferred: they plug moments of the *positives* in as the *untruncated* NB parameters, which mismatches truncated and untruncated moments.
- **(3) Robust:** **poor** on our problem. θ → 0 explosion (section 0). The normaliser needs a log-space form. There is no closed-form inverse CDF, and torch's NegativeBinomial has no cdf/icdf (Read, repo docstring). Rejection sampling fails as P0 → 1. The tail is exponential.
- Sources: Mullahy 1986, Cragg 1971, Musat 2026, Xu 2023, Bodentien 2024, Kong 2020 (library).

## 2. Shifted NB: Y − 1 ~ NB (and the "hurdle-shifted NB", HSNB)
- **What:** Y = 1 + Z, Z ~ NB(m − 1, θ), so E[Y|Y>0] = m directly. HSNB = Bernoulli(π) × (1 + NB). Read (Damato 2026 §2.4, arXiv 2601.14031, filed as `Damato2025_IntermittentLocalVsGlobal`): "Y = O·(1+Z)… P(Y=0) = 1−π… P(Y=y) = π·P(Z=y−1)… the shape… is independent from the mass at zero"; heads π = sigmoid, r = softplus, p = sigmoid. They credit the HSNB to Feng 2021 and call theirs the first neural use. Read (Long 2023 §2): Snyder, Ord & Beaumont 2012 proposed a hurdle *shifted Poisson* state-space model. Read (Turkmen 2020 App. S1): deep renewal models define sizes as shifted NB on {1,2,…}, mean-dispersion parameterised with μ > 1.
- **(1) Principled:** high. It is a proper pmf on {1,2,…} with no normaliser and identifiable parameters that describe observed positives. Weakness: the shift is a modelling choice, not a derivation. It is not the conditional law of any NB given Y>0, so "presence of a latent NB process" no longer has a clean meaning (Inferred).
- **(2) State of the art:** Damato 2026 (TiDE and others on 5 datasets, >40k series). Read (Table 4): against an NB head, HSNB improves sQL0.99 on all 5 datasets (−0.09, −0.39, −0.55, −0.01, −0.05; three significant) but worsens sQL0.9/0.95 on UCI. Tweedie is better on the highest quantile on 4 of 5. Read (§ "Assessing the distribution head"): results vary by architecture and dataset; choose by cross-validation.
- **(3) Robust:** **good**. Checked: as m → 1 it is a point mass at 1 for any θ (m = 1.001: P(Y=1) ≥ 0.999). As θ → 0 at fixed m the mean stays m; only the shape changes (θ = 1e-4, m = 3: P(Y=1) = 0.999 with a thin long tail). No explosion. Sampling is exact (1 + Gamma–Poisson). Inferred: in never-positive cells the network still extrapolates m, but the extrapolation is of a quantity it was trained on, and there is no 1/(1−P0) amplifier. Weakness: exponential tail (ξ = 0), like every NB. Read (Turkmen 2020 App. S3, Prop. 1): if sampled shifted sizes are fed back through an EWMA mean update, the trajectory converges a.s. to the floor (sizes → 1). Inferred relevance: our rollout feeds samples back, but through a learned network, not a martingale EWMA, so the result is a warning, not a prediction.

## 3. Zero-truncated Poisson–lognormal (ZT-PLN) and Poisson–inverse-Gaussian (ZT-PIG)
- **What:** Y | λ ~ Poisson(λ), log λ ~ N(μ, σ²) (PLN) or λ ~ inverse Gaussian (PIG), then truncated at 0.
- **(1) Principled:** high. A mixed Poisson is a natural model of counts from a heterogeneous rate. Truncation has the same 1/(1−P0) normaliser problem when σ is large or the mean is small (Inferred, by the same argument as section 0). PLN has no closed-form pmf.
- **(2) State of the art:** rare in deep learning. Read (Kong 2020 §3, eqs 6–10): Deep Hurdle Networks model positives as multivariate log-normal (continuous) or Poisson with a multivariate-normal log-rate (PLN), fitted by sampling. Inferred from eq. (10) as printed: the count likelihood shows the Poisson pmf with no 1/(1−e^−λ) factor; check before relying on it. Gao 2023/2024 (library) only *mention* PLN; they use zero-inflated Tweedie.
- **(3) Robust:** medium. PLN's tail is lognormal (subexponential, heavier than NB, all moments finite, ξ = 0). The PIG tail is ~y^(−3/2)·e^(−cy) (exponential). The likelihood needs quadrature (Gauss–Hermite) or Monte Carlo. Not in library, from knowledge: Bulmer 1974 (PLN, species abundance, which is a zero-truncated use case), doi:10.2307/2529621; Dean, Lawless & Willmot 1989 (PIG regression), doi:10.2307/3314846.

## 4. Continuous positive parts, then discretise: gamma, lognormal (Bernoulli–gamma, two-part models)
- **What:** Y = ⌈X⌉ with X > 0 continuous (gamma/lognormal/GPD…), so P(Y=k) = F(k) − F(k−1), k ≥ 1. Because F(0) = 0 there is **no truncation normaliser at all** (Inferred, elementary). The continuous originals are the precipitation hurdle (Bernoulli–gamma) and the health-economics two-part model.
- **(1) Principled:** high for the continuous version. Read (Cannon 2008, eq. 6): Bernoulli–gamma pdf; one ANN outputs (p, α, β) in a joint likelihood. Read (Mullahy & Norton 2022/2024 NBER w30735, abstract, §on recommendations): "two-part models yield correct marginal effects… we recommend using a two-part model whenever there is a mass at zero". The library's `Duan1983_SmearingEstimate` is the smearing retransformation paper. The two-part *demand* model is Duan, Manning, Morris & Newhouse 1983 (Not in library, doi:10.1080/07350015.1983.10509339). Read (Manning & Mullahy 1999, summary): log-OLS is biased under heteroscedasticity unless properly retransformed. "GLM models can yield very imprecise estimates if the error term is heavy tailed on the log scale." Discretising by CDF differences gives a proper pmf (Inferred).
- **(2) State of the art:** the dominant deep precipitation head. Not in library, from knowledge/web: Baño-Medina, Manzanas & Gutiérrez 2020 GMD, CNNs minimise Bernoulli–gamma NLL (doi:10.5194/gmd-13-2109-2020). Vandal et al. 2018 KDD, discrete-continuous Bayesian DL with Gaussian and **lognormal** positive parts; lognormal gave the better extremes (arXiv 1802.04742; abstract only). Read (Zhang 2025 §2.3, §limitations): Hurdle–IMDL uses lognormal; "no single σ value can simultaneously optimize retrieval accuracy of light rain and mitigate underestimation of heavy rain". Read (Wang 2023 DEMMA §III.A): "fitting the non-zero and non-extreme values with a log-normal distribution yielded the best results".
- **(3) Robust:** **gamma: the most robust in large tests; tails too light.** Read (Huang 2023, abstract and §4): 12 methods, 18,425 grid cells × 30 years of monthly precipitation. "The robustness of… the Bernoulli-Gamma distribution is highlighted." Bernoulli–lognormal does worse at low skewness. Read (Cannon 2008, Fig. 3 text): "the highest quantiles… were underpredicted slightly". Read (memory note `project_volatility_ceiling_predictable`, 2026-07-15, not re-checked): our earlier study found lognormal under-covers our extremes by 6–369×. Practical (Checked): `torch.special.gammainc` has **no gradient with respect to the shape** (NotImplementedError), so a discretised gamma needs a custom CDF gradient. `torch.special.log_ndtr` exists, so a discretised lognormal is easy in log space.

## 5. Heavy-tailed discrete families: discrete GPD, generalised Zipf, discrete EGPD
- **What:**
  - **Discrete GPD (DGPD):** P(Y=k) = S(k−1) − S(k), S(y) = (1 + ξy/σ)^(−1/ξ), k ≥ 1 after a shift. Its tail is pmf ~ k^(−(1+1/ξ)).
  - **Generalised Zipf:** a Zipf–Mandelbrot law for ξ > 0, geometric at ξ = 0.
  - **Extended GPD (EGPD, Naveau et al. 2016):** F(y) = [H_ξ(y/σ)]^κ. κ shapes the low and middle values, ξ the upper tail, and no threshold is needed. Discrete EGPD = ⌈EGPD⌉.
- **(1) Principled:** **highest for the tail.** Extreme-value theory justifies the GPD tail of any distribution in a max-domain of attraction. The discretised version keeps the tail index (Not in library, from knowledge: Shimura 2012, doi:10.1007/s10687-011-0137-7). EGPD fixes the GPD's threshold problem. Read (Wang 2023 §III.A.1): "the variation of σu with u can lead to unstable fits if u is not chosen wisely". Read (Taillardat 2023 §2.3, eq. 5): an exponential with a gamma-distributed scale is marginally GP(1, γ). **Caveat (Inferred): a heavy *marginal* tail (ξ ≈ 0.8 over a cell's history) can come from varying light-tailed conditional laws, so ξ ≈ 0.8 need not hold conditionally.** The earlier study called ξ "roughly state-invariant" (memory note, not re-checked), which argues against that caveat but does not settle it.
- **(2) State of the art:** active in statistics, not yet in deep count forecasting. Not in library, from knowledge/web:
  - Hitz, Davis & Samorodnitsky, "Discrete Extremes", arXiv 1707.05033, J. Data Sci. 2024, doi:10.6339/24-jds1120.
  - Ahmad, Gaetan & Naveau, "An extended generalized Pareto regression model for count data" (discrete EGPD with GAM links and a zero-inflated variant; avalanche counts; reported more robust than DGPD and Poisson), arXiv 2210.15253.
  - Ahmad & Arshad 2024, discrete EGPD variants, arXiv 2409.18719.
  - Naveau et al. 2016, doi:10.1002/2015WR018552 (cited in Taillardat 2023's references, Read).
  - Deep EGPD (continuous): Cisneros, Richards, Dahal, Lombardo & Huser 2024, graph CNN + EGPD for monthly wildfire spread, Spatial Statistics 59:100811, arXiv 2308.14547. Monthly, gridded, heavy-tailed: the closest analog in design.
  - Krishna & Pundir 2009 (discrete Pareto), doi:10.1016/j.stamet.2008.07.001.
  - Buddana & Kozubowski 2014, doi:10.1515/eqc-2014-0014.
  - Prieto, Gómez-Déniz & Sarabia 2014 (DGPD regression, road accidents), doi:10.1016/j.aap.2014.05.005.
  - Deep *continuous* GPD tails with a gate: Read (Wilson 2022 DEMM §4) Bernoulli + truncated lognormal below a threshold + GPD above; Read (Wang 2023 DEMMA) the threshold-free reparameterisation.
- **(3) Robust:** **mixed.** For: exact inverse-CDF sampling (DGPD: Y = ⌈σ((U^(−ξ) − 1)/ξ)⌉), closed-form log-pmf via log-survival differences, and the right tail shape. Against:
  - (a) ξ must be constrained. Read (Wilson 2022 §4.3, eqs 16–19): DEMM forces ξ < 1 with a shifted softplus and a gated threshold so the mean exists; for ξ ≥ 1 the mean and the CRPS are infinite.
  - (b) Heavy-tailed parametric heads overfit large values and sample absurd ones. Read (Huang 2023 §4.3): Bernoulli–GEV "CDFs… become flattened… the heavy tails can lead to unrealistically large values and overly wide ensemble spreads".
  - (c) With ξ ≈ 0.8 the variance is infinite. Inferred: one sampled draw fed back autoregressively can be orders of magnitude out of range. This is our known bloom/explosion route (memory: C-113 feedback), so a heavy-tailed body raises the rollout risk that sample-feedback (ADR-070) was built around.
  - (d) ξ is notoriously hard to estimate per cell. Inferred: the earlier finding "ξ state-invariant" argues for a **global or regional ξ** and per-cell σ, κ.

## 6. Beta-NB, NB-P / generalised NB, NB mixtures
- **Beta-NB:** NB with a beta-distributed success probability; pmf tail ~ y^(−(α+1)), so ξ = 1/α, a **genuinely heavy discrete tail** (Not in library, from knowledge: Wang 2011, doi:10.1016/j.jspi.2010.09.020). It is not in the library as a count model; Grün 2022 and Greve 2022 use it only as a prior on the number of mixture components (Read via full-text search hit, context not studied). Zero-truncating it brings back a normaliser. A shifted BNB (1 + BNB) avoids it (Inferred).
  - (1) proper; parameters weakly identified when α is large.
  - (2) no deep forecasting use found.
  - (3) the pmf is lgamma/lbeta-based, which is stable; sampling is exact (Beta → NB).
- **NB-P** (Var = μ + αμ^P; Greene 2008, doi:10.1016/j.econlet.2007.10.015, Not in library) and **generalised Poisson / COM-Poisson:** they change the variance function, not the tail class. The tail stays exponential, so they **do not address ξ ≈ 0.8** (Inferred).
- **NB mixtures:** Read (Long 2023 §2) "We also examine the negative binomial mixtures". Our repo has `mixture_nb`. A finite mixture of exponential tails is still exponential (Inferred). It can bend the middle, not the far tail.

## 7. Tweedie (contrast)
- **What:** compound Poisson–gamma, 1 < ρ < 2, P(Y=0) = exp(−μ^(2−ρ)/(φ(2−ρ))).
- Read (Damato 2026 §2.4): "Unlike the HSNB, all distributional parameters affect both the probability in zero and the density of the positive demand"; continuous positive part. Read (Table 4): best head at sQL0.99 on 4/5 datasets (e.g. UCI −0.97). Read (Fig. 3 caption): LightGBM-Tweedie had "numerical failures" on M5. Read (Gao 2023/2024): a zero-inflated Tweedie GNN, which applies zeros twice, the very pattern we are removing.
- **Verdict (Inferred):** **excluded** by "the body makes no zeros". Its zero mass is fixed by (μ, φ, ρ) and cannot be switched off. Used whole instead of a hurdle, it would replace the gate, which contradicts the decision that the gate owns zero vs non-zero. Its gamma-tailed positive part is also ξ = 0. One discrepancy: library claim C-579 says Tweedie is best at "q=0.9"; the paper (Table 4) says q = 0.99.

## 8. Intermittent demand (Croston, deep renewal)
- Read (Turkmen 2020 §Models, App. S1): sizes and intervals both on {1,2,…} via **shifted** Poisson/geometric/NB, the same construction as section 2.
- Read (Table 8): "flexible demand size distribution… do not result in improved forecasts across data sets" (P50 0.952 better, P90 1.092 worse than the static geometric–Poisson baseline). Only the RNN helps.
- Read (App. S3): with sample-fed EWMA updates, sizes converge to 1 a.s.
- Read (Musat 2026 Table 1): Croston was the best classical baseline on their data.
- Inferred: intermittent-demand practice uses **shifted**, not truncated, size laws, mainly because they are simple and stable. It gives no evidence on heavy tails.

---

## Ranked answers

### Criterion 1: most principled
1. **Discrete EGPD** (threshold-free, EVT-justified tail, smooth body; discretisation by CDF differences needs no normaliser).
2. **Discrete GPD / generalised Zipf**: EVT tail, but the body near 1–10 is poorly modelled without κ.
3. **ZTNB**: the textbook hurdle count part; exact factorisation, but counterfactual parameters.
4. ZT Poisson–lognormal / PIG (sound mixed-Poisson origin; intractable pmf).
5. Discretised gamma / lognormal (proper, but continuous models of a count).
6. Shifted NB (proper and identifiable, but ad hoc).
7. Beta-NB (proper, heavy tail, weak identifiability).
8. NB-P / NB mixtures.

Tweedie is excluded by the no-zeros decision.

### Criterion 2: most state of the art (deep, 2018+)
1. **Shifted NB / HSNB** (Damato 2026: first neural use, benchmarked on 5 datasets).
2. **ZTNB** (Musat 2026 deep hurdle; Bodentien 2024 in the VIEWS challenge).
3. **Bernoulli–gamma / Bernoulli–lognormal** (deep downscaling standard: Baño-Medina 2020, Vandal 2018, Zhang 2025).
4. **Gate + lognormal + GPD tail** (Wilson 2022 DEMM, Wang 2023 DEMMA) and **neural EGPD** (Cisneros 2024, continuous).
5. Discrete EGPD (Ahmad et al., GAM regression, not yet deep).

Tweedie heads (Damato 2026) are state of the art but excluded.

### Criterion 3: most robust in practice
1. **Shifted NB**: no normaliser; mean directly parameterised; m → 1 and θ → 0 are both benign; exact sampler. Weakness: light tail.
2. **Discretised gamma** (Huang 2023: most robust over 18k cells). Weaknesses: light tail; torch has no gradient for the shape in `gammainc`.
3. **Discretised lognormal**: easy log-space CDF; heavier body tail, still under-covers our extremes (memory note, 6–369×).
4. **Discrete (E)GPD with a constrained, shared ξ < 1**: right tail; exact sampler; risk of absurd samples fed back in rollout (Huang 2023 GEV; Inferred for our feedback).
5. ZT-PLN / PIG (quadrature, normaliser).
6. **ZTNB**: last. θ → 0 explosion (Checked: μ=0.1, θ=3.6e-6 → E=2,715), sampler failure, already observed in our repo.

### Synthesis (Inferred, not a paper's finding)
No single published family is first on all three criteria. The pattern the evidence supports is a **positive part parameterised directly on y ≥ 1** (shift or ⌈·⌉, never 1/(1−P0)) with a **separate tail parameter**:
- a shifted NB if robustness comes first;
- a discrete EGPD with ξ shared globally or regionally and constrained below 1 if the ξ ≈ 0.8 tail is the target.

The second is untested in deep autoregressive rollout anywhere I found. Wilson 2022 and Cisneros 2024 are the nearest precedents, and both are one-step and continuous.

---

## Papers missing from the library (fetch these)
| Paper | Why | ID |
|---|---|---|
| Ahmad, Gaetan & Naveau, "An extended generalized Pareto regression model for count data" | discrete EGPD regression; the main candidate | arXiv 2210.15253 |
| Ahmad & Arshad, "New flexible versions of extended GPD for count data" | discrete EGPD variants | arXiv 2409.18719 |
| Hitz, Davis & Samorodnitsky, "Discrete Extremes" | DGPD, generalised Zipf | arXiv 1707.05033; doi:10.6339/24-jds1120 |
| Naveau, Huser, Ribereau & Hannart 2016, WRR | EGPD | doi:10.1002/2015WR018552 |
| Cisneros, Richards, Dahal, Lombardo & Huser 2024, Spatial Statistics | deep (graph CNN) + EGPD, monthly, gridded | arXiv 2308.14547 |
| Baño-Medina, Manzanas & Gutiérrez 2020, GMD | deep Bernoulli–gamma downscaling | doi:10.5194/gmd-13-2109-2020 |
| Vandal et al. 2018, KDD | Bernoulli–lognormal Bayesian DL | arXiv 1802.04742 |
| Feng 2021, J. Stat. Distrib. Appl. | origin of HSNB | doi:10.1186/s40488-021-00121-4 |
| Snyder, Ord & Beaumont 2012, IJF | hurdle shifted Poisson | doi:10.1016/j.ijforecast.2011.03.009 |
| Duan, Manning, Morris & Newhouse 1983, JBES | the two-part model itself | doi:10.1080/07350015.1983.10509339 |
| Shimura 2012, Extremes | discretisation keeps the domain of attraction | doi:10.1007/s10687-011-0137-7 |
| Krishna & Pundir 2009, Stat. Methodol. | discrete Pareto | doi:10.1016/j.stamet.2008.07.001 |
| Buddana & Kozubowski 2014, Econ. Quality Control | discrete Pareto | doi:10.1515/eqc-2014-0014 |
| Prieto, Gómez-Déniz & Sarabia 2014, Accid. Anal. Prev. | DGPD regression | doi:10.1016/j.aap.2014.05.005 |
| Bulmer 1974, Biometrics | (truncated) Poisson–lognormal | doi:10.2307/2529621 |
| Dean, Lawless & Willmot 1989, Can. J. Stat. | Poisson–inverse-Gaussian regression | doi:10.2307/3314846 |
| Wang 2011, J. Stat. Plan. Inference | beta-negative binomial | doi:10.1016/j.jspi.2010.09.020 |
| Greene 2008, Econ. Letters | NB-P | doi:10.1016/j.econlet.2007.10.015 |
| Cannon 2008 (already in `incoming/deephud/hydr-2008jhm960_1.pdf`) | ingest it | doi:10.1175/2008JHM960.1 |

Library-hygiene notes: `Damato2025_IntermittentLocalVsGlobal` is arXiv 2601.14031 (2026). Claim C-579 misstates the quantile (0.9 vs the paper's 0.99).
