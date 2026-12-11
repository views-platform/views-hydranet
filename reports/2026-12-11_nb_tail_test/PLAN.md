# NB tail test, step 1: can ANY negative binomial produce the large events we observe? (exploratory, soft)

**Status:** written 2026-12-11 before the script ran. Simon said yes to running step 1 (2026-12-11). Exploratory, not reported anywhere; changes are recorded here with date and reason.

**Changes:** none yet.

## Question
The NB forecasts put too little probability on large events. Is that because the NB family cannot have a heavy enough tail, whatever its dispersion, or because the model's dispersion is wrong? Step 1 answers only the first part: it holds the model's mean fixed and searches over the dispersion.

## Data
- The NB body's exact mean `mu` at step 1 from E-2 (`reports/2026-12-06_nb_arm_prereg/scoring/cache/nb_seed{42..46}_step1.npz`), 5 seeds, 13 months 457–469, all 64,818 cells, sb/ns/os separately.
- Observed deaths for the same cells and months (E-1 truth).
- The body is trained on all cells (`body_supervision: 'all'`), so the NB is compared with deaths on all cells, zeros included. The gate is not used.

## Method
1. For each seed and target, sort the cell-months into 20 bins by `mu` (equal counts, on log mu).
2. In each bin, the model's own `mu` per cell is kept; the dispersion `theta` is one number per bin, searched over a grid from 1e-4 to 1e4 (log-spaced).
3. For each threshold t in {1, 3, 10, 30, 100, 300, 1000}, the expected number of cell-months with deaths ≥ t is Σ P(Y ≥ t | mu_i, theta), against the observed number.
4. Two readings per bin:
   - **best-likelihood theta:** the theta that maximises the NB log-likelihood; report observed/expected at each threshold;
   - **best-possible theta for the tail:** whether any theta on the grid brings expected ≥ observed at t = 100 and t = 1000 while keeping the expected number of zero cells within 10% of the observed.

## What would say "the family is the limit"
In the bins that hold the large events, no theta gets the expected count at t ≥ 100 up to the observed count without the expected zeros moving more than 10% from the observed zeros. If instead a theta exists that does both, the family is not the limit and step 2 (compare with the model's own theta) follows.

## What this cannot show
- Anything beyond step 1.
- Whether a different `mu` would fix it: `mu` is fixed at the model's value.
- Anything about the model's own theta (not saved; that is step 2).

## Result of step 1 as planned · 2026-12-11 · INCONCLUSIVE

Script `tail_test.py`, output `results_2026-12-11/grid.csv` (5 seeds × 3 targets × 20 bins × 41 theta values). All large events (≥ 100 deaths) fall in the top mu bin (sb, os) or the top few (ns).

- **Best-likelihood theta, pooled over bins, observed / expected cell-months:**
  - sb: about 1 up to 30 deaths; 0.45–2.9 at ≥ 300; 3–104 at ≥ 1000 (only 2 such cell-months);
  - ns: 1.2–2.4 at ≥ 100; 2.6–8.7 at ≥ 300;
  - os: the reverse, expected far above observed (0.04–0.12 at ≥ 100).
- **The planned criterion was too loose; a flaw in this plan.** "Expected zeros within 10% of observed zeros" allows about 3,800 cell-months of slack in a bin of 42,132 with about 38,000 zeros. That is almost as many as all the non-zero cell-months (about 4,100 in the sb top bin). Under it, sb and os look feasible in all 5 seeds; ns is not feasible at ≥ 100 in the top bin in 4 of 5 seeds.
- **With a strict version** (expected *non-zero* cell-months within 10% of observed), no theta works in the sb top bin even for the share of non-zero cells. With mu fixed, that bin's means are the problem before the tail is: the bin spans a wide range of mu.
- Reading: step 1 as designed cannot separate "the family is too light" from "the model's mu is off in the top bin". The sb/ns extreme events are underpredicted at the likelihood-best theta. os goes the other way.

## Change · 2026-12-11 · step 1b (Simon: "I just want a valid test")
Reason: step 1 could not separate the tail from the model's means (above). Step 1b: only the top 5% of cell-months by mu (where every large event sits), cut into 20 equal-count bins. In each bin, search a scale c on the model's mu (0.1–10, 21 values) and theta (41 values). Pass for a bin: some (c, theta) gives expected non-zero cell-months within 10% of observed AND expected counts ≥ observed at every threshold ≥ 100 that has events. A bin that fails means no NB following the model's ordering produces the observed tail there.

## Result of step 1b · 2026-12-11 · the NB family is NOT the limit at step 1
Every bin that holds events of ≥ 100 deaths (48 bin × seed × target cases) has some (scale, theta) that passes. With the model's own mean (scale 1), 14 of 48 pass. Passing theta values are small (sb 0.016–0.4, ns 0.006–0.16, os 0.0006–0.04), often with the mean scaled up (up to 10×). So an NB can produce the observed tail; the model's mean in the top cells and/or its theta are what fall short. Next: step 2, compare with the model's own theta.

## Change · 2026-12-11 · step 2 uses the delivered draws
Simon: yes to step 2. The model's theta is not saved (the dump holds mu and the gate only), and getting it exactly would mean changing views-hydranet and rerunning the models. Instead, from the 16 delivered step-1 draws per cell (the forecast's own predictive distribution, gate included, MC-dropout spread included):
(i) the forecast's expected number of cell-months ≥ t per top-5% bin (mean over the 16 draws) against the observed number;
(ii) the theta that best explains the draws per bin, with each cell's dumped gate and mu fixed: P(0) = 1 − g + g·p^theta, P(y > 0) = g·NB(y | mu, theta). Approximate: each draw comes from its own pass's mu and theta, not the 16-pass mean, which makes this theta lower (more dispersed) than the head's.

## Result of step 2 · 2026-12-11 · the shortfall is mostly level, not tail shape
Top 5% of cells by mu, step 1, 13 months, forecast count = mean over the 16 delivered draws (Checked):
- sb: observed / forecast cell-months ≥ 1: about 4,100 / 1,400–1,800; ≥ 10: 1,225 / 510–720; ≥ 100: 65 / 17–26; ≥ 300: 12 / 1–2.
- ns: ≥ 1: 2,500 / 280–620; ≥ 100: 51 / 4–15.
- os: ≥ 1: 1,070 / 130–240; ≥ 100: 4 / 2–6.
So the forecast is short by a similar factor at every threshold (sb about 2.5× at ≥ 1, about 3× at ≥ 100), worse only at the very top. The theta that best explains the draws is inside or above the range step 1b needed in most bins (sb 15 of 16, ns 12 of 18, os 14 of 14), i.e. not too dispersed and sometimes not dispersed enough. Reading: in the cells where conflict happens, the forecast says "something happens" far too rarely (the zero mass, #691); the tail shape is a smaller, second problem.

## Step 3 · 2026-12-11 · which distribution fits the positive deaths? (planned before running)
Simon: "yes start with test 1". Question: which family best describes deaths given deaths > 0, out of sample, conditioned on the model's forecast?
- **Data:** cell-months with y > 0 at steps 1, 18, 36; 13 origins; sb/ns/os; the conditioning value is the dumped NB mean mu (16-pass mean) of each of the 5 NB models (E-2), analysed per seed.
- **Groups:** 10 equal-count groups of log mu among the positive cell-months (10, not 20: os has about 1,250 positives per step, 20 groups would leave about 30 per group to fit).
- **Split:** fit on origins 1st, 3rd, ..., 13th (7 origins), score on the other 6. Alternating, so a trend over time does not favour one half.
- **Families, fitted by maximum likelihood per group (on the fit origins):** (a) zero-truncated NB (mu, theta); (b) shifted NB: y − 1 ~ NB(m, theta); (c) discretised lognormal truncated to y ≥ 1: P(y) ∝ Φ((ln(y+1) − m)/s) − Φ((ln y − m)/s); (d) discrete extended GPD (Naveau 2016 type 1, discretised as in Ahmad, Gaetan & Naveau): y − 1 has P(z) = G(z+1) − G(z), G(x) = [1 − (1 + ξx/σ)^(−1/ξ)]^κ, ξ > 0.
- **Read:** (1) held-out mean log score per family (summed over groups, divided by the number of test positives); the difference to the shifted NB, mean over 5 seeds and its seed range; a difference counts as consistent only if all 5 seeds agree in sign. (2) Tail: expected (sum over test cell-months of P(Y ≥ t)) vs observed counts at t = 10, 100, 1000.
- **What it cannot show:** how a retrained body would do. mu comes from a body trained with zeros, so the groups are imperfect; that is the same for all four families, so the comparison between families is fair, the absolute fit is not.

## Result of step 3 · 2026-12-11 · the NB family fits the positive deaths worst; the discretised lognormal best
Run as planned, no changes (`positive_family.py`, log `run_step3.log`, results `results_2026-12-11/step3/`). Checked before running: each family's probabilities sum to 1, tail functions equal direct sums, shifted NB wins on synthetic shifted-NB data.
- **Held-out mean log score per positive cell-month, minus the shifted NB's** (mean over 5 seeds; in brackets the seed range):
  - discretised lognormal: sb +0.023 / +0.030 / +0.135 (steps 1/18/36); ns +0.079 / +0.035 / +0.022; os +0.095 / +0.029 / +0.045. All 45 seed cases > 0.
  - discrete extended GPD: sb +0.025 / +0.031 / +0.130; ns +0.070 / +0.024 / +0.018; os +0.053 / +0.016 / +0.036. All 45 > 0.
  - zero-truncated NB: sb +0.005 / +0.017 / +0.029 (better than shifted NB); ns −0.025 / −0.001 / −0.016; os −0.022 / −0.031 / −0.063 (worse).
- **Lognormal vs extended GPD:** lognormal ahead in all seeds for ns and os at every step and sb step 36 (+0.004 to +0.043); sb steps 1 and 18 within ±0.006, sign not consistent.
- **Tail counts (test months, per seed):** observed ≥ 10: sb 560–640, ns 210–250, os 56–123; ≥ 100: sb 23–98, ns 13–28, os 1–11; ≥ 1000: sb 0–7. Expected / observed at ≥ 10: lognormal 0.87–1.09, extended GPD 0.95–1.17, shifted NB 1.06–1.44, truncated NB 1.00–1.43. At ≥ 100 the counts are too small to separate families (all between 0.1 and 4.8).
- **Fitted tail index of the extended GPD:** median per target and step 0.44–0.91; some groups above 1 (sb step 36 up to 2.6), where the distribution has no finite mean.
- Reading: the NB shape is the wrong shape for "how many, given at least one", at every step and target. The lognormal fits best or ties, with no infinite-mean risk. Shifted vs truncated NB is a toss-up (truncated better for sb, worse for ns/os).

## Step 4 · 2026-12-11 · can the gate's calibration be fixed after training? (planned before running)
Simon: "I want test 2 first as planned". Question: is the gate's error (3.4× too many conflict cells in quiet cells at step 1, too few in active cells later) a calibration error that a simple fit after training removes?
- **Data:** the dumped gate (16-pass mean) of the 5 NB models (E-2), steps 1/18/36, 13 origins, all cells, sb/ns/os; truth y > 0. State: "active" = any deaths in the 12 months before the origin, else "quiet" (as in the gate-overfire note).
- **Split:** fit on origins 1st, 3rd, ..., 13th; score on the other 6 (as step 3).
- **Three versions of the gate, per seed, target and step:** (a) raw gate; (b) one Platt fit: logit p' = a + b·logit g, fitted by maximum likelihood on all fit-origin cells; (c) Platt per state: separate (a, b) for active and quiet cells.
- **Read on test origins:** (1) binary log score and Brier score, all cells; (2) expected / observed non-zero cells, per state; (3) chance-corrected AP (`battery_lib.ap_star`, y ≥ 1, all cells), which (b) cannot change but (c) can, because it reorders quiet against active cells.
- **Reading rule:** if (c) brings both states within 20% of observed and improves the log score in all 5 seeds, the calibration error is fixable after training. If (c) beats (b) clearly, the error depends on the state, which is what separate start / continue logits would model.
- **What it cannot show:** whether start / continue logits trained inside the network would order cells better than this gate does. It only tests calibration.

## Result of step 4 · 2026-12-11 · the gate's calibration error is mostly fixable after training
Run as planned, no changes (`gate_recal.py`, log `run_step4.log`, results `results_2026-12-11/step4/gate_recal.csv`). Checked before running: the Platt fit recovers a = −1, b = 0.5 on synthetic data.
- **Expected / observed non-zero cells on the 6 test origins, active / quiet** (mean over 5 seeds):
  - raw gate: sb 1.05 / 3.84 (step 1), 0.80 / 2.08 (18), 0.98 / 0.89 (36); ns 0.77 / 2.30, 0.64 / 1.35, 0.58 / 0.78; os 1.14 / 2.31, 0.81 / 1.05, 0.78 / 0.78.
  - Platt per state: sb 0.98 / 1.22, 1.02 / 1.13, 1.06 / 0.92; ns 1.00 / 1.03, 0.97 / 1.20, 0.92 / 1.02; os 1.08 / 1.00, 0.99 / 0.81, 0.93 / 0.88.
- **Reading rule** (both states within 20% and log score better than raw in all seeds): met in 39 of 45 seed cases. Missed: sb step 1, quiet cells at 1.22 in all 5 seeds; ns step 18, one seed at 1.20.
- **Log score:** per-state Platt beats the raw gate in all 45 seed cases (sb step 1: 0.0104 → 0.0095, about 9%) and beats a single Platt fit in all 45 (smaller, 1–4%).
- **Ordering (chance-corrected AP, all cells):** per-state Platt changes it slightly: sb 0.686 → 0.690 (step 1), ns 0.501 → 0.516 (step 1); os step 36 0.120 → 0.120.
- **Fitted slopes:** b mostly 0.75–1.3; quiet cells get a lower intercept than active cells at sb step 1 in all 5 seeds (e.g. −1.46 vs −0.59 for seed 42).
- Reading: the over-firing in quiet cells is mostly a calibration offset by state; a two-number correction per state and step, fitted after training, removes most of it. That the per-state fit beats one fit in every seed says the error depends on the state, which separate start / continue logits would model; how much better they would ORDER cells this test cannot show (AP gain from state alone is small).
