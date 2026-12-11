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
