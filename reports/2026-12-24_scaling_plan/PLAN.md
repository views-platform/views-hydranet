# Scaling the three gates and three bodies of the NB model: plan

Epic #847. Written 2026-12-24, while the two runs of views-models#840 train. No forecast of those
runs has been read. This replaces `reports/2026-12-23_two_step_correction/PLAN.md`: its design was
built up piece by piece, and every number behind it came from an outdated file of recorded deaths.

Choices marked **[S]** were made by the session and need Simon's yes.

## 1. The question

Can the finished forecast be made better calibrated by scaling each gate and each body, without
retraining? "Better" is judged for each type and each forecast month on its own.

## 2. The model of the correction

A cell's deaths are written as two parts, as in the hurdle model (Cragg 1971, section 2; Mullahy
1986, section 2). The likelihood splits into one factor per part, so each is fitted on its own data:

- **gate:** the chance `p` of any deaths. Fitted on all cells.
- **body:** the size, given that there are deaths. Fitted on cells that had deaths.

All six parts (gate and body, for sb, ns and os) get the same form: a shift and a stretch.

    gate:  logit p' = logit p + a + b * (logit p - centre)
    body:  log m'   = log m   + c + d * (log m   - centre)      m = the cell's typical size

`a = b = c = d = 0` is "no change". The gate form is Platt scaling, as Fritz et al. 2024 (section 2)
use on a conflict model. The body form is the linear regression correction of Gneiting et al. 2005
(section 2), on the log scale. As there, the spread of a cell's draws around `m` also gets one
factor `k` **[S]**; `k = 1` is "no change".

**The gate is then used as a probability.** A draw has deaths with chance `p'`. The 0.20 threshold
is not used. Simon agreed to this on 2026-12-23.

**The size of a draw** comes from the body's own distribution in that cell given that it is above 0,
rebuilt from the recorded `mu` and `theta`, then scaled. No cell needs a borrowed or invented size.

## 3. Weak or strong: the data decide

Coefficients are fitted per type and month, then partially pooled (Gelman & Hill 2007, chapter 12;
Efron & Morris 1975):

1. months of one part are pulled towards that part's average, by as much as their noise says;
2. that average is pulled towards "no change", with prior standard deviation 1 **[S]**.

Types are never pooled with each other, and gates never with bodies. Every part is scaled; a part
that is right already gets a scaling close to "no change".

Noise is measured by resampling forecast origins, not cells. With 13 origins such errors come out
too small (Cameron & Miller 2015, section VI), so they are reported with that warning.

## 4. Test on made-up data (`simulate_strength.py`, run 2026-12-24)

| part | true shift, stretch | found | loss, no scaling | loss, scaled | best possible |
|---|---|---|---|---|---|
| gate, right already | 0.00, 0.00 | +0.01, -0.01 | 0.3749 | 0.3749 | 0.3749 |
| gate, weak | -0.30, +0.05 | -0.28, +0.04 | 0.3393 | 0.3359 | 0.3359 |
| gate, strong | -1.20, +0.40 | -1.17, +0.38 | 0.2733 | 0.2448 | 0.2446 |
| body, right already | 0.00, 0.00 | -0.00, +0.01 | 1.4838 | 1.4839 | 1.4838 |
| body, weak | +0.20, +0.05 | +0.19, +0.05 | 1.5211 | 1.4789 | 1.4777 |
| body, strong | +0.90, +0.30 | +0.92, +0.31 | 2.4205 | 1.4810 | 1.4793 |

The method finds the strength itself. The simulation assumes that the error really is a shift and a
stretch. Whether that holds for the real model is checked by the reliability curves of section 6.

## 5. No leakage

- Fit on run A, calibration: forecasts of 457-504 by a model trained on 121-456.
- Test on run B, validation: forecasts of 505-552 by a model trained on 121-504. Everything the fit
  used was known by month 504.
- Within run A, a check that uses only outcomes known at each forecast date.
- The fits, the thresholds of section 6 and this plan are committed before run B's outcomes are
  read. Run B is scored once.
- Both runs use the recorded deaths they downloaded themselves (store v1.27.0, 65a6add4). The scoring
  script reads the file from the run's own folder and stops if the event counts differ from the
  ones the run logged.

## 6. Evaluation

Taken from `reports/2026-09-30_evaluation_learning_report.md`; the section is given in brackets.
Every score is per type and per forecast month (1, 6, 12, 18, 24, 36 in the text, all 36 in the
files), with each origin kept.

**Levels.** Any deaths, and the 50th, 80th and 95th percentile of the non-zero cell-months of each
type [9e X2]. The percentiles come from the fit period, not from the months being scored.

| question | score |
|---|---|
| Does it find the cells? | chance-corrected AP at each level [2.2, 9e X2]. Always beside the gate's own AP |
| Is the whole distribution good? | threshold-weighted CRPS from each level up (Gneiting & Ranjan 2011, eq. 14), plus the share of the score that the largest cells carry [9b L1] |
| Do the stated chances come true? | reliability curves and the MCB, DSC and UNC parts at each level, against a noise floor [9c N4, N11] |
| Can it tell a larger event from a smaller one? | the resolution curve, and the ratio at which it is right 7 times in 10 [9c N7, 9e X3] |
| Does it fire as often as reality, and at the right size? | activation ratio and median size ratio [2.4] |

**Not used as evidence:** pooled CRPS alone, and forecast ÷ recorded totals. Totals are printed only
beside the two ratios above, because errors in them cancel [3.2].

CRPS is not split by what was observed (Lerch et al. 2017): the threshold-weighted form is proper,
scoring only the cells that had deaths is not.

**References:** the unscaled forecast, persistence, the 12-month mean, and conflictology, all with 16
draws where they have draws [5.2].

**Noise.** Differences are paired by origin, with the interval from resampling origins. One seed per
run: nothing here says how much another seed would change.

## 7. What can and cannot improve

- A scaling keeps the order of cells within a part. The gate's own AP, and the body's own
  ordering, cannot change. That is checked, not assumed.
- The AP of the combined forecast at the 50th percentile and above can change, because the balance
  between chance and size changes.
- The calibration part (MCB) should improve. The discrimination part (DSC) of each part alone
  cannot.

## 8. When the scaling counts as working **[S]**

For one type, on run B, in most of the 36 months:

1. threshold-weighted CRPS is lower than unscaled at the 50th and 80th percentile; and
2. AP is not lower than unscaled at any level, beyond the noise; and
3. the calibration part is lower for any deaths.

The three types get separate verdicts. The 95th percentile is reported but does not decide, because
it rests on a few events a month [9e X2].

## 9. Order of work

1. Score the unscaled forecast of run A with section 6. Simon sees it.
2. Fit the six scalings on run A; show the curves, the coefficients and the leak-free check.
3. Commit the fits. Score run B once. Report every type, month and level, whatever it shows.

## 10. Settled on the calibration run, before any fit (2026-12-24)

Simon said yes to fitting ("please proceed") and to the rule of section 8. No outcome of run B has
been read.

**What is scaled in the body.** Section 2 left "the cell's typical size" open and assumed the size
given deaths. On run A, in cells with deaths, the body's mean `mu` orders recorded sizes better than
the mean given deaths (rank correlation, median over 13 origins):

| type | month | `mu` | mean given deaths |
|---|---|---|---|
| sb | 1 / 18 / 36 | 0.49 / 0.41 / 0.16 | 0.38 / 0.23 / 0.12 |
| ns | 1 / 18 / 36 | 0.39 / 0.30 / 0.26 | 0.25 / 0.01 / 0.07 |
| os | 1 / 18 / 36 | 0.23 / 0.13 / 0.00 | 0.14 / 0.01 / 0.09 |

So the body's own two numbers are scaled, and the size stays in the body's own family:

    log mu'    = log mu + c + d * (log mu - centre)
    log theta' = log theta + k
    size given deaths ~ zero-truncated NB(mu', theta')

`c = d = k = 0` is "no change". Fitted by maximum likelihood on cells with deaths, averaging the
likelihood over the 16 draws' own `mu` and `theta`. `k` takes the place of the spread factor.

**The gate** is fitted on its average over the 16 draws, the number scored as "gate". Every draw of
a cell then has deaths with the same scaled chance. Months are drawn independently, so only
single months may be read from the scaled draws, not a path through the 36 months.

**Arms**, so that each change can be seen on its own:

1. the forecast as delivered;
2. recomposed: the gate used as a chance and the size from the truncated body, nothing scaled;
3. gate scaled: as 2, with the scaled gate;
4. scaled: as 3, with the scaled body. This is the arm the rule of section 8 judges.

**The check inside run A.** Each origin from 338 on is corrected with fits that use only outcomes
known by then. A forecast month without its own pairs takes the part's average, which is what
partial pooling gives it.

**The prior of a body fit.** The first fit on run A sent the os body to a shift of -12 and a spread of
-12. For very uneven sizes `mu` and `theta` can fall together without end while the distribution
hardly changes, so the data do not decide. Each month's body fit now has the same prior around "no
change" as the average (standard deviation 1). Where the data do decide it has almost no weight.

## 11. The check inside run A (2026-12-24)

Ten origins (338-347), each corrected with outcomes known by its own date. Rows:
`run_A/check_rows.csv`, fits `run_A/check_fits.json`, exact AP `run_A/check_exact_ap.csv`.

- **Calibration of the chances improves.** sb and ns fire about as often as reality.
- **AP of 16 random draws falls,** also where the order of the chances is unchanged. With the gate
  used as a chance, thousands of quiet cells get one draw above 0 by luck, and the mean of 16 draws
  cannot tell them from cells with a real chance.
- **AP from the exact chances rises** against the delivered forecast read the same way. Nearly all
  of that comes from dropping the 0.20 threshold (arm 2); the scaling itself keeps the order of the
  gate, as section 7 says.
- **CRPS** (its fair form does not depend on the number of draws) improves for sb and ns and does
  not improve for os.

**Settled with Simon on 2026-12-24:** AP ranks the cells by the forecast's chance of reaching the
level: the share of the 16 draws at or above it. The falling AP came from ranking by the mean of the
draws, where one lucky large draw lifts a quiet cell to the top. Ranked by chance, the scaled
forecast is better than delivered in 24 of 36 comparisons with 16 draws and worse in 1 (3 types, 4
levels, months 1, 18 and 36).

## 12. Frozen before run B is read (2026-12-24)

- **Fits:** `fits_frozen.json`, on all of run A, outcomes up to month 504.
- **Rule:** `verdict.py`. For one type, each condition must hold in more than half of the 36 months:
  1. CRPS from the level up is lower, on average over the 13 origins, at the 50th percentile, and
     at the 80th;
  2. AP, ranked by chance from 16 draws, is not lower beyond the noise at any level that month;
  3. MCB of the chance of any deaths is lower, on average over the origins.
- **Reported beside it, not deciding:** the exact AP, the size calibration given deaths
  (`size_calibration.py`), activation and size ratios, the resolution curve, and all references.
- **Levels** for run B come from months 457-504.
- **What the check inside run A suggests:** sb and ns work, os does not (its CRPS did not improve and
  its gate was already within the noise).
- Run B is scored once. Nothing is refitted afterwards.
