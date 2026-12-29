# The five rehearsals (40 lessons each, seed 42), read 30 December 2026

Run by the views-models session on one rented machine. Files:
`views-models/reports/2026-12-29_normalisation_battery/phase1a/`. Read with `reading/read_log.py
--last 10`, by section 6 of `PREREGISTRATION.md`.

**A rehearsal shows that an arm runs. It is 40 of 300 lessons and one seed, and these are training
losses on windows. It says nothing about the size of the forecasts, so nothing here answers the
battery's question.**

## The signs

All five runs finished. No loss was "not a number" (sign 1). No arm had more than 1.5 times the
loss of its comparison arm (sign 3).

Body loss over lessons 31 to 40, as a multiple of the loss of the best single number per window:

| arm | sb | ns | os |
|---|---|---|---|
| B (`mse_identity_point`, `batch`) | 3.07 | 9.96 | 7.63 |
| F (`mse_identity_point`, `fixed`) | 1.00 | 1.61 | 2.14 |
| X (`mse_identity_point`, `none`) | 0.85 | 1.35 | 1.35 |
| T (`mse_softplus_point`, `batch`) | 0.93 | 3.61 | 1.45 |
| Tx (`mse_softplus_point`, `none`) | 1.03 | 1.01 | 1.01 |

**Sign 2 is dropped for every arm.** Arm B shows it (3.07, limit 0.9), and section 6 says what
follows then. The reason section 6 gives (quiet late windows) does not describe what happened: B is
far above the single number, not just level with it, and its loss was still falling at lesson 40
(sb 71 at lesson 31, 48 at lesson 39). The rule is applied as written all the same.

## To watch in the 300-lesson runs

- **Tx** is within 3% of the best single number in all three types. That is what a body that says
  almost the same number everywhere would give. I have not looked at its forecasts, so this is a
  suspicion. Sign 6 is the check for it, on the finished model.
- Without batch normalisation (X, F) the loss fell faster than with it (B) in all three types.
  Seen after the fact; not one of the registered comparisons.

## The predictions of section 9

"No arm of B, F, X shows a sign": wrong for the rehearsal, because B shows sign 2. The prediction
is marked again on the 300-lesson runs.

## The other two checks

- The faster reader (af11d88) gives the same 13 files as the earlier one on run B of 24 December:
  0 differ. It took 321 s instead of 739 s.
- The recomputed averages (arm B') ran on the rehearsal model of arm B for one start month: three
  variants, each passed its own check, 357 s. The infinite values in its log are gate chances of
  exactly 0 or 1; a point body's output is written without a logarithm.

## Time

The training loop took 27.5 to 28.1 minutes for 40 lessons in the four arms looked at (B, F, X,
Tx). At that speed 300 lessons take about 3.5 hours (estimated). F's longer total (2,166 s against
about 1,800 s) was spent outside the training loop.
