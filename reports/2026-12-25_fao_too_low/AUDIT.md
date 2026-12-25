# Independent audit of the code, 2026-12-25

A reviewer without my reasoning audited `bodies.py`, `record_forecast2.py` and `compose2.py` at commit 38156b1: 83 deliberate
breaks of the code (53 noticed by the tests, 30 not), a read against views-hydranet v0.3.1, and numeric checks of its own.

**Found right:** the formulas of `bodies.py` (against 150-digit sums), the channel order the recorder assumes (against the package's own
draws), all ten arms of `compose2.py` (900 numbers per run against its own computation, worst difference 3e-12), month and cell
alignment, no leak of scored months into the forecast side.

**Found wrong or weak, and what was done:**

| finding | done |
|---|---|
| The package raises the body's mean and shape to 1e-6 before it draws; my code did not. 22 to 83% of cells have a shape below that. It overstated the plain hurdle's deaths (os in run A by about 3 times). | `NB.as_drawn`; both runs scored again (`compose2_on_*.csv`). Cells with deaths and the anchored deaths hardly move (checked on one start month per run). [Corrected 2026-12-25: that was by construction, not a check. Checked now on all 13 start months of both runs: the anchored ways have the same wins and the same broken limits in `choice2.txt` as in `choice.txt`; the plain hurdle's deaths fall, see RESULT_COMPOSE.md.] |
| Under soft_gate the check did not test that the recorded gate belongs to the draws. | The recorded gate is now compared with the gate the forecast writes out itself (`by_*`), everywhere. Passed on a real saved start month; fails on a wrong one. |
| The rule and threshold were typed by hand for the check and for the scoring; a threshold typed too low passed. | The recorder saves body, rule, threshold and gate-loss weight from the running model (`model.json`); the check reads them. |
| The recorder named the body by its number of channels; a truncated or lognormal body would have been recorded as NB. | Only `nb` and `mixture_nb`, by the model's own name; anything else is refused at the first month. |
| `compose2.py` accepted `threshold_gate:` without a number and scored it as soft; a network value of exactly 0 or 1 gave empty scores silently. | Both refused loudly. |
| 30 code breaks not noticed by the tests. | Tests added for each kind (levels between whole numbers, `take`, sizes at the end of the uniform, every refusal of the recorder, count, sizes, moved record, last type, last draw, origins of two digits, grid place, the stand-in for the package class). 10 breaks of the new guards tried by me afterwards: all noticed. |

**Left as it is, and said here:**
- `mu / (mu + theta)` loses digits when theta/mu is below about 1e-11 (0.35% at theta 1e-8, mu 1e7). With the floor at 1e-6 this needs mu above 1e5.
- `compose2.py` has no test file of its own; it was checked by the reviewer's reference computation and against `compose.py`.
- `compose2.py` assumes 16 trajectories (now checked), a gate-loss weight of 2 and data starting at month 121 (not checked).
- Small changes of the body pass the check on made-up runs (mean x1.25, shape x2). A real run has more cells with deaths, so the check is sharper there; how much was not measured.
- The grid place is right only for a 360 x 720 grid starting at 1, 1, which is what all FAO models use.
