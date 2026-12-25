# Definition of done

A part is done only when every line is true and can be checked by someone else. "Mostly" is not done.

## Part 1. Examine the measures

- [x] `PREREGISTRATION_1.md` and the exam code were committed and pushed before the exam ran. The freeze commit is in `LOG.md`.
- [x] An independent reader checked both before the freeze. Each finding is fixed or answered in `LOG.md`.
- [x] Every measure and every wrong forecast has a test with a known answer, and each test was seen to fail when
      the code it guards was broken.
- [x] Controls C1 to C4 passed, or the exam is declared VOID.
- [x] The result table has every combination: 3 types, 6 forecast months, 2 sources, 2 kinds of reality, all measures,
      all wrong forecasts, weak and strong. No gap; a missing value is an error.
- [x] The rule of section 8 was applied by code, and its output is committed.
- [x] Each prediction P1 to P8 is marked right or wrong.
- [x] Simon has one table: for each type and level, which errors the chosen measures see, and which nobody sees.
- [ ] Simon has accepted the closed list of measures (stop 1).

## Part 2. One page with the numbers

- [ ] Uses only measures on the closed list, in types and levels that are judgeable.
- [ ] Every number names forecast (network chance, delivered, reference), type, month, level and test period.
- [ ] sb, ns, os and months 1, 18, 36 are all there, both test periods, never averaged together.
- [ ] Every number is produced by a committed script from saved files, and a second run gives the same page.
- [ ] Five numbers picked at random were recomputed by an independent route and agree.
- [ ] Every earlier statement about calibration that is still relied on is listed as holds, wrong or cannot tell.
- [ ] Simon has read and accepted the page (stop 2).
- [ ] The FAO and models sessions have the page and have confirmed that they will quote it.

## Part 3. The verdict on the scaling

- [ ] `PREREGISTRATION_3.md`, with "clearly better" in numbers, was committed before the comparison ran.
- [ ] The simulation showed whether the comparison can tell a stable correction from a changing one. If it cannot,
      the verdict is "cannot tell" and no real numbers are used to argue otherwise.
- [ ] All four forecasts were scored in both directions, for all six parts.
- [ ] Each of the six parts has one verdict from the table in `PLAN.md`, given by code.
- [ ] For each part that is worth continuing: whether it beats the cell's last 36 months and the 12-month mean.
- [ ] Simon has chosen: stop, drop the threshold only, or a proper test (stop 3).

## The whole plan

- [ ] Simon can answer two questions from one page each: which measures do we trust, and is the scaling a dead end?
- [ ] What was learned, including what went wrong, is in the evaluation document.
- [ ] Issues #847, #851 to #855 and PR #859 are closed or updated to match the outcome.
- [ ] No open question is left that is not written in a tracked issue.
