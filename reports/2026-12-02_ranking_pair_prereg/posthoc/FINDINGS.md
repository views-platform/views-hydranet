# #729 post-hoc battery: is the ranker worth building on? (2026-12-05)

POST-HOC, NOT PRE-REGISTERED. Asked for by Simon on 2026-12-05 after the frozen result
("throw everything at it"). About 20 measures × 3 targets were computed, so single differences can be
chance. A difference is called consistent here only when all 4 seed pairs agree in sign (or 11+ of
13 months). Step 1, calibration months 457–469, 9 models (ranker seed 43 failed), plus two baselines
from observed deaths: last month (`persist1`) and the 12-month mean (`mean12`).

Scripts: `metriclab_battery_run.py` (metriclab's validated ranking metrics, imported unchanged),
`deep_battery.py` (occurrence, onset, tail, spatial, structure, stability, likeness), `dsc_iso.py`
(order-only discrimination on the deaths scale, Arnold et al. 2024). Outputs: the `*.csv` files here.

## Findings (all checked on these files)
1. **Ordering cells with deaths by size: no difference** (C, and metriclab's valid AP25/M3 measures).
   Neither model beats the 12-month mean on C (ns: mean12 0.694; ranker 0.681; count 0.673).
2. **Finding where deaths occur, over all cells: ranker body better than count body**, 4/4 pairs on
   every target (chance-corrected AP: sb +0.011, ns +0.015, os +0.027; ROC-AUC os 0.983 vs 0.903).
   The ranker body is level with its own gate; the count body is WORSE than its own gate.
   Same for **onset** (cells with no deaths in the past 12 months): ranker +0.005 to +0.011, 4/4 pairs,
   but every model is weak at onset (chance-corrected AP 0.02–0.04).
3. **Seed stability: the ranker's map is far more reproducible.** Spearman between two seeds' body maps,
   all cells: ranker 0.79 (all targets); count model 0.12–0.31. The two agree on the hot spots (80–91%
   of the top-N cells shared) and disagree on the quiet background, where the count body's order is
   mostly seed noise.
4. **Largest events: last month's deaths beats both models.** AP for 100+ deaths: sb persist1 0.41,
   ranker 0.36, count 0.33; ns persist1 0.47 vs ~0.30. Order information on the deaths scale
   (isotonic, in-sample, share of variance): sb persist1 0.55, count body 0.47, ranker body 0.44
   (count better, 4/4 pairs); ns persist1 0.52 vs 0.37/0.37; os ranker 0.15 vs count 0.14 (4/4).
5. **Spatial pattern (Fractions Skill Score, frequency-matched):** ranker slightly better on sb and os
   (13/13 months at the 9-cell window; +0.006, +0.015), not on ns. Both models beat both baselines.
6. **Do the maps look like reality?** No, for either model: the forecast area forms fewer, larger
   clusters than the observed map (sb: 47–54 clusters of 6–7 cells vs 86 observed of 3.8). The ranker
   is a little closer on sb (+7 clusters, 4/4) and os, a little further on ns.

## Limits
Post-hoc, many measures; one window; step 1 only; 4 vs 5 seeds. AP over all cells, FSS, distances and
clusters were not through metriclab's validity tests. The isotonic measure is fitted in-sample.
Baselines' top-N areas break ties by cell order, so their distance and cluster numbers are not fair.
