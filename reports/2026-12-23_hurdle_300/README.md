# Hurdle experiment after 300 lessons (views-models#828, 2026-12-23)

> **INVALID, 2026-12-24.** Every score in this folder was computed against an outdated file of
> recorded deaths (downloaded 2026-11-01, before the store was rebuilt on 2026-11-12). Do not use
> them. The current file is `views-models/reports/2026-12-23_hurdle_300/russet_lynx/data/raw/`.
> See the comment of 2026-12-24 on #847.

Scores of copper_kettle (NB body) at 300 lessons, its 40-lesson rehearsal, and persistence, all
from the evaluation merged in #846 (`reports/2026-12-22_hurdle_experiment/eval/` on development).
tidal_lantern and russet_lynx stopped at origin 335, month 6 (ADR-082), so they have no scores.

- `copper_kettle_300_rows.csv`, `copper_kettle_300_REPORT.md`: run_eval.py on the 300-lesson draws
  (body-mean files exist for origins 335-343 only; 344-347 were lost with the pod).
- `copper_kettle_40_rows.csv`: the same on the 40-lesson rehearsal.
- `persistence_rows.csv`: `persistence_eval.py`, the last known month repeated, scored by the same
  `score_origin` on the same cells and truth.
- `make_page.py` + `template.html`: build the report page (tables at steps 1/6/12/18/24/36 per
  type, median and range over origins, plus the three models' training plots).

    PYTHONPATH=<development>/reports/2026-12-22_hurdle_experiment/eval python persistence_eval.py \
        <run_folder> <views-models>/models/calm_lander/data/raw/calibration_datafactory_df.parquet out.csv
