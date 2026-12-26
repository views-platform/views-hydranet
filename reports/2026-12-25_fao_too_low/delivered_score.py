"""Score the delivered draws of one run and the two simple references; no correction is fitted.

    python delivered_score.py <run> <truth.parquet> <rows.csv> <folder of run_correction.py>

The last argument is reports/2026-12-23_two_step_correction on branch story/851-runner.
"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[4])
import run_correction as rc  # noqa: E402

skip = {name: "not fitted" for name in ("chance", "a", "b", "c")}
rows = []
for target in rc.TARGETS:
    f = rc.load(sys.argv[1], sys.argv[2], target)
    made, _ = rc.score_run(f, lambda month, step: (skip, np.array([])))
    rows += made
    pd.DataFrame(rows).to_csv(sys.argv[3], index=False)
print("done", len(rows))
