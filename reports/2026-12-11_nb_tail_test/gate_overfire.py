# ruff: noqa: E501  (analysis script, not package code)
"""POST-HOC (Simon, 2026-12-11: "yes do the tests"). Does the NB models' gate over-fire over the horizon?

For the 5 NB models (E-2), steps 1/18/36, 13 origins, sb/ns/os:
  expected = sum of the dumped gate (16-pass average) = expected number of non-zero cells
  observed = number of cells with deaths > 0 in that month
Split by the cell's history in the 12 months before the origin: active (any deaths) vs quiet (none).
Reuses nb_horizon.nb_forecasts (which checks step 1 against the E-2 cache) and horizon.load_truth.

Usage: python gate_overfire.py <out.csv>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-07_ranker_horizon_prereg" / "scoring"))
import horizon  # noqa: E402
import nb_horizon  # noqa: E402

cells = horizon.cell_ids()
truth = horizon.load_truth(cells)
fc = nb_horizon.nb_forecasts(cells)
rows = []
for seed in horizon.SEED.values():
    for tg in horizon.TARGETS:
        w = truth[tg]
        for k in horizon.STEPS:
            g = fc[("nb_gate", seed, tg, k)]
            for o, f in enumerate(horizon.FIRST):
                y = w.loc[f + k - 1].to_numpy(float)
                active = (w.loc[f - 12:f - 1].to_numpy(float) > 0).any(axis=0)
                for grp, m in (("all", np.ones_like(active)), ("active", active), ("quiet", ~active)):
                    rows.append(dict(seed=seed, target=tg, step=k, origin=f, group=grp,
                                     expected=g[o, m].sum(), observed=int((y[m] > 0).sum())))
d = pd.DataFrame(rows)
d.to_csv(sys.argv[1], index=False)
s = d.groupby(["target", "step", "group"])[["expected", "observed"]].sum()
s["ratio"] = s.expected / s.observed
per_seed = d.groupby(["target", "step", "group", "seed"])[["expected", "observed"]].sum()
per_seed = (per_seed.expected / per_seed.observed).groupby(["target", "step", "group"]).agg(["min", "max"])
print((s.join(per_seed)).round(2).to_string())
