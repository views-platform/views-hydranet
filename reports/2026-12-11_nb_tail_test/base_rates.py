# ruff: noqa: E501  (analysis script, not package code)
"""Check after step 4 (Simon 2026-12-12): are starts in quiet cells rarer in the test years than in training?

For each month m, quiet = no deaths in m-12..m-1, active = some. Start rate = share of quiet cells with
deaths at m; continuation rate = share of active cells with deaths at m. Training months 133-456
(121-456 minus the first 12, which have no 12-month history), test months 457-504. Complete data pull.
Usage: python base_rates.py <out.csv>
"""

import sys

import numpy as np
import pandas as pd

P = "/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-06_nb_realrun/calm/calm_sampler/raw/calibration_datafactory_df.parquet"
rows = []
for tg in ("sb", "ns", "os"):
    w = pd.read_parquet(P, columns=[f"lr_{tg}_best"]).reset_index().pivot(index="month_id", columns="priogrid_id", values=f"lr_{tg}_best")
    pos = (w.to_numpy() > 0)
    months = w.index.to_numpy()
    cs = np.vstack([np.zeros((1, pos.shape[1]), int), np.cumsum(pos, axis=0)])
    for i in range(12, len(months)):
        act = (cs[i] - cs[i - 12]) > 0
        rows.append(dict(target=tg, month=months[i], n_quiet=int((~act).sum()), starts=int((pos[i] & ~act).sum()),
                         n_active=int(act.sum()), continues=int((pos[i] & act).sum())))
d = pd.DataFrame(rows)
d.to_csv(sys.argv[1], index=False)
d["period"] = np.where(d.month <= 456, "train 133-456", "test 457-504")
d["year"] = 1980 + (d.month - 1) // 12
g = d.groupby(["target", "period"])[["starts", "n_quiet", "continues", "n_active"]].sum()
g["start_rate_per_10k"] = 1e4 * g.starts / g.n_quiet
g["cont_rate"] = g.continues / g.n_active
print(g[["start_rate_per_10k", "cont_rate", "n_active"]].round(4).to_string())
y = d.groupby(["target", "year"])[["starts", "n_quiet", "continues", "n_active"]].sum()
y["start_per_10k"] = (1e4 * y.starts / y.n_quiet).round(2)
y["cont"] = (y.continues / y.n_active).round(3)
print(y[["start_per_10k", "cont"]].unstack("target").loc[1990:].to_string())
