# ruff: noqa: E501  (post-hoc analysis script, not package code)
"""POST-HOC (Simon, 2026-12-05): aggregate cell-months to country-months and compare how the count
model and the ranker rank countries. A ranker score has no units, so a SUM over cells is arbitrary for
it. Primary aggregation: the MAX over a country's cells, which does not depend on the score's scale
(max f(x) = f(max x) for any increasing f), so it treats both models alike. Secondary: the SUM (fair
for the count model only). Truth: the country's summed deaths. Scored per month among countries with
deaths: Harrell's C (metriclab's), and Spearman between the two models' country rankings over all
countries. Cells missing from the country file (76, no deaths in the window) are dropped."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from deep_battery import HIST, MONTHS, TARGETS, load  # noqa: E402
from battery_lib import harrell_c  # noqa: E402


def main(out):
    cells, truth, scores = load()
    cc = pd.read_parquet(HIST, columns=["priogrid_id", "country_iso_a3"]).drop_duplicates("priogrid_id").set_index("priogrid_id")["country_iso_a3"]
    ctry = cc.reindex(cells).to_numpy()
    keep = pd.notna(ctry)
    codes, idx = np.unique(ctry[keep], return_inverse=True)
    def agg(v, how):
        s = pd.Series(v[keep]).groupby(idx)
        return (s.max() if how == "max" else s.sum()).reindex(range(len(codes))).to_numpy()
    rows, ranks = [], []
    for (arm, seed, tg, col), X in scores.items():
        for i, m in enumerate(MONTHS):
            yc = agg(truth[tg][i], "sum")
            act = yc > 0
            for how in ("max", "sum"):
                xc = agg(X[i], how)
                rows.append(dict(arm=arm, seed=seed, target=tg, column=col, month=m, how=how, n_countries=int(act.sum()), C=harrell_c(yc[act], xc[act])))
                if how == "max":
                    r = stats.rankdata(-xc)
                    ranks.append(pd.DataFrame(dict(arm=arm, seed=seed, target=tg, column=col, month=m, country=codes, rank=r, deaths=yc)))
    pd.DataFrame(rows).to_csv(Path(out) / "country_C_months.csv", index=False)
    pd.concat(ranks).to_csv(Path(out) / "country_ranks_months.csv.gz", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
