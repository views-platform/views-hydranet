# ruff: noqa: E501  (post-hoc analysis script, not package code)
"""Post-hoc (NOT pre-registered): metriclab's ranking battery, imported unchanged, on the 9 #729 models."""

import sys

import pandas as pd

sys.path.insert(
    0,
    "/home/simon/Documents/scripts/views_platform/views-lab00/experiments/ranking_metric_battery",
)
from battery_lib import all_metrics

B = "/home/simon/Documents/scripts/views_platform/pod_deliverables/ranking_realrun_729"
SEED = {"calm": 42, "keen": 43, "mellow": 44, "nimble": 45, "quiet": 46}
rows = []
for name, seed in SEED.items():
    for arm in ("counter", "ranker"):
        d = f"{B}/{name}/{name}_{arm}/step1"
        try:
            p = pd.read_parquet(
                f"{d}/step1_predictions.parquet",
                columns=["month_id", "priogrid_id", "target", "mean"],
            )
        except FileNotFoundError:
            continue
        t = pd.read_parquet(f"{d}/step1_truth.parquet")
        for tg in ("sb", "ns", "os"):
            for col, pre in (("body", "lr"), ("gate", "by")):
                q = p[p.target == f"{pre}_{tg}_best"].merge(
                    t[["month_id", "priogrid_id", f"lr_{tg}_best"]],
                    on=["month_id", "priogrid_id"],
                    validate="one_to_one",
                )
                for m, g in q.groupby("month_id"):
                    a = g[g[f"lr_{tg}_best"] > 0]
                    r = all_metrics(a[f"lr_{tg}_best"].to_numpy(), a["mean"].to_numpy())
                    rows.append(
                        {"arm": arm, "seed": seed, "target": tg, "column": col, "month": m, **r}
                    )
df = pd.DataFrame(rows)
df.to_csv(sys.argv[1], index=False)
