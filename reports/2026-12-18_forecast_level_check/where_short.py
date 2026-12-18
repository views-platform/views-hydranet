# ruff: noqa: E501, E701, E702  (analysis script, read only)
"""Recorded totals and where the forecast falls short: big cells or everywhere? Read only."""

import glob

import numpy as np
import pandas as pd
from datafactory_query import regions

PULL = "/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-13_hydranet_695_rehearsal/leg3/forecasting_datafactory_df.parquet"
VM = "/home/simon/Documents/scripts/views_platform/views-models/models"
MEMBERS = [
    "purple_alien",
    "blue_stranger",
    "bold_comet",
    "blazing_meteor",
    "heavy_freighter",
    "bright_starship",
]
pd.set_option("display.width", 250)
pd.set_option("display.float_format", lambda v: f"{v:,.2f}" if abs(v) < 10 else f"{v:,.0f}")
df = pd.read_parquet(PULL).reset_index()
print(
    "pull columns",
    list(df.columns),
    "| months",
    df.month_id.min(),
    "-",
    df.month_id.max(),
    "| cells",
    df.priogrid_id.nunique(),
)
gaul = regions.load_region_pgids("land_gaul")
df = df[df.priogrid_id.isin(gaul)]
last = int(df.month_id.max())
print("last month in this pull:", last, "| rows in last month:", int((df.month_id == last).sum()))
tot = df.groupby("month_id")[["lr_sb_best", "lr_ns_best", "lr_os_best"]].sum()
print("recorded world total per month, last 14 months of the pull:")
print(tot.tail(14).T.to_string())
for name, lo, hi in (
    ("551-562", 551, 562),
    ("527-562", 527, 562),
    ("491-526", 491, 526),
    ("121-562 (all training months)", 121, 562),
):
    w = tot.loc[lo:hi]
    print(
        f"recorded mean per month {name}: sb {w.lr_sb_best.mean():,.0f}  ns {w.lr_ns_best.mean():,.0f}  os {w.lr_os_best.mean():,.0f}  ({len(w)} months)"
    )
out = []
for tg in ("lr_sb_best", "lr_ns_best", "lr_os_best"):
    rec = df[(df.month_id >= 551) & (df.month_id <= 562)].groupby("priogrid_id")[tg].mean()
    rec = rec.reindex(sorted(gaul)).fillna(0.0)
    order = rec.sort_values(ascending=False)
    top10, top100 = order.index[:10], order.index[:100]
    active = rec.index[rec > 0]
    print(
        f"\n{tg}: recorded 12-month mean per month {rec.sum():,.0f}; top 10 cells hold {order.iloc[:10].sum() / rec.sum():.0%}, top 100 hold {order.iloc[:100].sum() / rec.sum():.0%}; cells with any death in 12 months: {len(active)}"
    )
    for m in MEMBERS:
        d = sorted(glob.glob(f"{VM}/{m}/data/generated/predictions_forecasting_2026121*/"))[-1]
        y = np.load(f"{d}{tg}/y_pred.npy", mmap_mode="r")
        ids = np.load(f"{d}{tg}/identifiers.npz")
        t, u = ids["time"], ids["unit"]
        mean = np.asarray(y, dtype=np.float64).mean(1)
        for label, sel in (("step1", t == t.min()), ("all36", np.ones(len(t), bool))):
            n = len(np.unique(t[sel]))
            f = pd.Series(mean[sel]).groupby(u[sel]).sum().div(n).reindex(rec.index).fillna(0.0)
            out.append(
                dict(
                    target=tg[3:5],
                    member=m,
                    steps=label,
                    total=f.sum(),
                    ratio_total=f.sum() / rec.sum(),
                    ratio_top10=f[top10].sum() / rec[top10].sum(),
                    ratio_top100=f[top100].sum() / rec[top100].sum(),
                    ratio_active_rest=f[active.difference(top100)].sum()
                    / max(rec[active.difference(top100)].sum(), 1e-9),
                    in_quiet_cells=f[rec.index.difference(active)].sum(),
                    share_quiet=f[rec.index.difference(active)].sum() / f.sum(),
                )
            )
print()
print(pd.DataFrame(out).to_string(index=False))
