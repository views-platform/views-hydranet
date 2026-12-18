# ruff: noqa: E501, E701, E702  (analysis script, read only)
"""World totals of the six new FAO member forecasts (December 2026), by step and by draw. Read only."""

import glob
import sys

import numpy as np
import pandas as pd

VM = "/home/simon/Documents/scripts/views_platform/views-models/models"
MEMBERS = [
    "purple_alien",
    "blue_stranger",
    "bold_comet",
    "blazing_meteor",
    "heavy_freighter",
    "bright_starship",
]
TG = ["lr_sb_best", "lr_ns_best", "lr_os_best"]
rows = []
for m in MEMBERS:
    d = sorted(glob.glob(f"{VM}/{m}/data/generated/predictions_forecasting_2026121*/"))[-1]
    for tg in TG:
        y = np.load(f"{d}{tg}/y_pred.npy", mmap_mode="r")
        ids = np.load(f"{d}{tg}/identifiers.npz")
        t, u = ids["time"], ids["unit"]
        y = np.asarray(y, dtype=np.float64)
        months = np.unique(t)
        assert len(months) == 36 and y.shape[1] == 16, (months, y.shape)
        mean = y.mean(1)
        by_month = pd.Series(mean).groupby(t).sum()
        per_draw = np.array([pd.Series(y[:, k]).groupby(t).sum().mean() for k in range(16)])
        cell_tot = pd.Series(mean).groupby(u).sum().sort_values(ascending=False)
        rows.append(
            dict(
                member=m,
                target=tg[3:5],
                avg=by_month.mean(),
                s1=by_month.iloc[0],
                s2=by_month.iloc[1],
                s3=by_month.iloc[2],
                s6=by_month.iloc[5],
                s12=by_month.iloc[11],
                s24=by_month.iloc[23],
                s36=by_month.iloc[35],
                draw_min=per_draw.min(),
                draw_med=np.median(per_draw),
                draw_max=per_draw.max(),
                nonint=float((y != np.round(y)).mean()),
                zero=float((y == 0).mean()),
                vmax=y.max(),
                vmin=y.min(),
                top10_share=cell_tot.iloc[:10].sum() / cell_tot.sum(),
                months=f"{months[0]}-{months[-1]}",
                cells=len(np.unique(u)),
            )
        )
    print("done", m, flush=True)
df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}")
print(
    df[
        ["member", "target", "months", "cells", "avg", "s1", "s2", "s3", "s6", "s12", "s24", "s36"]
    ].to_string(index=False)
)
print(
    df[
        [
            "member",
            "target",
            "draw_min",
            "draw_med",
            "draw_max",
            "nonint",
            "zero",
            "vmin",
            "vmax",
            "top10_share",
        ]
    ].to_string(index=False)
)
print("mean of six, avg per month:", df.groupby("target").avg.mean().round(0).to_dict())
print("mean of six, step 1:", df.groupby("target").s1.mean().round(0).to_dict())
df.to_csv(sys.argv[1], index=False)
