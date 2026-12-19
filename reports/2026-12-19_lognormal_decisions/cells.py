# ruff: noqa: E501  (analysis script, read only)
"""Story #801: the cell-months with deaths, as one table per kind of violence.

Same definitions as `../2026-12-18_forecast_level_check/lognormal_by_cell_group.py`:
  - the 64,742 land_gaul cells; months 133 to 562 (each has 12 months before it in the data);
  - recent level of a cell in month t: x = log(1 + mean deaths in months t-12 .. t-1), known at t;
  - cell groups, set each month from that 12-month mean: 0 the 10 largest, 1 the next 90,
    2 other cells with any death in those 12 months, 3 cells with none;
  - fit months 133-456, check months 457-562.
Added here: `block`, the 32 x 32 tile of the grid the cell lies in, and `n_block`, the number of
cells with deaths in that tile in that month (a stand-in for one training window; the real windows
are drawn at random around events), and `n_month`, the number in the whole month.

Usage: python cells.py <cache.npz>     builds the cache.     `load(cache)` returns {kind: DataFrame}.
"""

import sys

import numpy as np
import pandas as pd

PULL = "/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-13_hydranet_695_rehearsal/leg3/forecasting_datafactory_df.parquet"
KINDS = (("lr_sb_best", "state-based"), ("lr_ns_best", "non-state"), ("lr_os_best", "one-sided"))
FIT, CHECK = (133, 456), (457, 562)
GROUPS = ("10 largest", "next 90", "other active", "none recent")
LARGEST_TRAINING = {
    "state-based": 35767.0,
    "non-state": 1669.0,
    "one-sided": 212017.0,
}  # months 121-562
COLS = ("month", "y", "prior", "group", "block", "n_block", "n_month")


def build(cache):
    from datafactory_query import regions

    df = pd.read_parquet(PULL).reset_index()
    df = df[df.priogrid_id.isin(regions.load_region_pgids("land_gaul"))]
    geo = df.drop_duplicates("priogrid_id").set_index("priogrid_id")[["row", "col"]]
    out = {}
    for tg, name in KINDS:
        w = df.pivot(index="month_id", columns="priogrid_id", values=tg).fillna(0.0)
        blk = ((geo.loc[w.columns, "row"].to_numpy(int) - 1) // 32) * 100 + (
            geo.loc[w.columns, "col"].to_numpy(int) - 1
        ) // 32
        prior = w.rolling(12).mean().shift(1)
        recs = []
        for t in range(FIT[0], CHECK[1] + 1):
            y, pr = w.loc[t].to_numpy(float), prior.loc[t].to_numpy(float)
            rank = (-pr).argsort().argsort()
            g = np.where(pr <= 0, 3, np.where(rank < 10, 0, np.where(rank < 100, 1, 2)))
            k = y >= 1
            nb = pd.Series(blk[k]).map(pd.Series(blk[k]).value_counts()).to_numpy()
            recs.append(
                np.column_stack(
                    [
                        np.full(k.sum(), t),
                        np.floor(y[k]),
                        pr[k],
                        g[k],
                        blk[k],
                        nb,
                        np.full(k.sum(), k.sum()),
                    ]
                )
            )
        out[name] = np.concatenate(recs)
        print(name, out[name].shape, "largest in months 121-562:", w.loc[121:562].to_numpy().max())
    np.savez_compressed(cache, **{k.replace("-", "_"): v for k, v in out.items()})


def load(cache):
    z = np.load(cache)
    res = {}
    for _, name in KINDS:
        d = pd.DataFrame(z[name.replace("-", "_")], columns=COLS)
        d["x"] = np.log1p(d.prior)
        res[name] = d
    return res


if __name__ == "__main__":
    build(sys.argv[1])
