"""The December FAO delivery itself, model by model, beside recorded history. No outcomes exist yet for its months.

    python delivered.py <wire folder> <by_* folder>

`gate` is the network's own expected number of cells with deaths; `any`, `p50`, `p80`, `p95` the number of
cells the delivered draws put at that level, `total` the deaths. Average of months 563, 580, 598."""

import glob
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

wire, by = sys.argv[1:]
LEVELS = {"sb": (1, 4, 16, 63), "ns": (1, 2, 9, 41), "os": (1, 2, 5, 25)}  # run_B/levels.json
MODELS = {  # columns 16 j to 16 j + 15; composition from the configs at 3616011
    "purple_alien": "soft", "pink_pirate": "soft", "blue_stranger": "soft", "bold_comet": "thr 0.14",
    "blazing_meteor": "thr 0.16", "heavy_freighter": "soft", "bright_starship": "soft", "violet_visitor": "thr 0.20",
}  # fmt: skip
MONTHS = (563, 580, 598)

file, kept = pq.ParquetFile(glob.glob(wire + "/historical*")[0]), []
for i in range(file.num_row_groups):
    t = file.read_row_group(
        i, columns=["month_id", "lr_ged_sb", "lr_ged_ns", "lr_ged_os"]
    ).to_pandas()
    kept.append(t[t.month_id >= 527])
past = pd.concat(kept)
print("history months", past.month_id.min(), past.month_id.max(), "rows", len(past))
for k, (name, levels) in enumerate(LEVELS.items()):
    time = np.load(f"{by}/by_{name}_best/identifiers.npz")["time"]
    chance = np.load(f"{by}/by_{name}_best/y_pred.npy", mmap_mode="r")
    rows = []
    for month in MONTHS:
        t = pq.read_table(glob.glob(f"{wire}/*lr_ged_{name}__m000{month}*")[0])
        n = len(np.unique(t["unit"].to_numpy()))
        s, u = t["sample"].to_numpy(), t["unit"].to_numpy()
        draws = np.empty(n * 128)
        draws[np.unique(u, return_inverse=True)[1] * 128 + s] = t["value"].to_numpy()
        draws = draws.reshape(n, 128)
        gate = np.asarray(chance[time == month])
        assert gate.shape == draws.shape
        for j, model in enumerate([*MODELS, "ALL EIGHT"]):
            c = slice(None) if j == 8 else slice(16 * j, 16 * j + 16)
            rows.append(
                [model, MODELS.get(model, ""), gate[:, c].sum(0).mean()]
                + [(draws[:, c] >= v).sum(0).mean() for v in levels]
                + [draws[:, c].sum(0).mean()]
            )
    cols = ["model", "gate rule", "gate", "any", "p50", "p80", "p95", "total"]
    out = pd.DataFrame(rows, columns=cols).groupby(["model", "gate rule"], sort=False).mean()
    for label, first in (("RECORDED last 12", 551), ("RECORDED last 36", 527)):
        q = past.loc[past.month_id >= first, ["month_id", f"lr_ged_{name}"]].set_axis(
            ["m", "y"], axis=1
        )
        m = q.m.nunique()
        out.loc[(label, ""), :] = (
            [np.nan] + [(q.y >= v).sum() / m for v in levels] + [q.y.sum() / m]
        )
    print(f"\n{name}, levels {levels}")
    print(out.round(0).to_string())
