"""Expected number of cells with any deaths by the network's own gate chances (no threshold), in % of the
recorded number, month 1, 18 and 36: median over the 13 start months.

python network_counts.py <record folder> <counts csv>. The recorded numbers are read from the counts csv."""

import sys

import numpy as np
import pandas as pd
from scipy.special import expit

folder, counts = sys.argv[1:]
c = pd.read_csv(counts)
c = c[(c.level == "any") & (c.arm == "delivered")]
recorded = c.groupby(["type", "last", "step"]).recorded.sum()
lasts = sorted(c["last"].unique())
origins = range(383, 396)  # start months of run B, in the order of the last known months
rows = []
for origin, last in zip(origins, lasts, strict=True):
    gate = 0.0
    for t in range(16):
        with np.load(f"{folder}/origin{origin}_t{t}.npz") as f:
            gate = gate + expit(f["logit_gate"].astype(np.float64)) / 16
    for k, target in enumerate(("sb", "ns", "os")):
        for step in (1, 18, 36):
            rows.append(
                (target, step, 100 * gate[step - 1, k].sum() / recorded[target, last, step])
            )
r = pd.DataFrame(rows, columns=["type", "step", "percent"])
print(r.groupby(["type", "step"]).percent.median().round(0).unstack().loc[["sb", "ns", "os"]])
