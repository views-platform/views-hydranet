"""What each part of the scaling adds: better/same/worse months, paired by origin.

PYTHONPATH=<this folder's parent> python parts.py <unscaled rows.csv> <scaled_rows.csv>
"""

import sys

import numpy as np
from compare import load
from tables import mark


def tally(new, old, better):
    marks = [mark(new.loc[s], old.loc[s]).strip() for s in old.index]
    worse = "<" if better == ">" else ">"
    return f"{marks.count(better)}/{marks.count('')}/{marks.count(worse)}"


rows = load(sys.argv[1], sys.argv[2])
print("recomposed vs delivered | gate_scaled vs recomposed | scaled vs gate_scaled")
for target in ("lr_sb_best", "lr_ns_best", "lr_os_best"):
    one = rows[rows.target == target]

    def wide(arm, score, one=one):
        return one[one.arm == arm].pivot(index="step", columns="origin", values=score)

    steps = ["model", "recomposed", "gate_scaled", "scaled"]
    for kind in ("apc", "crps", "mcb"):
        for level in ("any", "p50", "p80", "p95"):
            score = f"{kind}_{level}"
            w = [wide(a, score) for a in steps]
            better = ">" if kind == "apc" else "<"
            print(target[3:5], score, " | ".join(tally(w[i + 1], w[i], better) for i in range(3)))
    gate, after = wide("gate", "mcb_any"), wide("gate_after_scaling", "mcb_any")
    noise = wide("gate", "mcb_floor_any")
    for name, x in (("raw", gate), ("scaled", after), ("noise", noise)):
        medians = np.nanmedian(x.loc[[1, 6, 18, 36]], axis=1)
        print(
            target[3:5], f"exact gate mcb {name}, months 1/6/18/36", *(f"{v:.2e}" for v in medians)
        )
    print(target[3:5], "exact gate mcb after scaling:", tally(after, gate, "<"))
