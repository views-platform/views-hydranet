"""Readable tables from the exam. python part1/tables.py (from the dossier folder)

One number per type, level, measure and error: the LOWEST share of realities in which the right forecast wins,
over the six forecast months and both sources, clustered reality. A blank error is one the rule excuses."""

import json
from pathlib import Path

import pandas as pd

here = Path(__file__).parent
t = pd.read_csv(here / "win_shares.csv", keep_default_na=False)
unit = ["type", "reality", "source", "step"]
n = t.groupby(unit).size()
print(
    f"rows {len(t)}, units {len(n)}, rows per unit {sorted(n.unique())}, "
    f"duplicates {t.duplicated([*unit, 'level', 'measure', 'error', 'strength']).sum()}, empty {t.isna().any().any()}"
)
t["share"] = t.share.astype(float)
d = json.loads((here / "decision.json").read_text())
order = [
    "too rare",
    "too often",
    "too small",
    "too large",
    "wrong place",
    "wrong cells",
    "too flat",
    "wrong sizes",
    "no deaths",
]
c = t[t.reality == "clustered"]
for m in (
    "BRIER|exact",
    "BRIER|128",
    "BRIER|16",
    "CRPS|128",
    "CRPS|16",
    "AP|exact",
    "AP|16",
    "COUNT|exact",
    "COUNT-A|exact",
):
    for s in ("strong", "weak"):
        r = c[
            (c.measure == m) & ((c.strength == s) | ((c.error == "no deaths") & (s == "strong")))
        ]
        w = r.pivot_table(index=["type", "level"], columns="error", values="share", aggfunc="min")
        w = (
            w.reindex(columns=[e for e in order if e in w])
            .reindex(["sb", "ns", "os"], level=0)
            .reindex(["any", "p50", "p80", "p95"], level=1)
        )
        print(f"\n{m}, {s} errors, lowest win share in %")
        print((100 * w).round(0).astype(int).to_string())
print("\nQS99 and MCR, strong errors, lowest win share in %")
r = c[
    c.measure.str.startswith(("QS99", "MCR"))
    & ((c.strength == "strong") | (c.error == "no deaths"))
]
print(
    (
        100
        * r.pivot_table(index=["type", "measure"], columns="error", values="share", aggfunc="min")[
            order
        ]
    )
    .round(0)
    .astype(int)
    .to_string()
)
