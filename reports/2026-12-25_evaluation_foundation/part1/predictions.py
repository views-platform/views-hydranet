"""Marks predictions P1 to P8 of PREREGISTRATION_1.md. python part1/predictions.py (from the dossier folder)"""

import json
import sys
from pathlib import Path

import pandas as pd

here = Path(__file__).parent
sys.path.insert(0, str(here.parent))
t = pd.read_csv(here / "win_shares.csv", keep_default_na=False)
d = json.loads((here / "decision.json").read_text())
t = t[t.reality == "clustered"]
T, PLACE = ("sb", "ns", "os"), ("wrong place", "wrong cells", "too flat")


def rows(m, typ, level, err, strength="strong"):
    if err == "no deaths":
        strength = t[t.error == err].strength.iloc[0]
    r = t[
        (t.measure == m)
        & (t.type == typ)
        & (t.level == level)
        & (t.error == err)
        & (t.strength == strength)
    ]
    assert len(r) == 12, (m, typ, level, err, len(r))
    return r


def seen(*a):
    r = rows(*a)
    return bool(((r.share >= 0.95).groupby(r.source).sum() >= 5).all())


def show(name, ok, detail):
    print(f"{name}: {'RIGHT' if ok else 'WRONG'}  {detail}")


x = {
    (a, v): rows("MCB|16", a, v, "no deaths").query("source == 'S1'").share.max()
    for a in T
    for v in ("any", "p50", "p80")
}
show("P1", max(x.values()) <= 0.35, x)
x = {(a, e): seen("CRPS|16", a, "any", e) for a in T for e in ("no deaths", *PLACE)}
show("P2", all(x.values()), [k for k, v in x.items() if not v])
x = {(a, e): seen("COUNT|exact", a, "any", e) for a in T for e in ("too rare", "too often")}
show("P3", all(x.values()), [k for k, v in x.items() if not v])
x = {a: seen("COUNT-A|exact", a, "any", "wrong cells") for a in T}
show("P4", all(x.values()), x)
lv = t[t.measure == "MCR|128"].level.unique()
assert len(lv) == 1, lv
x = {a: seen("MCR|128", a, lv[0], "too rare") for a in T}
show("P5", not all(x.values()), x)
show("P6", not d["os p95"]["judgeable"], d["os p95"]["judgeable"])
x = {a: d[f"{a} any"]["judgeable"] for a in T}
show("P7", all(x.values()), x)
x = {a: d[f"{a} any"]["set"] for a in T}
show("P8", all(len(v) > 1 for v in x.values()), x)
