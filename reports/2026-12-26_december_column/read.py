"""Tables from december_rule.py: python read.py A B > RESULT.txt"""

import sys

import pandas as pd

ARMS = ("thr_0.20", "december", "soft", "gate", "base36", "last36")
SHOWN = (1, 18, 36)
BANDS = ("<0.005", "0.005-0.02", "0.02-0.04", "0.04-0.08", "0.08-0.16", "0.16-0.30", "0.30-0.50")
BANDS += ("0.50-1",)


def cells(rows, typ):
    print(
        f"\n{typ}. Cells with deaths expected, in % of recorded: "
        "median over start months (lowest to highest)"
    )
    print("arm        " + "".join(f"month {s:<22}" for s in SHOWN))
    for arm in ARMS:
        line = f"{arm:<11}"
        for s in SHOWN:
            x = rows[(rows.type == typ) & (rows.arm == arm) & (rows.step == s)]["pct"]
            line += f"{x.median():5.0f} ({x.min():4.0f} to {x.max():4.0f})        "
        print(line)


def brier(rows, typ):
    print(
        f"{typ}. Brier score at any deaths, in % of the gate's: median over start months; "
        "and start months of 13 where the arm is better than the gate"
    )
    for arm in ARMS:
        line = f"{arm:<11}"
        for s in SHOWN:
            one = rows[(rows.type == typ) & (rows.step == s)]
            x = one.pivot(index="origin", columns="arm", values="brier")
            ratio = 100 * x[arm] / x["gate"]
            wins = int((x[arm] < x["gate"]).sum())
            line += f"{ratio.median():6.1f}  better {wins:2d}/{len(x)}      "
        print(line)
    b = rows[rows.type == typ].pivot_table(index=["origin", "step"], columns="arm", values="brier")
    wins = {a: int((b["december"] < b[a]).sum()) for a in ("thr_0.20", "gate", "base36")}
    print(
        f"{typ}. december better than thr_0.20 in {wins['thr_0.20']} of {len(b)} "
        "start month x forecast month pairs (all six forecast months); "
        f"better than gate in {wins['gate']}; better than base36 in {wins['base36']}"
    )


def by_band(bands, typ):
    for arm in ("december", "gate"):
        print(
            f"{typ}. {arm}: stated chance against recorded share, "
            "by band of the stated chance (start months summed)"
        )
        for s in SHOWN:
            one = bands[(bands.type == typ) & (bands.arm == arm) & (bands.step == s)]
            b = one.groupby("band")[["n", "stated", "rec"]].sum()
            parts = [
                f"{BANDS[i]}: n {int(r.n)}, stated {r.stated / r.n:.4f}, "
                f"recorded {r.rec / r.n:.4f}"
                for i, r in b.iterrows()
                if r.n
            ]
            print(f"  month {s}: " + "; ".join(parts))


for run in sys.argv[1:]:
    rows, bands = pd.read_csv(f"{run}_rows.csv"), pd.read_csv(f"{run}_bands.csv")
    rows["pct"] = 100 * rows["exp"] / rows["rec"]
    print(f"\n===== run {run}: {rows.origin.nunique()} start months =====")
    for typ in ("sb", "ns", "os"):
        cells(rows, typ)
        brier(rows, typ)
        by_band(bands, typ)
