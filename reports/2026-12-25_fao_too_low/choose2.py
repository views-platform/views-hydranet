"""Applies CHOICE_RULE.md to the two comparison files. python choose2.py (the re-scoring with the package floor and the base36, base12 gates)"""

import pandas as pd

JUDGE = [("sb", "any"), ("sb", "p50"), ("sb", "p80"), ("ns", "any"), ("ns", "p50"), ("ns", "p80"), ("os", "any"), ("os", "p50")]
STEPS, CHECK = (1, 6, 12, 18, 24, 36), (1, 18, 36)
runs = {r: pd.read_csv(f"compose2_on_{r}.csv") for r in "AB"}
arms = [a for a in runs["A"].arm.unique() if a != "delivered"]
wins = {a: 0 for a in arms}
wins_soft = {a: 0 for a in arms}
broken = {a: [] for a in arms}
for r, d in runs.items():
    mean = d.groupby(["type", "step", "arm"]).mean(numeric_only=True)
    total = d.groupby(["type", "step", "arm"]).sum(numeric_only=True)
    for a in arms:
        for t, level in JUDGE:
            for h in STEPS:
                score = mean.loc[(t, h, a), f"brier_{level}"]
                wins[a] += score < mean.loc[(t, h, "delivered"), f"brier_{level}"]
                wins_soft[a] += score < mean.loc[(t, h, "soft"), f"brier_{level}"]
        for t in ("sb", "ns", "os"):
            for h in CHECK:
                x = total.loc[(t, h, a)]
                cells, deaths = 100 * x.exp_any / x.rec_any, 100 * x.exp_total / x.rec_total
                if not 67 <= cells <= 150:
                    broken[a].append(f"{r} {t} m{h} cells {cells:.0f}%")
                if not 50 <= deaths <= 200:
                    broken[a].append(f"{r} {t} m{h} deaths {deaths:.0f}%")
print("comparisons: 96. wins against delivered | against soft | limits broken (of 36)")
for a in arms:
    print(f"{a:15s} {wins[a]:3d} | {wins_soft[a]:3d} | {len(broken[a]):2d}")
print()
for a in arms:
    print(a, "breaks:", "; ".join(broken[a]) or "nothing")
