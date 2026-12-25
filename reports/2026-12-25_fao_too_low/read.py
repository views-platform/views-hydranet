"""Tables from levels.py. python read.py <csv>. Expected in % of recorded; sums over the 13 start months.
Brier: change against `delivered` in %, mean over start months (negative is better), and start months better."""

import sys

import pandas as pd

d = pd.read_csv(sys.argv[1])
ARMS = ["delivered", "no_threshold", "gate_scaled", "both_scaled", "last_36_months"]
L = ["any", "p50", "p80", "p95"]
show = [1, 18, 36]
print(f"{d.origin.nunique()} start months, rows {len(d)}")
s = d.groupby(["type", "step", "arm"]).sum(numeric_only=True)
for name, pre in (("WHOLE FORECAST", ""), ("BODY ONLY (cells with deaths)", "body_")):
    t = pd.DataFrame({x: 100 * s[f"{pre}exp_{x}"] / s[f"{pre}rec_{x}"] for x in [*L, "total"]})
    if pre:
        t = t[t.index.get_level_values("arm").isin(["no_threshold", "both_scaled"])]
    t = t.round(0).unstack("step")
    t = t.loc[:, [c for c in t.columns if c[1] in show]]
    print(f"\n{name}: expected in % of recorded, months 1, 18, 36")
    for k in ("sb", "ns", "os"):
        u = t.loc[k]
        print(k)
        print(u.reindex([a for a in ARMS if a in u.index]).astype(int).to_string())
print("\nBRIER, change against delivered in % (start months better of 13)")
b = d.pivot_table(
    index=["type", "step", "origin"], columns="arm", values=[f"brier_{x}" for x in L]
)
for k in ("sb", "ns", "os"):
    for a in ARMS[1:]:
        out = []
        for x in L:
            for h in show:
                q = b.loc[(k, h)][f"brier_{x}"]
                out.append(
                    f"{100 * (q[a].mean() / q.delivered.mean() - 1):+5.1f}({(q[a] < q.delivered).sum():2d})"
                )
        print(k, f"{a:15s}", " | ".join(" ".join(out[i : i + 3]) for i in range(0, 12, 3)))
