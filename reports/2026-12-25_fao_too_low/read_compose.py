"""Tables from compose.py. python read_compose.py <csv>

Expected in % of recorded, summed over the 13 start months. Brier: change against `delivered` in %, and how many of
the 13 start months are better. Draws: the median over start months of (per-draw world deaths / recorded)."""

import sys

import pandas as pd

d = pd.read_csv(sys.argv[1])
ARMS = ["delivered", "soft", "body", "hurdle_raw", "hurdle_pw", "hurdle_fit", "anchored_raw", "anchored_pw",
        "anchored_fit", "last_36_months"]  # fmt: skip
L, show = ["any", "p50", "p80", "p95"], [1, 6, 12, 18, 24, 36]
print(f"{d.origin.nunique()} start months, rows {len(d)}, arms {d.arm.nunique()}")
s = d.groupby(["type", "step", "arm"]).sum(numeric_only=True)


def table(cols, title, arms=ARMS):
    for x in cols:
        t = (100 * s[f"{x[0]}"] / s[f"{x[1]}"]).unstack("step")[show]
        print(f"\n{title}: {x[2]}, months {show}")
        for k in ("sb", "ns", "os"):
            u = t.loc[k].reindex([a for a in arms if a in t.loc[k].index]).dropna()
            u.index.name = None
            print(k)
            print(u.round(0).astype(int).to_string(header=False))


table([(f"exp_{x}", f"rec_{x}", x) for x in [*L, "total"]], "EXPECTED in % of recorded")
table([(f"body_exp_{x}", f"rec_{x}", x) for x in L[1:]], "SIZES ONLY, cells with deaths, expected in % of recorded")
print("\nBRIER, change against delivered in %, mean of start months (start months better of 13); months", show)
for x in L:
    b = d.pivot_table(index=["type", "step", "origin"], columns="arm", values=f"brier_{x}")
    print(f"\nlevel {x}")
    for k in ("sb", "ns", "os"):
        for a in ARMS[1:]:
            out = []
            for h in show:
                q = b.loc[(k, h)]
                out.append(f"{100 * (q[a].mean() / q.delivered.mean() - 1):+6.1f}({(q[a] < q.delivered).sum():2d})")
            print(k, f"{a:15s}", " ".join(out))
print("\nWORLD DEATHS PER DRAW in % of recorded: median over start months of the draws' 5% / median / 95%; months", show)
r = d.dropna(subset=["draw_total_p50"]).copy()
for c in ("p05", "p50", "p95"):
    r[c] = 100 * r[f"draw_total_{c}"] / r.rec_total
r["cells"] = 100 * r.draw_cells_p50 / r.rec_any
g = r.groupby(["type", "arm", "step"])[["p05", "p50", "p95", "cells"]].median()
for k in ("sb", "ns", "os"):
    print(k)
    for a in ARMS:
        if (k, a) in g.index.droplevel("step"):
            q = g.loc[(k, a)]
            print(f"  {a:13s}", " | ".join(f"{q.p05[h]:4.0f} {q.p50[h]:4.0f} {q.p95[h]:5.0f}" for h in show))
print("\nLARGEST SINGLE DRAW in any cell (max over start months) against the largest recorded value; months", show)
m = d.groupby(["type", "arm", "step"])[["draw_largest", "rec_largest"]].max()
for k in ("sb", "ns", "os"):
    print(k, "recorded", [int(m.loc[(k, "delivered", h)].rec_largest) for h in show])
    for a in ARMS:
        if (k, a) in m.index.droplevel("step") and m.loc[(k, a)].draw_largest.notna().all():
            print(f"  {a:13s}", [int(m.loc[(k, a, h)].draw_largest) for h in show])
