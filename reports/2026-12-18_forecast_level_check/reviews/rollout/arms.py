# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
import json, sys, glob, numpy as np

REPORT = [1, 6, 12, 18, 24, 36]
G = ["10 largest", "next 90", "other active", "quiet"]


def f(v):
    return f"{v:.3g}"


for p in sorted(glob.glob(sys.argv[1])):
    d = json.load(open(p))
    tr = d["truth"]
    print("\n########", p.split("/")[-1])
    print(
        "TRUE continuation: level (deaths per month, group total) and cells above 10/100/1000 per month"
    )
    for gi, g in enumerate(G):
        print(
            f"  {g:12s} level "
            + " ".join(f"{tr['level'][h - 1][gi]:9.0f}" for h in REPORT)
            + " | >10 "
            + " ".join(f(tr["exc"][h - 1][gi][0]) for h in REPORT)
            + " | >100 "
            + " ".join(f(tr["exc"][h - 1][gi][1]) for h in REPORT)
            + " | >1000 "
            + " ".join(f(tr["exc"][h - 1][gi][2]) for h in REPORT)
            + " | cells with deaths "
            + " ".join(f(tr["open"][h - 1][gi]) for h in REPORT)
        )
    for name, r in d["results"].items():
        if not any(o in name for o in sys.argv[2:]):
            continue
        print(f"\n[{name}]")
        for gi, g in enumerate(G):
            print(
                f"  {g:12s} ratio "
                + " ".join(
                    f"{r['level'][h - 1][gi] / tr['level'][h - 1][gi]:5.2f}" for h in REPORT
                )
                + " | >10 "
                + " ".join(f(r["exc"][h - 1][gi][0]) for h in REPORT)
                + " | >100 "
                + " ".join(f(r["exc"][h - 1][gi][1]) for h in REPORT)
                + " | >1000 "
                + " ".join(f(r["exc"][h - 1][gi][2]) for h in REPORT)
                + " | fed>0 "
                + " ".join(f(r["fedpos"][h - 1][gi]) for h in REPORT)
                + " | med m "
                + " ".join(f"{r['med_m'][h - 1][gi]:.2f}" for h in REPORT)
            )
        lam = np.array(r["lam"])
        print(
            "  size limit, expected values above it per one draw per open cell, by step: "
            + " ".join(f"{lam[h - 1].sum():.1e}" for h in REPORT)
            + f" ; all 36 steps {lam.sum():.2e}"
        )
