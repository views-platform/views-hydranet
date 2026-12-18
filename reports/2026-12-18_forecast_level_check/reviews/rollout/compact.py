# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
import json, sys, glob, numpy as np

REPORT = [1, 6, 12, 18, 24, 36]
G = ["10 largest", "next 90", "other act.", "quiet"]
for p in sorted(glob.glob(sys.argv[1])):
    d = json.load(open(p))
    tr = d["truth"]
    print(
        "\n########",
        p.split("/")[-1],
        " level ratio forecast/true at steps",
        REPORT,
        "| then P(refused) at 100 and 1000 draws per cell-step",
    )
    for name, r in d["results"].items():
        if len(sys.argv) > 2 and not any(o in name for o in sys.argv[2:]):
            continue
        cells = []
        for gi in range(4):
            lv = [r["level"][h - 1][gi] / tr["level"][h - 1][gi] for h in REPORT]
            cells.append(" ".join(f"{v:5.2f}" for v in lv))
        lam = np.array(r["lam"]).sum()
        print(f"{name[:72]:72s}")
        print(
            "    "
            + " || ".join(f"{g}: {c}" for g, c in zip(G, cells))
            + f" || refuse {1 - np.exp(-100 * lam):.1e} {1 - np.exp(-1000 * lam):.1e} fedover {int(np.sum(r['fed_over']))}/{len(r['fed_over'])}"
        )
