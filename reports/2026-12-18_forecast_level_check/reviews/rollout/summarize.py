# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Compact per-step tables from the result json files."""

import json, sys, glob, numpy as np

REPORT = [1, 6, 12, 18, 24, 36]
G = ["10 largest", "next 90", "other active", "quiet"]


def show(path, only=None):
    d = json.load(open(path))
    tr = d["truth"]
    print("\n########", path.split("/")[-1])
    for name, r in d["results"].items():
        if only and not any(o in name for o in only):
            continue
        print(f"\n[{name}]")
        print(
            "  group        | quantity            | " + " | ".join(f"step {h:2d}" for h in REPORT)
        )
        for gi, g in enumerate(G):
            lv = [
                r["level"][h - 1][gi] / tr["level"][h - 1][gi]
                if tr["level"][h - 1][gi] > 0
                else float("nan")
                for h in REPORT
            ]
            print(f"  {g:12s} | level fc/true       | " + " | ".join(f"{v:7.2f}" for v in lv))
            for ti, t in enumerate((10, 100, 1000)):
                print(
                    f"  {'':12s} | cells >{t:<5d} fc/true | "
                    + " | ".join(
                        f"{r['exc'][h - 1][gi][ti]:.3g}/{tr['exc'][h - 1][gi][ti]:.3g}"
                        for h in REPORT
                    )
                )
            print(
                f"  {'':12s} | cells fed >0 fc/true| "
                + " | ".join(
                    f"{r['fedpos'][h - 1][gi]:.0f}/{tr['open'][h - 1][gi]:.0f}" for h in REPORT
                )
            )
        lam = np.array(r["lam"]).sum()
        print(
            f"  size limit: expected values above the limit per draw-set (one draw per open cell-step, 36 steps): {lam:.2e};"
            f" refusal chance with 100 draws per cell-step {1 - np.exp(-100 * lam):.2g}, with 1000: {1 - np.exp(-1000 * lam):.2g};"
            f" fed-back paths above limit {int(np.sum(r['fed_over']))}/{len(r['fed_over'])}"
        )


if __name__ == "__main__":
    only = sys.argv[2:] or None
    for p in sorted(glob.glob(sys.argv[1])):
        show(p, only)
