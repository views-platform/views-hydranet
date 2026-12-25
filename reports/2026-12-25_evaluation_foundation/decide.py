"""The decision rule of PREREGISTRATION_1.md sections 7 and 8.

python decide.py <win_shares.csv> <out.json>
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

STEPS = (1, 6, 12, 18, 24, 36)
OFTEN, SIZE = ["too rare", "too often"], ["too small", "too large", "wrong sizes"]
PLACE = ["wrong place", "wrong cells", "too flat"]
ALL_ERRORS = OFTEN + SIZE + PLACE + ["no deaths"]
PICKS = {"AP", "CRPS", "BRIER"}  # may pick a winner
TOTAL_ONLY = {"COUNT"}  # knows only totals: neither judged on, nor able to cover, WHICH_CELL
WHICH_CELL = [*PLACE, "wrong sizes"]
FAO = {"CRPS", "BRIER"}
CHEAPEST = {"16": 0, "128": 1, "exact": 2}


def word(share: float) -> str:
    if share >= 0.95:
        return "sees it"
    if share > 0.65:
        return "sees it sometimes"
    return "blind" if share > 0.35 else "misleading"


def required(level: str) -> list[str]:
    return [e for e in ALL_ERRORS if level != "any" or e not in SIZE]


def judge(table: pd.DataFrame, target: str, level: str) -> dict:
    """What is out, what the rest covers, and the smallest set, for one type and level."""
    t = table[(table.type == target) & (table.level == level) & (table.reality == "clustered")]
    t = t.assign(case=t.error + "|" + t.strength)
    cases = [f"{e}|{s}" for e in ALL_ERRORS for s in ("weak", "strong")]
    cases.remove("no deaths|weak")
    wide = t.pivot(index=["measure", "case"], columns=["source", "step"], values="share")
    if wide.isna().any().any() or wide.shape != (t.measure.nunique() * len(cases), 12):
        raise ValueError("the table has a gap")
    out, covers, lowest = {}, {}, {}
    for measure, rows in wide.groupby(level="measure"):
        rows, kind = rows.droplevel("measure"), measure.split("|")[0]
        judged = [e for e in ALL_ERRORS if not (kind in TOTAL_ONLY and e in WHICH_CELL)]
        wrong = [c for c in cases if c.split("|")[0] in judged and (rows.loc[c] <= 0.35).any()]
        if wrong:
            out[measure] = wrong
            continue
        strong = rows.loc[[f"{e}|strong" for e in judged]].set_axis(judged)
        seen = (strong >= 0.95).T.groupby(level="source").sum().T.min(axis=1) >= 5
        covers[measure] = [e for e in required(level) if e in judged and seen[e]]
        lowest[measure] = strong.loc[covers[measure]].min().min() if covers[measure] else 0.0
    need = set(required(level))
    found = {e for c in covers.values() for e in c}
    best = None
    for size in range(1, len(need) + 1):
        good = []
        for group in combinations(sorted(m for m in covers if covers[m]), size):
            picks = any(
                m.split("|")[0] in PICKS
                and "no deaths" in covers[m]
                and set(PLACE) & set(covers[m])
                for m in group
            )
            if picks and need <= {e for m in group for e in covers[m]}:
                good.append(group)
        if good:

            def merit(group):
                parts = [m.split("|") for m in group]
                draws = sum(CHEAPEST[how] for _, how in parts)
                return (
                    -sum(m in FAO for m, _ in parts),
                    draws,
                    -min(lowest[m] for m in group),
                    group,
                )

            best = min(good, key=merit)
            break
    return {
        "judgeable": best is not None,
        "set": list(best) if best else [],
        "covers": covers,
        "uncovered": sorted(need - found),
        "out": out,
    }


def main(shares: str, out: str) -> None:
    said = (Path(shares).parent / "controls.txt").read_text()
    if said.strip() != "C1 to C4 passed":
        sys.exit("VOID: a control failed. Nothing is decided.")
    table = pd.read_csv(shares, keep_default_na=False)
    result = {
        f"{t} {v}": judge(table, t, v)
        for t in ("sb", "ns", "os")
        for v in ("any", "p50", "p80", "p95")
    }
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    for key, r in result.items():
        said = (
            " + ".join(r["set"])
            if r["judgeable"]
            else f"NOT JUDGEABLE, nobody sees {r['uncovered']}"
        )
        print(f"{key}: {said}")


if __name__ == "__main__":
    main(*sys.argv[1:])
