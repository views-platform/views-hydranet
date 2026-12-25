"""The decision rule of PREREGISTRATION_1.md sections 7 and 8.

python decide.py <win_shares.csv> <out.json>
"""

import json
import sys
from itertools import combinations

import pandas as pd

STEPS = (1, 6, 12, 18, 24, 36)
OFTEN, SIZE = ["too rare", "too often"], ["too small", "too large", "wrong sizes"]
PLACE = ["wrong place", "wrong cells", "too flat"]
ALL_ERRORS = OFTEN + SIZE + PLACE + ["no deaths"]
PICKS = {"AP", "CRPS", "BRIER", "QS99"}  # may pick a winner
DIAGNOSTIC = {"PLACE", "RESOLUTION"}
NOT_ABOUT_PLACE = {"COUNT", "MCB", "MCR"}  # not judged on errors of place
FAO = {"CRPS", "BRIER", "QS99", "MCR"}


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
    t = table[(table.type == target) & table.level.isin([level, "none"])]
    t = t[(t.reality == "clustered") & ((t.strength == "strong") | (t.error == "no deaths"))]
    name = t.measure.str.split("|").str[0]
    t = t[~name.isin(DIAGNOSTIC)]
    wide = t.pivot(index=["measure", "error"], columns=["source", "step"], values="share")
    if wide.isna().any().any() or wide.shape != (t.measure.nunique() * len(ALL_ERRORS), 12):
        raise ValueError("the table has a gap")
    out, covers, lowest = {}, {}, {}
    for measure, rows in wide.groupby(level="measure"):
        rows, kind = rows.droplevel("measure"), measure.split("|")[0]
        judged = [e for e in ALL_ERRORS if not (kind in NOT_ABOUT_PLACE and e in PLACE)]
        wrong = [e for e in judged if (rows.loc[e] <= 0.35).any()]
        if wrong:
            out[measure] = wrong
            continue
        seen = (rows >= 0.95).T.groupby(level="source").sum().T.min(axis=1) >= 5
        covers[measure] = [e for e in required(level) if seen[e]]
        lowest[measure] = rows.loc[covers[measure]].min().min() if covers[measure] else 0.0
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
            fao = lambda g: sum(m.split("|")[0] in FAO for m in g)  # noqa: E731
            best = max(good, key=lambda g: (fao(g), min(lowest[m] for m in g)))
            break
    return {
        "judgeable": best is not None,
        "set": list(best) if best else [],
        "covers": covers,
        "uncovered": sorted(need - found),
        "out": out,
    }


def main(shares: str, out: str) -> None:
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
