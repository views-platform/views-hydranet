"""The delivered forecast, the scaled arms and the references side by side, paired by origin.

    python compare.py <unscaled rows.csv> <scaled_rows.csv>

Prints, per type and score, the median over origins at months 1, 6, 12, 18, 24 and 36. After each
arm: in how many of the 36 months it is better, the same or worse than the delivered forecast (95%
interval from resampling the origins). The origins overlap in time, so read these as rough.
"""

import sys

import numpy as np
import pandas as pd
from tables import mark

SHOW = [1, 6, 12, 18, 24, 36]
ARMS = ["model", "recomposed", "gate_scaled", "scaled", "conflictology", "mean_12_months"]
LEVELS = ("any", "p50", "p80", "p95")
SCORES = [f"{s}_{v}" for s in ("ap", "crps", "mcb") for v in LEVELS] + [
    "activation_ratio",
    "size_ratio",
    "resolution_70",
]


def load(unscaled: str, scaled: str) -> pd.DataFrame:
    new = pd.read_csv(scaled)
    old = pd.read_csv(unscaled)
    old = old[old.origin.isin(new.origin.unique()) & (old.arm != "gate")]
    return pd.concat([old, new], ignore_index=True)


def tally(wide: dict, arm: str, better: str) -> tuple[int, int, int]:
    marks = [mark(wide[arm].loc[s], wide["model"].loc[s]).strip() for s in wide["model"].index]
    worse = "<" if better == ">" else ">"
    return marks.count(better), marks.count(""), marks.count(worse)


def main(unscaled: str, scaled: str) -> None:
    rows = load(unscaled, scaled)
    print("origins:", sorted(rows.origin.unique()))
    for target in ("lr_sb_best", "lr_ns_best", "lr_os_best"):
        for score in SCORES:
            wide = {
                a: g.pivot(index="step", columns="origin", values=score)
                for a, g in rows[rows.target == target].groupby("arm")
            }
            arms = ["gate", "gate_after_scaling"] if score == "mcb_any" else []
            print(f"\n{target} {score}")
            for arm in ARMS + arms:
                line = "  ".join(f"{v:9.4g}" for v in np.nanmedian(wide[arm].loc[SHOW], axis=1))
                more = ""
                if arm not in ("model", "gate", "gate_after_scaling") and score[:3] in (
                    "ap_",
                    "crp",
                ):
                    more = "  better/same/worse: %d/%d/%d" % tally(
                        wide, arm, ">" if score[:2] == "ap" else "<"
                    )
                print(f"  {arm:19s} {line}{more}")
            if score.startswith("mcb"):
                line = "  ".join(
                    f"{v:9.4g}"
                    for v in np.nanmedian(
                        wide["scaled"].loc[SHOW] * 0
                        + rows[(rows.target == target) & (rows.arm == "scaled")]
                        .pivot(
                            index="step",
                            columns="origin",
                            values=score.replace("mcb", "mcb_floor"),
                        )
                        .loc[SHOW],
                        axis=1,
                    )
                )
                print(f"  {'(noise, scaled)':19s} {line}")


if __name__ == "__main__":
    main(*sys.argv[1:])
