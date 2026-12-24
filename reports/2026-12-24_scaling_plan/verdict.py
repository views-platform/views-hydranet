"""The rule of PLAN.md section 12, applied to the validation run.

    python verdict.py <unscaled rows.csv> <scaled_rows.csv>

For one type, each condition must hold in more than half of the 36 forecast months:
  1. threshold-weighted CRPS is lower than delivered, on average over the origins, at the 50th
     percentile and at the 80th (two separate counts);
  2. AP (cells ranked by the chance of reaching the level, 16 draws) is not lower than delivered
     beyond the noise, at any of the four levels in that month;
  3. the calibration part (MCB) of the chance of any deaths is lower, on average over the origins.
"""

import sys

import pandas as pd
from tables import mark

LEVELS = ("any", "p50", "p80", "p95")


def judge(delivered: pd.DataFrame, scaled: pd.DataFrame) -> dict[str, int]:
    """In how many months each condition holds, for one type."""

    def pair(score):
        return (d.pivot(index="step", columns="origin", values=score) for d in (delivered, scaled))

    held = {}
    for name, score in (
        ("crps_p50", "crps_p50"),
        ("crps_p80", "crps_p80"),
        ("calibration", "mcb_any"),
    ):
        old, new = pair(score)
        held[name] = int(((new - old).mean(axis=1) < 0).sum())
    lower = None
    for level in LEVELS:
        old, new = pair(f"apc_{level}")
        now = pd.Series({s: mark(new.loc[s], old.loc[s]).strip() == "<" for s in old.index})
        lower = now if lower is None else lower | now
    held["ap"] = int((~lower).sum())
    return held


def main(unscaled: str, scaled: str) -> None:
    old, new = pd.read_csv(unscaled), pd.read_csv(scaled)
    old = old[(old.arm == "model") & old.origin.isin(new.origin.unique())]
    new = new[new.arm == "scaled"]
    for target, d in old.groupby("target"):
        held = judge(d, new[new.target == target])
        months = d.step.nunique()
        passed = all(v > months / 2 for v in held.values())
        print(f"{target}: {'WORKED' if passed else 'DID NOT WORK'}", held, f"of {months} months")


if __name__ == "__main__":
    main(*sys.argv[1:])
