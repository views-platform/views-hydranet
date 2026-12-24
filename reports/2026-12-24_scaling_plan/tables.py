"""Every score of a scored run as tables: one per type and score, months 1 to 36 as rows.

    python tables.py <folder with rows.csv> <out.md>

Each cell is the median over the forecast origins and, in brackets, their range. A reference is
marked when the model differs from it, paired by origin: `<` the model is lower, `>` higher (95%
interval from resampling the origins; 13 overlapping origins, so read the marks as rough).
"""

import sys

import numpy as np
import pandas as pd

ARMS = ("model", "gate", "persistence", "mean_12_months", "conflictology")
LEVELS = ("any", "p50", "p80", "p95")
SCORES = [
    f"{s}_{v}" for s in ("ap", "crps", "crps_top100", "mcb", "mcb_floor", "dsc") for v in LEVELS
]
SCORES += ["activation_ratio", "size_ratio", "resolution_70"]


def mark(x: pd.Series, y: pd.Series) -> str:
    gap = (x - y).dropna().to_numpy()
    if len(gap) < 8:
        return ""
    pick = np.random.default_rng(0).integers(len(gap), size=(2000, len(gap)))
    low, high = np.quantile(gap[pick].mean(axis=1), [0.025, 0.975])
    return " >" if low > 0 else " <" if high < 0 else ""


def main(folder: str, out: str) -> None:
    rows = pd.read_csv(f"{folder}/rows.csv")
    lines = [
        f"# Scores of `{folder.rstrip('/').split('/')[-1]}`",
        "",
        *__doc__.splitlines()[4:],
        "",
    ]
    for target in ("lr_sb_best", "lr_ns_best", "lr_os_best"):
        of_type = rows[rows.target == target]
        for score in SCORES:
            wide = {
                a: g.pivot(index="step", columns="origin", values=score)
                for a, g in of_type.groupby("arm")
            }
            arms = [a for a in ARMS if wide[a].notna().any(axis=None)]
            lines += [
                f"## {target}, {score}",
                "",
                "| month | " + " | ".join(arms) + " |",
                "|---" * (len(arms) + 1) + "|",
            ]
            for step in wide["model"].index:
                cells = []
                for arm in arms:
                    v = wide[arm].loc[step]
                    sign = (
                        mark(wide["model"].loc[step], v)
                        if score[:3] in ("ap_", "crp") and arm != "model"
                        else ""
                    )
                    cells.append(f"{v.median():.3g} [{v.min():.3g}, {v.max():.3g}]{sign}")
                lines.append(f"| {step} | " + " | ".join(cells) + " |")
            lines.append("")
    open(out, "w").write("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
