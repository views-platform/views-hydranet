"""The result table of prereg §4: count model vs ranker, 5 seeds each (Simon, 2026-12-04).

Input: one CSV per model from `harrell_c_step1.py --out`, named `<arm>_seed<NN>.csv`, where
<arm> is `counter` or `ranker`. Per model: C per target and column (body, gate) = the
UNWEIGHTED mean over its step-1 months (prereg §7). Then per target:

* each column's mean ± SD over the seeds that finished (a failed seed is absent and named;
  §5 item 4);
* ranker body − count body: the 95% Welch t-interval on the two sets of seed means
  (metriclab's A2), description only, no verdict (§5 item 2);
* beside it, the per-seed differences (seed 42 ranker − seed 42 count model, ...), for seeds
  that finished in both arms, so the pairing is visible.

Usage: python compare_arms.py <dir with the CSVs> [--seeds 42 43 44 45 46]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ARMS = ("counter", "ranker")
NAME = re.compile(r"^(counter|ranker)_seed(\d+)\.csv$")


def seed_means(directory: Path) -> pd.DataFrame:
    """One row per (arm, seed, target, column): C averaged over that model's months, unweighted."""
    rows = []
    for f in sorted(directory.glob("*.csv")):
        m = NAME.match(f.name)
        if not m:
            continue
        res = pd.read_csv(f)
        for (t, col), g in res.groupby(["target", "column"]):
            rows.append(
                {
                    "arm": m[1],
                    "seed": int(m[2]),
                    "target": t,
                    "column": col,
                    "months": len(g),
                    "C": float(g["C"].mean()),
                }
            )
    return pd.DataFrame(rows)


def welch_interval(
    a: np.ndarray, b: np.ndarray, level: float = 0.95
) -> tuple[float, float, float]:
    """Mean of b − mean of a, and the Welch t-interval for it."""
    r = stats.ttest_ind(b, a, equal_var=False)
    ci = r.confidence_interval(confidence_level=level)
    return float(b.mean() - a.mean()), float(ci.low), float(ci.high)


def table(sm: pd.DataFrame, seeds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    missing = [
        f"{arm} seed {s}"
        for arm in ARMS
        for s in seeds
        if not ((sm["arm"] == arm) & (sm["seed"] == s)).any()
    ]
    rows, paired = [], []
    for t in sorted(sm["target"].unique()):
        row = {"target": t}
        for arm in ARMS:
            for col in ("gate", "body"):
                v = sm[(sm.arm == arm) & (sm.target == t) & (sm.column == col)]["C"].to_numpy()
                row[f"{arm}_{col}_mean"] = v.mean() if len(v) else np.nan
                row[f"{arm}_{col}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
                row[f"{arm}_{col}_n"] = len(v)
        body = sm[(sm.target == t) & (sm.column == "body")]
        a = body[body.arm == "counter"]["C"].to_numpy()
        b = body[body.arm == "ranker"]["C"].to_numpy()
        if len(a) >= 2 and len(b) >= 2:
            row["diff"], row["welch_low"], row["welch_high"] = welch_interval(a, b)
        else:
            row["diff"], row["welch_low"], row["welch_high"] = (
                b.mean() - a.mean() if len(a) and len(b) else np.nan,
                np.nan,
                np.nan,
            )
        rows.append(row)
        both = body.pivot(index="seed", columns="arm", values="C").dropna()
        for s, r in both.iterrows():
            paired.append(
                {"target": t, "seed": int(s), "ranker_minus_counter": r["ranker"] - r["counter"]}
            )
    return pd.DataFrame(rows), pd.DataFrame(paired), missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    a = ap.parse_args(argv)
    sm = seed_means(a.dir)
    if sm.empty:
        print("no <arm>_seed<NN>.csv files found")
        return 1
    tab, paired, missing = table(sm, a.seeds)
    print("failed or missing:", ", ".join(missing) if missing else "none")
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(paired.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
