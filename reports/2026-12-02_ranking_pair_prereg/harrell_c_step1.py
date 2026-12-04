"""Harrell's C at step 1 among cells with an observed count above 0 (prereg §2, §4).

Reads the two files views-models' forecast-only run writes:
  step1_predictions.parquet: origin_index, month_id, priogrid_id, target, draw_00..draw_15, mean
  step1_truth.parquet:       month_id, priogrid_id, lr_sb_best, lr_ns_best, lr_os_best (counts)

The scored value per cell is `mean` (the mean of the 16 MC-dropout draws, prereg §2 "Averaging").
Per target and month: C between the score and the observed count over the cells with count > 0.
Pairs with equal counts are not comparable and are left out; a tie in the score counts 1/2
(Harrell 1996). Then the mean over the months. Body (lr_*) and gate (by_*) the same way.

Also reported, per prereg §5 items 4 and 8: the number of cells with count > 0, and the number of
distinct score values among them. And the non-finite count per target (the 0.1.15 check).

Usage: python harrell_c_step1.py <dir with the two parquet files> [--out results.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ("sb", "ns", "os")


def harrell_c(score: np.ndarray, y: np.ndarray, chunk: int = 2048) -> float:
    """C = (concordant + 0.5 * score-tied) / comparable, over pairs with y_i != y_j."""
    score = np.asarray(score, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if score.shape != y.shape or score.ndim != 1:
        raise ValueError("score and y must be 1-d and the same length")
    if not np.isfinite(score).all():
        raise ValueError("non-finite score: C is undefined")
    num = 0.0
    den = 0.0
    for a in range(0, len(y), chunk):
        ya, sa = y[a : a + chunk, None], score[a : a + chunk, None]
        higher = ya > y[None, :]  # each comparable pair counted once, from its larger-y side
        ds = sa - score[None, :]
        num += np.count_nonzero(higher & (ds > 0)) + 0.5 * np.count_nonzero(higher & (ds == 0))
        den += np.count_nonzero(higher)
    if den == 0:
        return float("nan")
    return num / den


def score_months(pred: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in TARGETS:
        for kind, col in (("body", f"lr_{t}_best"), ("gate", f"by_{t}_best")):
            p = pred.loc[
                pred["target"] == col, ["origin_index", "month_id", "priogrid_id", "mean"]
            ]
            m = p.merge(
                truth[["month_id", "priogrid_id", f"lr_{t}_best"]],
                on=["month_id", "priogrid_id"],
                how="inner",
                validate="one_to_one",
            )
            if len(m) != len(p):
                raise ValueError(f"{col}: {len(p) - len(m)} predicted cells have no truth row")
            for (origin, month), g in m.groupby(["origin_index", "month_id"]):
                act = g[g[f"lr_{t}_best"] > 0]
                rows.append(
                    {
                        "target": t,
                        "column": kind,
                        "origin_index": int(origin),
                        "month_id": int(month),
                        "n_cells": len(g),
                        "n_y_pos": len(act),
                        "n_distinct_scores": int(act["mean"].nunique()),
                        "C": harrell_c(act["mean"].to_numpy(), act[f"lr_{t}_best"].to_numpy()),
                    }
                )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    pred = pd.read_parquet(a.dir / "step1_predictions.parquet")
    truth = pd.read_parquet(a.dir / "step1_truth.parquet")

    draws = [c for c in pred.columns if c.startswith("draw_")]
    bad = pred.groupby("target")[draws + ["mean"]].apply(
        lambda d: int((~np.isfinite(d.to_numpy())).sum())
    )
    print("non-finite values per target (draws + mean):")
    print(bad.to_string())
    if int(bad.sum()) > 0:
        print("STOP: non-finite values; C is not computed.")
        return 1

    res = score_months(pred, truth)
    if a.out:
        res.to_csv(a.out, index=False)
    summary = res.groupby(["target", "column"]).agg(
        months=("C", "size"),
        C_mean=("C", "mean"),
        C_min=("C", "min"),
        C_max=("C", "max"),
        y_pos_min=("n_y_pos", "min"),
        y_pos_max=("n_y_pos", "max"),
        distinct_min=("n_distinct_scores", "min"),
    )
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
