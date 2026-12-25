"""Read the predictions of LOG_LINK.md section 8 from one record of the body.

    python score_predictions.py <record> <deaths.parquet> <out.csv> [<record of arm N, for P4>]

The same code reads arm N (today's body) and arm E (the body with the exponential mean), so the
two are compared by one function. Nothing is pooled over types or forecast months. Start months
are pooled only where the prediction was written that way; the rows per start month go to the
csv.

P1, P6  body's mean, summed, in % of recorded deaths, cells with 100 or more deaths in the last
        known month. The 90% interval resamples cells; a cell brings all its start months.
P3      least-squares slope of log(mean body's mean) on log(1 + mean deaths last month) over
        the size classes from 10 upwards, forecast month 1. Beside it: the same slope for the
        recorded deaths of the next month, and both again with the mean of the last 12 months.
P4      body's mean in cells with 0 and with 1-9 deaths last month, as a ratio to arm N's.
P5      median over cells and start months of the shape theta (geometric mean over the 16
        trajectories).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-24_scaling_plan"))
from bodies import LOG_FLOOR  # noqa: E402
from compose2 import DRAWS, Record  # noqa: E402
from score_run import FIRST_MONTH, TARGETS, Recorded  # noqa: E402

STEPS = (1, 18, 36)
EDGES = np.array([0.5, 1.5, 3.5, 9.5, 31.5, 99.5, 315.5, 999.5, 3161.5])
NAMES = ("0", "1", "2-3", "4-9", "10-31", "32-99", "100-315", "316-999", "1000-3161", "3162+")
FROM_10, LARGE, RESAMPLES = 4, 6, 2000


def complete_origins(record):
    """Start months with all trajectories saved. A stopped run can leave one unfinished."""
    saved = {o: len(list(record.folder.glob(f"origin{o}_t*.npz"))) for o in record.origins}
    return [o for o in saved if saved[o] == DRAWS], [o for o in saved if saved[o] != DRAWS]


def read(folder, deaths):
    """Per start month and type: last month, 12-month mean, recorded deaths and the body's mean
    at STEPS, and theta at forecast month 1."""
    record = Record(folder)
    if record.kind != "nb":
        raise ValueError("written for a body with a mean and a shape")
    origins, unfinished = complete_origins(record)
    recorded = Recorded(deaths, origins[0] + FIRST_MONTH - 35)
    h, n = [s - 1 for s in STEPS], len(record.cells)
    out = {x: np.zeros((len(origins), 3, len(STEPS), n)) for x in ("mu", "y")}
    out |= {x: np.zeros((len(origins), 3, n)) for x in ("last", "mean12", "theta")}
    for o, origin in enumerate(origins):
        last = origin + FIRST_MONTH
        log_theta = np.zeros((3, n))
        for t in range(DRAWS):
            with np.load(record.folder / f"origin{origin}_t{t}.npz") as f:
                m = np.exp(np.maximum(f["log_mu"][h].astype(np.float64), LOG_FLOOR))
                lt = np.maximum(f["log_theta"][0].astype(np.float64), LOG_FLOOR)
            if not np.isfinite(m).all():
                raise ValueError(f"start month {origin}, trajectory {t}: a mean is not finite")
            out["mu"][o] += m.transpose(1, 0, 2) / DRAWS
            log_theta += lt / DRAWS
        out["theta"][o] = np.exp(log_theta)
        for k in range(3):
            past = recorded.get(k, np.arange(last - 11, last + 1), record.cells)
            out["last"][o, k], out["mean12"][o, k] = past[-1], past.mean(0)
            out["y"][o, k] = recorded.get(k, last + np.array(STEPS), record.cells)
    return origins, unfinished, record.cells, out


def share(mu, y, use, rng):
    """Sum of the body's mean in % of the sum recorded over `use` [start month, cell], with a
    90% interval from resampling the cells that are in `use` at least once."""
    cells = np.flatnonzero(use.any(0))
    a, b = (mu * use)[:, cells].sum(0), (y * use)[:, cells].sum(0)
    if b.sum() == 0:
        return np.nan, np.nan, np.nan, len(cells)
    pick = rng.integers(0, len(cells), (RESAMPLES, len(cells)))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = a[pick].sum(1) / b[pick].sum(1)
    lo, hi = np.nanpercentile(boot[np.isfinite(boot)], [5, 95])
    return 100 * a.sum() / b.sum(), 100 * lo, 100 * hi, len(cells)


def slope(size, value, by):
    """Slope and intercept of log(class mean of `value`) on log(1 + class mean of `size`), over
    the classes of `by` from 10 upwards that hold a cell and a positive mean."""
    index = np.digitize(by, EDGES)
    x, v = [], []
    for j in range(FROM_10, len(NAMES)):
        u = index == j
        if u.any() and value[u].mean() > 0:
            x.append(np.log1p(size[u].mean()))
            v.append(np.log(value[u].mean()))
    if len(x) < 3:
        return np.nan, np.nan, len(x)
    b, d = np.polyfit(x, v, 1)
    return b, d, len(x)


def main(folder, deaths, out, other=None):
    origins, unfinished, cells, a = read(folder, deaths)
    print(f"record {folder}")
    print(f"start months read: {origins[0]}-{origins[-1]} ({len(origins)})")
    print(f"start months not finished: {unfinished}")
    rng, rows = np.random.default_rng(20261225), []
    for k, target in enumerate(TARGETS):
        name, last = target[3:5], a["last"][:, k]
        index = np.digitize(last, EDGES)
        large = index >= LARGE
        print(f"\n{name}: cells with 100 or more deaths last month: ", end="")
        print(f"{int(large.sum())} cell-start months, {int(large.any(0).sum())} different cells")
        th = a["theta"][:, k]
        for i, step in enumerate(STEPS):
            mu, y = a["mu"][:, k, i], a["y"][:, k, i]
            pct, lo, hi, _ = share(mu, y, large, rng)
            print(f"  month {step:>2}: body's mean {pct:6.1f}% of recorded ", end="")
            print(f"(90% interval {lo:.1f}-{hi:.1f}%)")
            for lab, j in (("100-999", (6, 7)), ("1000+", (8, 9))):
                p2, l2, h2, n2 = share(mu, y, np.isin(index, j), rng)
                print(f"      {lab:>8}: {p2:6.1f}% ({l2:.1f}-{h2:.1f}%), {n2} cells")
            for o, origin in enumerate(origins):
                u = large[o]
                rows.append(
                    {
                        "type": name, "origin": origin, "step": step, "cells": int(u.sum()),
                        "recorded": y[o][u].sum(), "body_mean": mu[o][u].sum(),
                        "theta_median_month1": np.median(th[o][u]) if u.any() else np.nan,
                    }
                )  # fmt: skip
        theta = th[large]
        if theta.size:
            q = np.percentile(theta, [10, 50, 90])
            print(f"  month  1: shape theta in those cells: median {q[1]:.3f} ", end="")
            print(f"(10th-90th {q[0]:.3f}-{q[2]:.3f})")
        mu1, y1 = a["mu"][:, k, 0], a["y"][:, k, 0]
        for lab, size in (("last month", last), ("mean of last 12", a["mean12"][:, k])):
            b, d, n = slope(size, mu1, size)
            br, dr, _ = slope(size, y1, size)
            print(f"  month  1: slope on {lab}: body {b:.2f} (d {d:.2f}, {n} classes); ", end="")
            print(f"recorded next month {br:.2f} (d {dr:.2f})")
    if other:
        o2, _, c2, n_arm = read(other, deaths)
        if o2 != origins or (c2 != cells).any():
            raise ValueError("the two records do not hold the same start months and cells")
        for k, target in enumerate(TARGETS):
            index = np.digitize(a["last"][:, k], EDGES)
            for lab, u in (("0", index == 0), ("1-9", (index >= 1) & (index <= 3))):
                e, n = a["mu"][:, k, 0][u].sum(), n_arm["mu"][:, k, 0][u].sum()
                print(f"P4 {target[3:5]} cells with {lab} deaths last month, month 1: ", end="")
                print(f"this record {e:.0f}, other {n:.0f}, ratio {e / n:.2f}, ", end="")
                print(f"recorded {a['y'][:, k, 0][u].sum():.0f}")
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
