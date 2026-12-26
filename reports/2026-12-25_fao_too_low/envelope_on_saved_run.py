"""How often is the trained log-link body's mean above the envelope K * (1 + recent)^B?

    python envelope_on_saved_run.py <record folder> <truth.parquet> <trained to>

Forecast month 1 only, where "recent" comes from recorded months alone:
recent = half last month + half the mean of the last 12 months ([S], PULL_BACK.md section 4);
K = (1 + 10 * largest training value of the type)^(1 - B).
A cell above the envelope is a cell where the bounded-multiplier body could not give the mean
that the trained log-link body gives today. Each type on its own; median [smallest to largest]
over the start months.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ("lr_sb_best", "lr_ns_best", "lr_os_best")
FIRST_MONTH, WINDOW, SHARE_LAST, LEVEL_FACTOR = 121, 12, 0.5, 10
SLOPES = (0.8, 0.9, 0.95)
SHUT_BELOW = np.log(0.2 / 0.8)
EDGES = np.array([1e-9, 10.0, 100.0])
NAMES = ("recent 0", "recent up to 10", "recent 10-100", "recent 100+")


def spread(values):
    return f"{np.median(values):.2f}% [{min(values):.2f} to {max(values):.2f}]"


def main(record, truth, trained_to):
    record = Path(record)
    cells = np.load(record / "cells.npz")["priogrid_id"]
    origins = sorted({int(f.name[6:].split("_")[0]) for f in record.glob("origin*_t0.npz")})
    frame = pd.read_parquet(truth, columns=list(TARGETS)).reset_index()
    largest = frame[frame.month_id <= int(trained_to)][list(TARGETS)].max()
    for v, target in enumerate(TARGETS):
        wide = frame.pivot(index="month_id", columns="priogrid_id", values=target)[cells]
        level = LEVEL_FACTOR * largest[target]
        out = {(b, name): [] for b in SLOPES for name in ("gate open", *NAMES)}
        worst = dict.fromkeys(SLOPES, 0.0)
        for origin in origins:
            last_known = FIRST_MONTH + origin
            months = wide.loc[last_known - WINDOW + 1 : last_known].to_numpy()
            if len(months) != WINDOW or np.isnan(months).any():
                raise ValueError(f"{target} start month {origin}: recorded months missing")
            recent = SHARE_LAST * months[-1] + (1 - SHARE_LAST) * months.mean(axis=0)
            with np.load(record / f"origin{origin}_t0.npz") as f:
                log_mu = f["log_mu"][0, v].astype(np.float64)
                is_open = f["logit_gate"][0, v] >= SHUT_BELOW
            group = np.digitize(recent, EDGES)
            for b in SLOPES:
                over = log_mu - ((1 - b) * np.log1p(level) + b * np.log1p(recent))
                worst[b] = max(worst[b], float(np.exp(over[is_open].max())))
                out[(b, "gate open")].append(100 * (over[is_open] > 0).mean())
                for g, name in enumerate(NAMES):
                    here = is_open & (group == g)
                    out[(b, name)].append(100 * (over[here] > 0).mean() if here.any() else np.nan)
        print(f"\n{target}: largest training value {largest[target]:.0f},", end=" ")
        print(f"{len(origins)} start months")
        for b in SLOPES:
            print(
                f"  B = {b}: K = {(1 + level) ** (1 - b):.1f}. Cells with an open gate whose mean"
            )
            print(f"    is above the envelope: {spread(out[(b, 'gate open')])};", end=" ")
            print(f"largest mean / envelope {worst[b]:.2f}")
            for name in NAMES:
                have = [x for x in out[(b, name)] if np.isfinite(x)]
                print(f"      {name}: {spread(have)} ({len(have)} start months with such cells)")


if __name__ == "__main__":
    main(*sys.argv[1:])
