"""The body's shape (theta) by the size of its mean, in a saved forecast with fed-back draws.

    python shape_by_mean.py <record folder> [<largest training value per type, three numbers>]

Reads the record only. One value per cell, trajectory and start month. Each type and each forecast
month on its own. A small theta means a wide draw. The chance that a draw is at least 100 times
its mean is about 1 in 2 million at theta 0.1, 1 in 4,000 at theta 0.035 and 1 in 450 at
theta 0.01 (gamma tail, computed 2026-12-26).
"""

import sys
from pathlib import Path

import numpy as np

TYPES = ("state-based", "non-state", "one-sided")
MONTHS = (1, 2, 6, 18, 36)
EDGES = np.log(np.array([1.0, 10.0, 100.0, 1000.0, 10000.0]))
NAMES = ("mean 1-10", "10-100", "100-1,000", "1,000-10,000", "10,000+")


def main(record, *largest):
    record = Path(record)
    kept = {}
    for path in sorted(record.glob("origin*_t*.npz")):
        with np.load(path) as f:
            log_mu, log_theta = f["log_mu"], f["log_theta"]
            for month in MONTHS:
                for v in range(len(TYPES)):
                    m = log_mu[month - 1, v].astype(np.float32)
                    group = np.digitize(m, EDGES) - 1
                    for g in range(len(NAMES)):
                        here = group == g
                        if here.any():
                            theta = np.exp(log_theta[month - 1, v][here].astype(np.float64))
                            kept.setdefault((v, month, g), []).append(theta)
    for v, name in enumerate(TYPES):
        seen = f" (largest training value {largest[v]})" if largest else ""
        print(f"\n{name}{seen}: theta, median [10th to 90th percentile], number of values")
        for month in MONTHS:
            parts = []
            for g, label in enumerate(NAMES):
                if (v, month, g) in kept:
                    t = np.concatenate(kept[(v, month, g)])
                    low, mid, high = np.quantile(t, [0.1, 0.5, 0.9])
                    parts.append(f"{label}: {mid:.3f} [{low:.3f} to {high:.3f}] n={len(t)}")
            print(f"  month {month}: " + "; ".join(parts))


if __name__ == "__main__":
    main(*sys.argv[1:])
