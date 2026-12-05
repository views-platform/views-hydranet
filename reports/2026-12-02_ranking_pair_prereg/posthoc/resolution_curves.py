# ruff: noqa: E501  (post-hoc analysis script, not package code)
"""POST-HOC (Simon, 2026-12-05): magnitude resolution of the count model and the ranker, step 1.

Population: per month, all PAIRS of cells that both have deaths (y>0), pairs with equal deaths dropped.
Pairs from the 13 months 457-469 are pooled per (model, seed, target, column).

Q1 "how fine can the death bins get": pairs grouped by the true gap g = |log2 y_i - log2 y_j|
   (g=1: one cell has twice the deaths of the other). Value = share of pairs the model orders the
   same way as the truth; a tie in score counts one half. 0.5 = coin toss.
   Also split by the smaller cell's deaths (1-2, 3-20, >20), so small and large events are seen apart.
Q2 "how far apart must two predictions be": pairs grouped by the gap in PREDICTED rank, as a
   percentile among that month's y>0 cells (scale-free, so fair to the unitless ranker score).
   Value = share of pairs where the cell ranked higher truly has more deaths.
Reference: persistence (last month's deaths) and the mean of the last 12 months, same pairs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from deep_battery import MONTHS, TARGETS, history, load  # noqa: E402

G_EDGES = [0, 0.5, 1, 2, 3, 5, 8, 99]
P_EDGES = [0, 2, 5, 10, 20, 40, 101]
LOW_EDGES = [0, 2, 20, 1e9]


def pair_rows(y, x):
    n = len(y)
    i, j = np.triu_indices(n, 1)
    yi, yj, xi, xj = y[i], y[j], x[i], x[j]
    keep = yi != yj
    yi, yj, xi, xj = yi[keep], yj[keep], xi[keep], xj[keep]
    sy = np.sign(yi - yj)
    sx = np.sign(xi - xj)
    conc = np.where(sx == 0, 0.5, (sx == sy).astype(float))
    g = np.abs(np.log2(yi) - np.log2(yj))
    low = np.minimum(yi, yj)
    pct = stats.rankdata(x) / n * 100
    pi_, pj_ = pct[i][keep], pct[j][keep]
    dp = np.abs(pi_ - pj_)
    return conc, g, low, dp


def summarise(conc, g, low, dp):
    out = {}
    gb = np.digitize(g, G_EDGES[1:-1])
    lb = np.digitize(low, LOW_EDGES[1:-1], right=True)
    pb = np.digitize(dp, P_EDGES[1:-1])
    for b in range(len(G_EDGES) - 1):
        m = gb == b
        out[("Q1", "all", b)] = (conc[m].sum(), m.sum())
        for L in range(3):
            mm = m & (lb == L)
            out[("Q1", f"low{L}", b)] = (conc[mm].sum(), mm.sum())
    for b in range(len(P_EDGES) - 1):
        m = pb == b
        out[("Q2", "all", b)] = (conc[m].sum(), m.sum())
    return out


def main(outdir):
    cells, truth, scores = load()
    hist = history(cells)
    acc = {}
    def add(key, d):
        a = acc.setdefault(key, {})
        for k, (s, n) in d.items():
            s0, n0 = a.get(k, (0.0, 0))
            a[k] = (s0 + s, n0 + n)
    for tg in TARGETS:
        for i, m in enumerate(MONTHS):
            y = truth[tg][i]
            act = y > 0
            ya = y[act]
            for (arm, seed, t2, col), X in scores.items():
                if t2 != tg:
                    continue
                add((arm, seed, tg, col), summarise(*pair_rows(ya, X[i][act])))
            prev = np.nan_to_num(hist[tg].loc[m - 1].to_numpy(float))
            add(("persist1", 0, tg, "-"), summarise(*pair_rows(ya, prev[act])))
            m12 = np.nan_to_num(hist[tg].loc[m - 12:m - 1].to_numpy(float)).mean(0)
            add(("mean12", 0, tg, "-"), summarise(*pair_rows(ya, m12[act])))
    rows = []
    for (arm, seed, tg, col), d in acc.items():
        for (q, split, b), (s, n) in d.items():
            edges = G_EDGES if q == "Q1" else P_EDGES
            rows.append(dict(model=arm, seed=seed, target=tg, column=col, question=q, split=split,
                             lo=edges[b], hi=edges[b + 1], n_pairs=n, share_right=s / n if n else np.nan))
    pd.DataFrame(rows).to_csv(Path(outdir) / "resolution_curves.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
