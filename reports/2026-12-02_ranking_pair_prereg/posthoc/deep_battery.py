# ruff: noqa: E501  (post-hoc analysis script, not package code)
"""POST-HOC, NOT PRE-REGISTERED (Simon, 2026-12-05: "throw everything at it").

Question: is the ranker worth building on? Compares, per target (sb, ns, os), at step 1 over the 13
calibration months 457-469: count model body/gate (5 seeds), ranker body/gate (4 seeds; seed 43
failed), and two baselines built from observed deaths: last month (`persist1`) and the mean of the
last 12 months (`mean12`). Every measure uses the score's ORDER only, so a ranker score and a count are
treated alike. Scored value = mean of the 16 MC draws (prereg §2).

Measures (per month, then the unweighted mean over months):
  occurrence   AP*(y>=1) all cells (chance-corrected AP, metriclab's ap_star), ROC-AUC all cells
  onset        AP*(y>=1) among cells with no deaths in the previous 12 months
  return       AP*(y>=1) among cells with deaths in the previous 12 months but none last month
  ordering     Harrell's C among cells with y>0 (metriclab's harrell_c)
  tail         AP*(y>=25), AP*(y>=100) all cells; share of all deaths in the top 100 / 500 cells
  top events   the 10 largest observed cells: median rank of their score among all cells
  spatial      Fractions Skill Score, frequency-matched: forecast area = the N highest-scored cells,
               N = number of observed cells with y>=thr; windows 1, 3, 5, 9, 17 cells; thr 1 and 25
  distance     mean distance (in cells) from each observed cell (y>=1) to the nearest forecast cell,
               and from each forecast cell to the nearest observed cell (frequency-matched area)
  structure    of the frequency-matched forecast area vs the observed map: number of 8-connected
               clusters, mean cluster size
  stability    Spearman between the score maps of two seeds of the same arm (all cells)
  likeness     Spearman between count-model body and ranker body of the same seed; overlap of their
               top-N areas
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats

sys.path.insert(
    0,
    "/home/simon/Documents/scripts/views_platform/views-lab00/experiments/ranking_metric_battery",
)
from battery_lib import ap_star, harrell_c  # noqa: E402

B = Path("/home/simon/Documents/scripts/views_platform/pod_deliverables/ranking_realrun_729")
HIST = Path(
    "/home/simon/Documents/scripts/views_platform/views-models/postprocessors/un_crafd/data/generated/"
    "wire_contract/chrome_box_forecasting_20261201_044415/historical_dataset_20261201_144054.parquet"
)
SEED = {"calm": 42, "keen": 43, "mellow": 44, "nimble": 45, "quiet": 46}
TARGETS = ("sb", "ns", "os")
MONTHS = list(range(457, 470))
WINDOWS = (1, 3, 5, 9, 17)
NROW, NCOL = 360, 720


def load():
    cells = None
    truth = None
    scores = {}  # (arm, seed, target, column) -> array (13, ncell)
    for name, seed in SEED.items():
        for arm in ("counter", "ranker"):
            d = B / name / f"{name}_{arm}" / "step1"
            if not (d / "step1_predictions.parquet").exists():
                continue
            p = pd.read_parquet(
                d / "step1_predictions.parquet",
                columns=["month_id", "priogrid_id", "target", "mean"],
            )
            if cells is None:
                cells = np.sort(p["priogrid_id"].unique())
                t = pd.read_parquet(d / "step1_truth.parquet")
                truth = {
                    tg: t.pivot(index="month_id", columns="priogrid_id", values=f"lr_{tg}_best")
                    .loc[MONTHS, cells]
                    .to_numpy(float)
                    for tg in TARGETS
                }
            for tg in TARGETS:
                for col, pre in (("body", "lr"), ("gate", "by")):
                    q = p[p.target == f"{pre}_{tg}_best"].pivot(
                        index="month_id", columns="priogrid_id", values="mean"
                    )
                    scores[(arm, seed, tg, col)] = q.loc[MONTHS, cells].to_numpy(float)
    return cells, truth, scores


def history(cells):
    h = pd.read_parquet(
        HIST, columns=["month_id", "priogrid_id", "lr_ged_sb", "lr_ged_ns", "lr_ged_os"]
    )
    h = h[(h.month_id >= MONTHS[0] - 12) & (h.month_id <= MONTHS[-1])]
    out = {}
    for tg in TARGETS:
        w = h.pivot(index="month_id", columns="priogrid_id", values=f"lr_ged_{tg}").reindex(
            columns=cells
        )
        out[tg] = w  # NaN for cells missing in this pull (checked: 76 cells)
    return out


def auc(y01, x):
    r = stats.rankdata(x)
    n1 = y01.sum()
    n0 = len(y01) - n1
    return (r[y01].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def grid(cells, v):
    g = np.zeros((NROW, NCOL))
    rr = (cells - 1) // NCOL
    cc = (cells - 1) % NCOL
    g[rr, cc] = v
    return g


def top_n_mask(x, n):
    """Exactly n cells: the n highest scores; ties at the cut broken by cell order (stable)."""
    m = np.zeros(len(x), bool)
    if n > 0:
        m[np.argsort(-x, kind="stable")[:n]] = True
    return m


def fss(fc, ob, w):
    pf = ndimage.uniform_filter(fc.astype(float), size=w, mode="constant")
    po = ndimage.uniform_filter(ob.astype(float), size=w, mode="constant")
    mse = ((pf - po) ** 2).mean()
    ref = (pf**2).mean() + (po**2).mean()
    return 1 - mse / ref if ref > 0 else np.nan


def mean_dist(a, b):
    """Mean distance (cells) from each True cell of a to the nearest True cell of b."""
    if not a.any() or not b.any():
        return np.nan
    dt = ndimage.distance_transform_edt(~b)
    return dt[a].mean()


def clusters(m):
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    return n, (m.sum() / n if n else np.nan)


def month_measures(cells, y, x, past1, past12max):
    r = {}
    act = y > 0
    r["AP_occ"] = ap_star(y, x, 1)
    r["AUC_occ"] = auc(act, x)
    quiet12 = past12max == 0
    gap = (past12max > 0) & (past1 == 0)
    r["AP_onset"] = ap_star(y[quiet12], x[quiet12], 1)
    r["AP_return"] = ap_star(y[gap], x[gap], 1)
    r["n_onset"] = int((act & quiet12).sum())
    r["C_active"] = harrell_c(y[act], x[act])
    r["AP25"] = ap_star(y, x, 25)
    r["AP100"] = ap_star(y, x, 100)
    order = np.argsort(-x, kind="stable")
    for k in (100, 500):
        r[f"deaths_top{k}"] = y[order[:k]].sum() / y.sum()
    rank = np.empty(len(x))
    rank[order] = np.arange(1, len(x) + 1)
    top10 = np.argsort(-y, kind="stable")[:10]
    r["top10_median_rank"] = float(np.median(rank[top10]))
    for thr in (1, 25):
        ob = y >= thr
        n = int(ob.sum())
        if n == 0:
            continue
        fc = top_n_mask(x, n)
        go, gf = grid(cells, ob).astype(bool), grid(cells, fc).astype(bool)
        for w in WINDOWS:
            r[f"FSS{thr}_w{w}"] = fss(gf, go, w)
        if thr == 1:
            r["dist_obs_to_fc"] = mean_dist(go, gf)
            r["dist_fc_to_obs"] = mean_dist(gf, go)
            r["clusters_fc"], r["clsize_fc"] = clusters(gf)
            r["clusters_obs"], r["clsize_obs"] = clusters(go)
    return r


def main(out: Path):
    cells, truth, scores = load()
    hist = history(cells)
    rows = []
    models = dict(scores)
    for tg in TARGETS:
        w = hist[tg]
        p1 = np.stack([w.loc[m - 1].to_numpy(float) for m in MONTHS])
        m12 = np.stack([w.loc[m - 12 : m - 1].mean().to_numpy(float) for m in MONTHS])
        models[("persist1", 0, tg, "body")] = np.nan_to_num(p1, nan=0.0)
        models[("mean12", 0, tg, "body")] = np.nan_to_num(m12, nan=0.0)
    for (arm, seed, tg, col), X in models.items():
        w = hist[tg]
        for i, m in enumerate(MONTHS):
            past1 = np.nan_to_num(w.loc[m - 1].to_numpy(float), nan=0.0)
            past12 = np.nan_to_num(w.loc[m - 12 : m - 1].max().to_numpy(float), nan=0.0)
            # tiny deterministic jitter-free: baselines have heavy ties; ap_star and C handle ties exactly
            r = month_measures(cells, truth[tg][i], X[i], past1, past12)
            rows.append({"arm": arm, "seed": seed, "target": tg, "column": col, "month": m, **r})
    df = pd.DataFrame(rows)
    df.to_csv(out / "deep_months.csv", index=False)

    # stability and likeness (all cells, per month, then mean)
    lk = []
    for tg in TARGETS:
        for col in ("body", "gate"):
            for arm in ("counter", "ranker"):
                seeds = sorted(s for (a, s, t, c) in scores if a == arm and t == tg and c == col)
                vals = [
                    np.mean(
                        [
                            stats.spearmanr(
                                scores[(arm, a, tg, col)][i], scores[(arm, b, tg, col)][i]
                            )[0]
                            for i in range(13)
                        ]
                    )
                    for a, b in combinations(seeds, 2)
                ]
                lk.append(
                    {
                        "kind": "seed_stability",
                        "target": tg,
                        "column": col,
                        "arm": arm,
                        "value": np.mean(vals),
                        "sd": np.std(vals, ddof=1),
                    }
                )
            for s in (42, 44, 45, 46):
                A, R = scores[("counter", s, tg, col)], scores[("ranker", s, tg, col)]
                rho = np.mean([stats.spearmanr(A[i], R[i])[0] for i in range(13)])
                ov = []
                for i in range(13):
                    n = int((truth[tg][i] > 0).sum())
                    ov.append((top_n_mask(A[i], n) & top_n_mask(R[i], n)).sum() / n)
                lk.append(
                    {
                        "kind": "counter_vs_ranker_spearman",
                        "target": tg,
                        "column": col,
                        "arm": f"seed{s}",
                        "value": rho,
                        "sd": np.nan,
                    }
                )
                lk.append(
                    {
                        "kind": "counter_vs_ranker_topN_overlap",
                        "target": tg,
                        "column": col,
                        "arm": f"seed{s}",
                        "value": np.mean(ov),
                        "sd": np.nan,
                    }
                )
    pd.DataFrame(lk).to_csv(out / "deep_likeness.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
