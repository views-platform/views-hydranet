# ruff: noqa: E501, I001  (analysis script; deep_battery must be imported before battery_lib)
"""Ranker horizon check (prereg `../PREREG.md`, frozen 2026-12-07, exploratory, soft).

E-1 models (count body seeds 42-46, ranker 42/44/45/46), body only, at steps 1, 18 and 36. Step k of
an origin with first forecast month f is month f + k - 1. Scored value = the delivered point value in
the per-origin parquet (checked equal to E-1's step-1 `mean`, check 1).

Statistics come from the same functions E-1 and E-2 used, never re-implemented:
  C        harrell_c_step1.harrell_c                  (primary; cells with y > 0)
  AP*      battery_lib.ap_star                        (occurrence y >= 1; percentiles 50/80/95)
  pairs    resolution_curves.pair_rows / summarise    (resolution)
  Spearman scipy.stats.spearmanr, seed pairs, per month then mean (as deep_battery)
References persist1 and mean12 are taken AT THE ORIGIN (the 1 / 12 months before f), prereg point 3.
Percentile thresholds: per target, pooled over the y > 0 cell-months of the scored step's 13 months
(as ap_percentiles.py does over its 13 months).

Usage: python horizon.py <outdir>
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

E1 = Path(__file__).resolve().parents[2] / "2026-12-02_ranking_pair_prereg"
sys.path.insert(0, str(E1))
sys.path.insert(0, str(E1 / "posthoc"))
from harrell_c_step1 import harrell_c  # noqa: E402
from deep_battery import B, HIST, SEED, TARGETS  # noqa: E402  (also puts battery_lib on the path)
from battery_lib import ap_star  # noqa: E402
from resolution_curves import G_EDGES, P_EDGES, pair_rows, summarise  # noqa: E402

FIRST = list(range(457, 470))  # first forecast month of the 13 origins
STEPS = (1, 18, 36)
PCTS = (50, 80, 95)
NB_PULL = Path("/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-06_nb_realrun/calm/calm_sampler/raw/calibration_datafactory_df.parquet")


def models():
    for name, seed in SEED.items():
        for arm in ("counter", "ranker"):
            d = B / name / f"{name}_{arm}"
            if (d / "step1" / "step1_predictions.parquet").exists():
                yield arm, seed, d


def load_forecasts(cells):
    """(arm, seed, tg) -> {step: array (13, ncell)}; runs checks 1, 3 and 5."""
    out = {}
    for arm, seed, d in models():
        files = sorted((d / "parquet").glob("predictions_calibration_*_[0-9][0-9].parquet"))
        assert len(files) == 13, (d, len(files))
        per = {tg: {k: [] for k in STEPS} for tg in TARGETS}
        for o, f in enumerate(files):
            p = pd.read_parquet(f)
            months = np.sort(p.month_id.unique())
            first = FIRST[o]
            if not np.array_equal(months, np.arange(first, first + 36)):  # check 3
                raise SystemExit(f"check 3 failed: {f.name} months {months.min()}-{months.max()}")
            for k in STEPS:
                q = p[p.month_id == first + k - 1].set_index("priogrid_id")
                for tg in TARGETS:
                    v = q[f"pred_lr_{tg}_best"].reindex(cells).to_numpy(float)
                    if not np.isfinite(v).all():  # check 5
                        raise SystemExit(f"check 5 failed: {f.name} step {k} {tg}")
                    per[tg][k].append(v)
        s1 = pd.read_parquet(d / "step1" / "step1_predictions.parquet", columns=["month_id", "priogrid_id", "target", "mean"])
        for tg in TARGETS:
            for k in STEPS:
                out[(arm, seed, tg, k)] = np.stack(per[tg][k])
            e1 = s1[s1.target == f"lr_{tg}_best"].pivot(index="month_id", columns="priogrid_id", values="mean").loc[FIRST, cells].to_numpy(float)
            diff = np.abs(e1 - out[(arm, seed, tg, 1)]).max()
            print(f"check 1 {arm} {seed} {tg}: max |parquet - E-1 mean| = {diff:.2e}")
            if diff >= 1e-5:
                raise SystemExit("check 1 failed")
    return out


def load_truth(cells):
    """History file as the prereg names it; its 76 missing cells checked zero in a complete pull (check 2)."""
    h = pd.read_parquet(HIST, columns=["month_id", "priogrid_id", "lr_ged_sb", "lr_ged_ns", "lr_ged_os"])
    h = h[(h.month_id >= FIRST[0] - 12) & (h.month_id <= FIRST[-1] + 35)]
    raw = pd.read_parquet(NB_PULL, columns=["lr_sb_best", "lr_ns_best", "lr_os_best"]).reset_index()
    t1 = pd.read_parquet(B / "calm" / "calm_counter" / "step1" / "step1_truth.parquet")
    wide = {}
    for tg in TARGETS:
        w = h.pivot(index="month_id", columns="priogrid_id", values=f"lr_ged_{tg}").reindex(columns=cells)
        r = raw.pivot(index="month_id", columns="priogrid_id", values=f"lr_{tg}_best").reindex(columns=cells).loc[w.index]
        miss = w.isna()
        print(f"check 2 {tg}: {int(miss.all().sum())} cells missing in history; deaths there in the complete pull: {np.nansum(r.values[miss.values]):.0f}; "
              f"max |history - complete pull| elsewhere: {np.nanmax(np.abs(w.values - r.values)):.1f}")
        if np.nansum(r.values[miss.values]) != 0 or np.nanmax(np.abs(w.values - r.values)) != 0:
            raise SystemExit("check 2 failed")
        w = w.fillna(0.0)
        e1 = t1.pivot(index="month_id", columns="priogrid_id", values=f"lr_{tg}_best").loc[FIRST, cells]
        if not np.array_equal(e1.to_numpy(float), w.loc[FIRST].to_numpy(float)):
            raise SystemExit(f"check 2 failed: history != E-1 truth at step 1 ({tg})")
        wide[tg] = w
    return wide


def cell_ids():
    t1 = pd.read_parquet(B / "calm" / "calm_counter" / "step1" / "step1_truth.parquet", columns=["priogrid_id"])
    return np.sort(t1.priogrid_id.unique())


def main(out: Path):
    cells = cell_ids()
    hist = load_truth(cells)
    fc = load_forecasts(cells)
    cm = score(fc, hist, ("counter", "ranker"), out)
    worst = 0.0  # check 4: step 1 reproduces E-1's per-month C exactly
    for (arm, seed), g in cm[(cm.step == 1) & cm.arm.isin(["counter", "ranker"])].groupby(["arm", "seed"]):
        e1 = pd.read_csv(E1 / "results_2026-12-05" / f"{arm}_seed{seed}.csv")
        e1 = e1[e1.column == "body"].set_index(["target", "month_id"]).C
        mine = g.set_index(["target", "month"]).C
        worst = max(worst, float(np.abs(mine.values - e1.loc[mine.index].values).max()))
    print(f"check 4: max |step-1 C - E-1 C| = {worst:.2e}")
    if worst > 1e-12:
        raise SystemExit("check 4 failed")


def score(fc, hist, arms, out: Path):
    """Score forecasts fc[(arm, seed, tg, step)] -> (13, ncell) against hist; write the five CSVs; return C per month."""
    out.mkdir(parents=True, exist_ok=True)
    rows_c, rows_ap, rows_pct, res, stab = [], [], [], {}, []
    for tg in TARGETS:
        w = hist[tg]
        refs = {
            "persist1": np.stack([w.loc[f - 1].to_numpy(float) for f in FIRST]),
            "mean12": np.stack([w.loc[f - 12 : f - 1].mean().to_numpy(float) for f in FIRST]),
        }
        for k in STEPS:
            Y = np.stack([w.loc[f + k - 1].to_numpy(float) for f in FIRST])
            thr = {p: float(np.percentile(Y[Y > 0], p)) for p in PCTS}
            scored = {(a, s): fc[(a, s, t, kk)] for (a, s, t, kk) in fc if t == tg and kk == k}
            scored.update({(r, 0): v for r, v in refs.items()})
            for (arm, seed), X in scored.items():
                acc = {}
                for i, f in enumerate(FIRST):
                    y, x = Y[i], X[i]
                    act = y > 0
                    rows_c.append(dict(arm=arm, seed=seed, target=tg, step=k, month=f + k - 1, C=harrell_c(x[act], y[act])))
                    rows_ap.append(dict(arm=arm, seed=seed, target=tg, step=k, month=f + k - 1, AP_occ=ap_star(y, x, 1)))
                    for p, t in thr.items():
                        rows_pct.append(dict(arm=arm, seed=seed, target=tg, step=k, month=f + k - 1, pct=p, thr=t,
                                             AP_active=ap_star(y[act], x[act], t), AP_all=ap_star(y, x, t)))
                    for key, (s_, n_) in summarise(*pair_rows(y[act], x[act])).items():
                        s0, n0 = acc.get(key, (0.0, 0))
                        acc[key] = (s0 + s_, n0 + n_)
                res[(arm, seed, tg, k)] = acc
            for arm in arms:
                seeds = sorted(s for (a, s) in scored if a == arm)
                vals = [np.mean([stats.spearmanr(scored[(arm, a)][i], scored[(arm, b)][i])[0] for i in range(13)])
                        for a, b in combinations(seeds, 2)]
                stab.append(dict(arm=arm, target=tg, step=k, n_seeds=len(seeds), n_pairs=len(vals), value=np.mean(vals), sd=np.std(vals, ddof=1)))
            print(f"done {tg} step {k}", flush=True)
    cm = pd.DataFrame(rows_c)
    cm.to_csv(out / "C_months.csv", index=False)
    pd.DataFrame(rows_ap).to_csv(out / "AP_occ_months.csv", index=False)
    pd.DataFrame(rows_pct).to_csv(out / "ap_percentiles_months.csv", index=False)
    pd.DataFrame(stab).to_csv(out / "seed_stability.csv", index=False)
    rr = []
    for (arm, seed, tg, k), d in res.items():
        for (q, split, b), (s_, n_) in d.items():
            e = G_EDGES if q == "Q1" else P_EDGES
            rr.append(dict(model=arm, seed=seed, target=tg, step=k, question=q, split=split, lo=e[b], hi=e[b + 1], n_pairs=n_, share_right=s_ / n_ if n_ else np.nan))
    pd.DataFrame(rr).to_csv(out / "resolution_curves.csv", index=False)
    return cm


if __name__ == "__main__":
    main(Path(sys.argv[1]))
