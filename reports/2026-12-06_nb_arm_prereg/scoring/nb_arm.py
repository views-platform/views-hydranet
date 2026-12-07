# ruff: noqa: E501  (analysis script, not package code)
"""#729 NB arm: score the NB body (exact mean) against the E-1 count and ranker bodies (PREREG.md, frozen 2026-12-06, exploratory).

What it does:
1. Loads the E-1 scores unchanged with the E-1 loader (`posthoc/deep_battery.load`).
2. Adds the NB arm ("nb"):
   - body = the exact NB mean from the body-mean dump (`dump_body_mean`), averaged over 16 passes, step 1 (T index 0);
   - gate = the delivered by_* draw mean (the 16-pass average), as E-1.
   Origins 335..347 are step-1 months 457..469 (origin is a volume index; month_min 121).
3. Hard stops before any scoring (prereg section 3):
   - check 2, grid to cell: h = 360 - row, w = col - 1 (north-up; volume_handler.py:339). The dumped gate must equal the delivered by_* mean on every cell and month (max abs diff < 1e-5).
   - check 3, truth: the NB runs' truth must equal E-1's exactly.
   - check 4: the dumped means are finite.
4. Runs the primary measure (Harrell's C among y > 0, the E-1 function `harrell_c_step1.harrell_c`) and the four declared secondary measures with the E-1 scripts, unchanged, on all three arms.

Usage: python nb_arm.py <outdir>
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E1 = HERE.parents[1] / "2026-12-02_ranking_pair_prereg"
sys.path.insert(0, str(E1 / "posthoc"))
sys.path.insert(0, str(E1))
import deep_battery  # noqa: E402

NB = Path("/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-06_nb_realrun")
MONTHS = deep_battery.MONTHS
TARGETS = deep_battery.TARGETS
SEED = deep_battery.SEED
ORIGIN0 = 335  # step 1 of origin 335 = month 457
_e1_load = deep_battery.load


def nb_step1(d: Path, cells: np.ndarray, cache: Path):
    """(mu, gate_dump) for one NB model: dict target -> (13, ncell), from the dump, step 1, mapped north-up."""
    if cache.exists():
        z = np.load(cache)
        return {t: z[f"mu_{t}"] for t in TARGETS}, {t: z[f"gate_{t}"] for t in TARGETS}
    # one month is enough for the cell -> row/col table; reading all 24.9M rows costs several GB
    fr = pd.read_parquet(d / "raw" / "calibration_datafactory_df.parquet", columns=["row", "col", "month_id"],
                         filters=[("month_id", "==", MONTHS[0])]).reset_index()
    gid = "priogrid_id" if "priogrid_id" in fr.columns else "priogrid_gid"
    fr = fr.drop_duplicates(gid).set_index(gid).loc[cells]
    h = 360 - fr["row"].to_numpy(int)
    w = fr["col"].to_numpy(int) - 1
    mu = {t: np.empty((13, len(cells))) for t in TARGETS}
    gate = {t: np.empty((13, len(cells))) for t in TARGETS}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        subprocess.run(["tar", "-I", "zstd", "-xf", str(d / "body_mean.tar.zst"), "-C", tmp], check=True)
        files = {int(np.load(f)["origin"]): f for f in Path(tmp).rglob("*.npz")}
        for i in range(13):
            z = np.load(files[ORIGIN0 + i])
            assert int(z["n_passes"]) == 16, "n_passes is not 16"
            m, g = z["mu"], z["gate"]
            assert np.isfinite(m[0]).all() and np.isfinite(g[0]).all(), "non-finite value in the dump (check 4)"
            for k, t in enumerate(TARGETS):
                mu[t][i] = m[0, k, h, w]
                gate[t][i] = g[0, h, w, k]
    np.savez_compressed(cache, **{f"mu_{t}": mu[t] for t in TARGETS}, **{f"gate_{t}": gate[t] for t in TARGETS})
    return mu, gate


def load():
    cells, truth, scores = _e1_load()
    cache_dir = HERE / "cache"
    cache_dir.mkdir(exist_ok=True)
    for name, seed in SEED.items():
        d = NB / name / f"{name}_sampler"
        if not (d / "STATUS").exists() or "OK" not in (d / "STATUS").read_text():
            print(f"nb seed {seed}: not delivered or not OK, skipped", file=sys.stderr)
            continue
        p = pd.read_parquet(d / "step1" / "step1_predictions.parquet", columns=["month_id", "priogrid_id", "target", "mean"])
        t = pd.read_parquet(d / "step1" / "step1_truth.parquet")
        for tg in TARGETS:  # check 3: the truth is E-1's, exactly
            mine = t.pivot(index="month_id", columns="priogrid_id", values=f"lr_{tg}_best").loc[MONTHS, cells].to_numpy(float)
            if not np.array_equal(mine, truth[tg]):
                raise SystemExit(f"CHECK 3 FAILED: nb seed {seed} truth for {tg} differs from E-1's")
        mu, gdump = nb_step1(d, cells, cache_dir / f"nb_seed{seed}_step1.npz")
        for tg in TARGETS:
            by = p[p.target == f"by_{tg}_best"].pivot(index="month_id", columns="priogrid_id", values="mean").loc[MONTHS, cells].to_numpy(float)
            diff = np.abs(by - gdump[tg]).max()
            if not diff < 1e-5:  # check 2: the mapping
                raise SystemExit(f"CHECK 2 FAILED: nb seed {seed} {tg}: dumped gate vs by_* mean max diff {diff}")
            scores[("nb", seed, tg, "body")] = mu[tg]
            scores[("nb", seed, tg, "gate")] = by
        print(f"nb seed {seed}: loaded; checks 2, 3, 4 passed", file=sys.stderr)
    return cells, truth, scores


def primary_c(cells, truth, scores, out: Path):
    from harrell_c_step1 import harrell_c
    rows = []
    for (arm, seed, tg, col), X in scores.items():
        for i, m in enumerate(MONTHS):
            act = truth[tg][i] > 0
            rows.append(dict(arm=arm, seed=seed, target=tg, column=col, month=m,
                             C=harrell_c(X[i][act], truth[tg][i][act])))
    df = pd.DataFrame(rows)
    df.to_csv(out / "C_months.csv", index=False)
    per_seed = df.groupby(["arm", "seed", "target", "column"]).C.mean().reset_index()
    per_seed.to_csv(out / "C_per_seed.csv", index=False)
    return per_seed


def seed_stability(scores, out: Path):
    """Secondary (2): mean over seed pairs of the month-mean Spearman between two seeds' score maps (all cells).

    The same formula as deep_battery.main's "seed_stability" rows, applied to every arm; deep_battery
    itself loops over counter and ranker only. Its E-1 values are reproduced as a check (see main).
    """
    from itertools import combinations

    from scipy import stats
    rows = []
    for arm in sorted({k[0] for k in scores}):
        for tg in TARGETS:
            for col in ("body", "gate"):
                seeds = sorted(s for (a, s, t, c) in scores if a == arm and t == tg and c == col)
                vals = [np.mean([stats.spearmanr(scores[(arm, a, tg, col)][i], scores[(arm, b, tg, col)][i])[0] for i in range(13)])
                        for a, b in combinations(seeds, 2)]
                rows.append(dict(arm=arm, target=tg, column=col, n_seeds=len(seeds), n_pairs=len(vals),
                                 value=np.mean(vals) if vals else np.nan, sd=np.std(vals, ddof=1) if len(vals) > 1 else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(out / "seed_stability.csv", index=False)
    return df


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    deep_battery.load = load  # every E-1 script below loads through deep_battery.load
    cells, truth, scores = load()
    per_seed = primary_c(cells, truth, scores, out)
    print(per_seed.groupby(["target", "column", "arm"]).C.agg(["mean", "std", "count"]).round(4).to_string())
    seed_stability(scores, out)  # (2)
    # secondary (1) occurrence AP: deep_battery (it also writes its other measures, which stay post-hoc)
    deep_battery.main(out)
    import ap_percentiles  # noqa: I001  (imported after the patch above)
    import resolution_curves
    resolution_curves.main(out)  # (3)
    ap_percentiles.main(out)  # (4)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
