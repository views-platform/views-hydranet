# ruff: noqa: E501  (analysis script, not package code)
"""POST-HOC, NOT PRE-REGISTERED (Simon, 2026-12-11: "how much does the NB fall off as we go through the horizon?").

The NB models of E-2 at steps 1, 18 and 36, scored with the E-3 scorer (`horizon.score`) next to the
E-1 count body. Three NB columns, all from the body-mean dump (16-pass averages, all 36 steps):
  nb_body  = mu (the un-composed NB mean, as scored in E-2)
  nb_gate  = the gate
  nb_model = gate * mu (the soft_gate model's expected deaths)
Checks: NB step-1 mu and gate equal the E-2 cache exactly; the count body's results equal E-3's CSVs
(the scorer was split into load + score after E-3; this shows the split changed nothing).

Usage: python nb_horizon.py <outdir>
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import horizon  # noqa: E402

NB = Path("/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-06_nb_realrun")
E2_CACHE = HERE.parents[1] / "2026-12-06_nb_arm_prereg" / "scoring" / "cache"
ORIGIN0 = 335  # volume index of the origin whose step 1 is month 457
SCRATCH = Path("/tmp/claude-1000/-home-simon-Documents-scripts-views-platform-views-hydranet/1aa67234-87c0-4cb7-8a95-e7bdf2827ad4/scratchpad")


def nb_forecasts(cells):
    fc = {}
    for name, seed in horizon.SEED.items():
        d = NB / name / f"{name}_sampler"
        fr = pd.read_parquet(d / "raw" / "calibration_datafactory_df.parquet", columns=["row", "col", "month_id"],
                             filters=[("month_id", "==", 457)]).reset_index()
        gid = "priogrid_id" if "priogrid_id" in fr.columns else "priogrid_gid"
        fr = fr.drop_duplicates(gid).set_index(gid).loc[cells]
        h, w = 360 - fr["row"].to_numpy(int), fr["col"].to_numpy(int) - 1
        arc = d / "body_mean.tar.zst"
        members = [m for m in subprocess.run(["tar", "-I", "zstd", "-tf", str(arc)], capture_output=True, text=True, check=True).stdout.split() if m.endswith(".npz")]
        per = {(c, tg, k): [None] * 13 for c in ("nb_body", "nb_gate", "nb_model") for tg in horizon.TARGETS for k in horizon.STEPS}
        for mem in members:
            with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
                subprocess.run(["tar", "-I", "zstd", "-xf", str(arc), "-C", tmp, mem], check=True)
                z = np.load(Path(tmp) / mem)
                i = int(z["origin"]) - ORIGIN0
                assert 0 <= i < 13 and int(z["n_passes"]) == 16
                for k in horizon.STEPS:
                    for j, tg in enumerate(horizon.TARGETS):
                        mu = z["mu"][k - 1, j, h, w].astype(float)
                        g = z["gate"][k - 1, h, w, j].astype(float)
                        assert np.isfinite(mu).all() and np.isfinite(g).all()
                        per[("nb_body", tg, k)][i], per[("nb_gate", tg, k)][i], per[("nb_model", tg, k)][i] = mu, g, g * mu
        c = np.load(E2_CACHE / f"nb_seed{seed}_step1.npz")
        for (col, tg, k), v in per.items():
            fc[(col, seed, tg, k)] = np.stack(v)
        for tg in horizon.TARGETS:
            dm = np.abs(fc[("nb_body", seed, tg, 1)] - c[f"mu_{tg}"]).max()
            dg = np.abs(fc[("nb_gate", seed, tg, 1)] - c[f"gate_{tg}"]).max()
            print(f"check NB step 1 = E-2 cache, seed {seed} {tg}: mu {dm:.1e}, gate {dg:.1e}", flush=True)
            if dm > 0 or dg > 0:
                raise SystemExit("NB step-1 check failed")
    return fc


def main(out: Path):
    cells = horizon.cell_ids()
    hist = horizon.load_truth(cells)
    fc = {k: v for k, v in horizon.load_forecasts(cells).items() if k[0] == "counter"}
    fc.update(nb_forecasts(cells))
    cm = horizon.score(fc, hist, ("counter", "nb_body", "nb_gate", "nb_model"), out)
    e3 = pd.read_csv(HERE / "results_2026-12-07" / "C_months.csv")
    key = ["arm", "seed", "target", "step", "month"]
    a = cm[cm.arm == "counter"].set_index(key).C
    b = e3[e3.arm == "counter"].set_index(key).C.loc[a.index]
    print(f"check counter = E-3: max |C diff| = {np.abs(a.values - b.values).max():.1e}")
    if np.abs(a.values - b.values).max() > 1e-12:  # float rounding only (first run: 5.6e-17)
        raise SystemExit("counter check failed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
