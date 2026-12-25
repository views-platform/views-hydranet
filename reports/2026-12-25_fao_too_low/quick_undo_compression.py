"""Quick test: undo the body's compression with a 3-number map fitted on the same model's earlier month-1 forecasts."""
import sys
from pathlib import Path
import numpy as np
F = Path("reports/2026-12-25_fao_too_low").resolve()
sys.path.insert(0, str(F)); sys.path.insert(0, str(F.parents[0] / "2026-12-24_scaling_plan"))
from bodies import LOG_FLOOR
from compose2 import DRAWS, Record
from score_run import FIRST_MONTH, TARGETS, Recorded
V = "/home/simon/Documents/scripts/views_platform/views-models/reports/2026-12-24_scaling_runs"
STEPS = (1, 18, 36)
EDGES = np.array([0.5, 9.5, 99.5, 999.5]); NAMES = ["0", "1-9", "10-99", "100-999", "1000+"]
MIN_EARLIER = 4

def design(mu):
    return np.column_stack([np.ones_like(mu), mu, np.log(mu)])

def poisson_fit(x, y):
    """Poisson maximum likelihood: Newton steps with halving, on centred and scaled columns."""
    centre, scale = x[:, 1:].mean(0), x[:, 1:].std(0)
    z = np.column_stack([x[:, 0], (x[:, 1:] - centre) / scale])
    beta = np.zeros(z.shape[1]); beta[0] = np.log(y.mean())

    def loss(b):
        eta = z @ b
        return (np.exp(eta) - y * eta).sum()

    now = loss(beta)
    for _ in range(500):
        m = np.exp(z @ beta)
        step = np.linalg.solve(z.T @ (z * m[:, None]), z.T @ (y - m))
        size = 1.0
        while not loss(beta + size * step) < now and size > 1e-12:
            size /= 2
        beta = beta + size * step
        new = loss(beta)
        if now - new < 1e-9 * abs(now):
            out = beta.copy()
            out[1:] = beta[1:] / scale
            out[0] = beta[0] - (beta[1:] * centre / scale).sum()
            return out
        now = new
    raise RuntimeError("the fit did not settle")


def deviance(y, m):
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0.0)
    return 2 * (t - (y - m)).sum()

for run, rec, dea in (("A", f"{V}/run_A_calibration/record_calibration", f"{V}/run_A_calibration/model/raw/calibration_datafactory_df.parquet"),
                      ("B", f"{V}/run_B_validation/record_validation", f"{V}/run_B_validation/model/raw/validation_datafactory_df.parquet")):
    record = Record(rec)
    recorded = Recorded(dea, record.origins[0] + FIRST_MONTH - 35)
    h = [s - 1 for s in STEPS]
    mus, ys, prevs = [], [], []
    for origin in record.origins:
        last = origin + FIRST_MONTH
        mu = np.zeros((len(STEPS), 3, len(record.cells)))
        for t in range(DRAWS):
            with np.load(record.folder / f"origin{origin}_t{t}.npz") as f:
                mu += np.exp(np.maximum(f["log_mu"][h].astype(np.float64), LOG_FLOOR)) / DRAWS
        mus.append(mu)
        ys.append(np.stack([recorded.get(k, last + np.array(STEPS), record.cells) for k in range(3)], axis=1))
        prevs.append(np.stack([recorded.get(k, np.array([last]), record.cells)[0] for k in range(3)]))
    for k in range(3):
        tot = {}
        dev = np.zeros((len(STEPS), 2)); coefs = []
        for j in range(MIN_EARLIER, len(record.origins)):
            x = np.concatenate([mus[i][0, k] for i in range(j)]); y = np.concatenate([ys[i][0, k] for i in range(j)])
            beta = poisson_fit(design(x), y)
            coefs.append(beta)
            b = np.digitize(prevs[j][k], EDGES)
            for s in range(len(STEPS)):
                m0 = mus[j][s, k]; m1 = np.exp(design(m0) @ beta); yy = ys[j][s, k]
                dev[s] += [deviance(yy, m0), deviance(yy, m1)]
                for g in range(len(NAMES)):
                    u = b == g
                    a = tot.setdefault((s, g), np.zeros(4)); a += [yy[u].sum(), m0[u].sum(), m1[u].sum(), m1[u].max() if u.any() else 0]
        c = np.array(coefs)
        print(f"\nrun {run} {TARGETS[k][3:5]}: fitted a, b, c first / last start month: {np.round(c[0],3)} / {np.round(c[-1],3)}")
        for s, step in enumerate(STEPS):
            print(f"  month {step}: Poisson deviance body {dev[s,0]:.0f}, mapped {dev[s,1]:.0f} ({100*(dev[s,1]/dev[s,0]-1):+.0f}%)")
            line = []
            ty = tm0 = tm1 = 0
            for g, name in enumerate(NAMES):
                yv, a0, a1, mx = tot[(s, g)]
                ty += yv; tm0 += a0; tm1 += a1
                if yv > 0: line.append(f"{name}: {100*a0/yv:.0f}%->{100*a1/yv:.0f}%")
            print(f"     all cells: {100*tm0/ty:.0f}% -> {100*tm1/ty:.0f}% of recorded deaths | by deaths last month: " + "; ".join(line))
