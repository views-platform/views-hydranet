"""Does the NB body's predicted mean grow with the size of a cell's violence?

Reads the calm_binomial rehearsal's saved body means (bodymean_origin*.npz, views-hydranet 0.3.0,
40 lessons) and recorded deaths (cached land data, lr_*_best). No model is run.

For each origin o, the last known month is L = 121 + o; step h forecasts month L + h.
Groups cells by the deaths recorded in month L (what "same as last month" would predict)
and by the deaths recorded in the forecast month (truth). Reports medians of:
  body mean mu (deaths, not gated), gated mean p*mu, last-month deaths, truth.
And, over all cells, the sum of p*mu against the sum of truth (overall bias).
"""
import glob, json, sys
import numpy as np, pandas as pd

BM = sys.argv[1]        # folder with bodymean_origin*.npz
RAW = sys.argv[2]       # cached raw parquet with lr_*_best, row, col
TARGETS = ["lr_sb_best", "lr_ns_best", "lr_os_best"]
STEPS = [1, 6, 12, 18, 24, 36]
BINS = [("0", 0, 0), ("1-3", 1, 3), ("4-100", 4, 100), (">100", 101, np.inf)]

raw = pd.read_parquet(RAW, columns=TARGETS + ["row", "col"]).reset_index()
months = sorted(raw.month_id.unique())
r = (359 - (raw.row.astype(int) - 1)).values  # north-up flip, row_offset 1
c = (raw.col.astype(int) - 1).values
cells = np.unique(r * 720 + c)
cr, cc = cells // 720, cells % 720
cube = {}
m_idx = raw.month_id.values - months[0]
for t in TARGETS:
    a = np.zeros((len(months), 360, 720), np.float32)
    a[m_idx, r, c] = raw[t].values
    cube[t] = a
def truth(t, month):
    return cube[t][month - months[0]][cr, cc]

out = {}
files = sorted(glob.glob(f"{BM}/bodymean_origin*.npz"))
acc = {}
for f in files:
    d = np.load(f)
    o = int(d["origin"]); L = 121 + o
    mu, gate = d["mu"], d["gate"]
    for k, t in enumerate(TARGETS):
        last = truth(t, L)
        for h in STEPS:
            if L + h > months[-1]:
                continue
            y = truth(t, L + h)
            m = mu[h - 1, k][cr, cc]
            p = gate[h - 1][cr, cc, k]
            a = acc.setdefault((t, h), {"last": [], "y": [], "mu": [], "pmu": []})
            a["last"].append(last); a["y"].append(y); a["mu"].append(m); a["pmu"].append(p * m)
for (t, h), a in sorted(acc.items()):
    last, y, mu_, pmu = (np.concatenate(a[k]) for k in ("last", "y", "mu", "pmu"))
    row = {"n_origins": len(a["y"]), "sum_pmu_over_sum_truth": float(pmu.sum() / max(y.sum(), 1)),
           "by_last_month": {}, "by_truth": {}}
    for name, lo, hi in BINS:
        for key, g in (("by_last_month", last), ("by_truth", y)):
            s = (g >= lo) & (g <= hi)
            if s.sum() == 0:
                continue
            row[key][name] = {"n": int(s.sum()),
                              "median_last": float(np.median(last[s])),
                              "median_truth": float(np.median(y[s])),
                              "median_mu": float(np.median(mu_[s])),
                              "median_pmu": float(np.median(pmu[s])),
                              "mean_truth": float(y[s].mean()),
                              "mean_pmu": float(pmu[s].mean())}
    out[f"{t}|h{h}"] = row
print(json.dumps(out, indent=1))
