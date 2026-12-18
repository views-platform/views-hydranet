# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 9: (a) error of each branch of log_interval at the switching point h*max(1,c) = 0.1;
(b) where the page's float64 formula loses digits as y moves below the centre."""

import numpy as np, torch, mpmath as mp
import lnproto as L, ref

print(
    "[a] log[Phi(ua+h) - Phi(ua)] at the switch h*max(1,c) = 0.1: absolute error, float64 and float32"
)
print("      c      series (narrow) branch        direct branch (erfcx tail / log_sf centre)")
for dt in (torch.float64, torch.float32):
    worst_s, worst_d = 0.0, 0.0
    for c in (0.0, 0.3, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 100.0, 1000.0):
        h = 0.1 / max(1.0, c)
        ua = torch.tensor(c - h / 2, dtype=dt)
        ht = torch.tensor(h, dtype=dt)
        ser = float(L.log_interval(ua, ht, tau=0.2))
        dire = float(L.log_interval(ua, ht, tau=0.05))
        true = ref.log_interval(mp.mpf(float(ua)), mp.mpf(float(ua)) + mp.mpf(float(ht)))
        es, ed = float(abs(mp.mpf(ser) - true)), float(abs(mp.mpf(dire) - true))
        worst_s, worst_d = max(worst_s, es), max(worst_d, ed)
        print(
            f"   {str(dt).split('.')[1]} c={c:7.1f}: series {es:.1e} | direct {ed:.1e}   (true value {mp.nstr(true, 8)})"
        )
    print(f"   {str(dt).split('.')[1]} worst: series {worst_s:.1e}, direct {worst_d:.1e}")

print(
    "[b] page formula, float64, form A, s = 1, y = 1: error as m/s grows (y further below the centre)"
)
for m in (0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 8.2, 8.3, 8.5, 9.0, 12.0):
    mt, st, yt = (
        torch.tensor(m, dtype=torch.float64),
        torch.tensor(1.0, dtype=torch.float64),
        torch.tensor(1.0, dtype=torch.float64),
    )
    got = float(L.page_logpmf_A(mt, st, yt))
    true = ref.logf("A", m, 1.0, 1)
    got_s = float(L.stable_logpmf_A(mt, st, yt))
    print(
        f"   m/s = {m:4.1f}: page {got:12.6f}, true {float(true):12.6f}, page error {float(abs(mp.mpf(got) - true)) if np.isfinite(got) else float('inf'):.1e} | stable error {float(abs(mp.mpf(got_s) - true)):.1e}"
    )
print("[c] page formula, float64 and float32, form A at (0.9, 1.9): error as y grows")
for dt in (torch.float64, torch.float32):
    row = []
    for y in (1e3, 1e4, 1e5, 3e5, 1e6, 1e7, 1e8, 1e9):
        mt, st, yt = (
            torch.tensor(0.9, dtype=dt),
            torch.tensor(1.9, dtype=dt),
            torch.tensor(y, dtype=dt),
        )
        got = float(L.page_logpmf_A(mt, st, yt))
        true = ref.logf("A", float(mt), float(st), int(y))
        gs = float(L.stable_logpmf_A(mt, st, yt))
        row.append(
            f"y={y:.0e}: page {float(abs(mp.mpf(got) - true)) if np.isfinite(got) else float('inf'):.0e} stable {float(abs(mp.mpf(gs) - true)):.0e}"
        )
    print(f"   {str(dt).split('.')[1]}: " + " | ".join(row))
