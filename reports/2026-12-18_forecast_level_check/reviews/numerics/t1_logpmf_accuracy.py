# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 1: accuracy of the log-probabilities against mpmath (80 digits), float64 and float32."""

import math, sys
import numpy as np, torch, mpmath as mp
import lnproto as L, ref

SETS = [(0.9, 1.9), (-2.7, 2.9), (-18.0, 4.9), (5.0, 0.3), (-40.0, 6.0), (8.0, 3.0)]
YS = [1, 2, 5, 10, 100, 1e3, 1e4, 1e5, 3e5]
METHODS = {
    "A": [("page", L.page_logpmf_A), ("stable", L.stable_logpmf_A)],
    "B": [("page", L.page_logpmf_B), ("stable", L.stable_logpmf_B)],
    "C": [("plain", L.logpdf_C)],
    "Acont": [("page", L.page_logpdf_Acont), ("stable", L.stable_logpdf_Acont)],
}


def fmt(x):
    if math.isnan(x):
        return "   NaN "
    if math.isinf(x):
        return "   inf "
    return f"{x:7.0e}"


def err(form, fn, dt, m, s, ys):
    mt, st = torch.tensor(m, dtype=dt), torch.tensor(s, dtype=dt)
    yt = torch.tensor(ys, dtype=dt)
    got = fn(mt.expand_as(yt), st.expand_as(yt), yt).double().numpy()
    out, refs = [], []
    for y, g in zip(ys, got):
        r = ref.logf(form, float(mt), float(st), int(y))
        refs.append(float(r))
        out.append(
            float(abs(mp.mpf(float(g)) - r))
            if np.isfinite(g)
            else (float("nan") if np.isnan(g) else float("inf"))
        )
    return out, refs


print("ABSOLUTE error of the log-probability (= relative error of the probability when small).")
print("Reference: mpmath 80 digits, evaluated at the float value of (m, s) actually passed.\n")
for form in ("A", "B", "C", "Acont"):
    for name, fn in METHODS[form]:
        for dt in (torch.float64, torch.float32):
            print(f"--- form {form}, {name} formula, {str(dt).split('.')[1]}")
            print("  (m, s)        " + "".join(f"{'y=%g' % y:>9s}" for y in YS))
            for m, s in SETS:
                e, refs = err(form, fn, dt, m, s, YS)
                print(f"  ({m:6.1f},{s:4.1f}) " + "".join(f"  {fmt(x)}" for x in e))
            if name in ("page", "plain") and dt == torch.float64:
                print("  true log-probability, for scale:")
                for m, s in SETS:
                    _, refs = err(form, fn, dt, m, s, YS)
                    print(f"  ({m:6.1f},{s:4.1f}) " + "".join(f"{r:9.1f}" for r in refs))
            print()

# ---------------- dense random grid
rng = np.random.default_rng(0)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
ms = rng.uniform(-50, 15, N)
ss = np.exp(rng.uniform(np.log(0.05), np.log(8.0), N))
ys = np.floor(np.exp(rng.uniform(0, np.log(1e6), N)))
ys[: N // 6] = 1.0
print(f"=== random grid, N={N}: m~U(-50,15), s~logU(0.05,8), y~logU{{1..1e6}} (1/6 forced to y=1)")
print(
    "    points whose true log-probability is below -1e5 are excluded (never reached in practice)"
)
for form in ("A", "B", "C", "Acont"):
    for name, fn in METHODS[form]:
        for dt in (torch.float64, torch.float32):
            mt, st, yt = (torch.tensor(a, dtype=dt) for a in (ms, ss, ys))
            got = fn(mt, st, yt).double().numpy()
            errs, bad, worst = [], 0, None
            for i in range(N):
                r = ref.logf(form, float(mt[i]), float(st[i]), int(ys[i]))
                if r < -1e5:
                    continue
                if not np.isfinite(got[i]):
                    bad += 1
                    if worst is None:
                        worst = (ms[i], ss[i], ys[i], float(r), got[i])
                    continue
                errs.append((float(abs(mp.mpf(float(got[i])) - r)), i, float(r)))
            ev = np.array([e[0] for e in errs])
            j = int(np.argmax(ev))
            i = errs[j][1]
            print(
                f"form {form:5s} {name:6s} {str(dt).split('.')[1]}: not finite {bad:4d}/{len(errs) + bad}"
                f" | abs err median {np.median(ev):.1e} p99 {np.quantile(ev, 0.99):.1e} max {ev.max():.1e}"
                f" | worst at m={ms[i]:.2f} s={ss[i]:.3f} y={ys[i]:.0f} (true {errs[j][2]:.2f})"
                + (
                    f" | first non-finite at m={worst[0]:.2f} s={worst[1]:.3f} y={worst[2]:.0f} true {worst[3]:.2f} got {worst[4]}"
                    if worst
                    else ""
                )
            )
