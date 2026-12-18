# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Own refit of every form on the recorded data, pooled per kind of violence. Months 121-562, land_gaul cells, y>=1."""

import numpy as np
from scipy import special, stats
import lib

T = (2, 3, 10, 100, 1000, 10000)
df = lib.load()
print(
    f"months {df.month_id.min()}-{df.month_id.max()}, cells {df.priogrid_id.nunique()}, rows {len(df):,}"
)
store = {}
for tg, name in lib.TYPES:
    yy = df.loc[df[tg] >= 1, tg].to_numpy(float)
    below1 = int(((df[tg] > 0) & (df[tg] < 1)).sum())
    frac = float((yy != np.round(yy)).mean())
    y = np.floor(yy)
    vals, cnts = np.unique(y, return_counts=True)
    n = len(y)
    t = np.log(y)
    print(
        f"\n===== {name}: n = {n:,} cell-months with deaths >= 1 (values strictly between 0 and 1: {below1}; not whole: {frac:.5f}); total {y.sum():,.0f}; largest {y.max():,.0f}; mean {y.mean():.4f}"
    )
    print(
        f"  share of cell-months at y=1,2,3: {(y == 1).mean():.4f} {(y == 2).mean():.4f} {(y == 3).mean():.4f}; at y<=3: {(y <= 3).mean():.4f}"
    )
    print(
        f"  ln y: mean {t.mean():.4f}  sd {t.std():.4f}  mean(t^2)/mean(t)^2 = {np.mean(t * t) / t.mean() ** 2:.4f} (continuous cut lognormal has a finite best fit only if this is < 2);"
        f" same with t=ln(y+1/2): {np.mean(np.log(y + 0.5) ** 2) / np.mean(np.log(y + 0.5)) ** 2:.4f}"
    )
    forms = {
        "A interval (page Form A)": (lib.lp_A_int, lib.sf_A, lib.mean_A_int),
        "A continuous, point lik.": (lib.lp_A_pt, lib.sf_A, lib.mean_A_cont),
        "B (page Form B)": (lib.lp_B, lib.sf_B, lib.mean_B),
        "C plain, point lik.": (lib.lp_C_pt, lib.sf_C, lib.mean_C),
        "C plain, interval [y,y+1)": (lib.lp_C_int, lib.sf_C, lib.mean_C),
        "C plain, interval [y-.5,y+.5)": (lib.lp_C_mid, lib.sf_C, lib.mean_C),
        "round-to-nearest cut at 1/2": (
            lib.lp_Ahalf,
            lambda t_, m, s: np.exp(lib.L(t_ - 0.5, m, s) - lib.L(0.5, m, s)),
            None,
        ),
    }
    res = {}
    for label, (lp, sf, mean) in forms.items():
        m, s, f, runs = lib.fit(lp, vals, cnts)
        res[label] = (m, s, f)
        spread = sorted(r[2] - f for r in runs)
        far = [(round(r[0], 3), round(r[1], 3)) for r in runs if r[2] - f < 1e-3]
        mn = mean(m, s) if mean is not None else float("nan")
        print(
            f"  {label:32s} m={m:10.4f} s={s:8.4f}  Phi(m/s)={stats.norm.cdf(m / s):.5g}  nll/n={f / n:.5f}  mean={mn:10.3f}  "
            + "  ".join(f">={tt}: {n * sf(tt, m, s):9.1f}" for tt in T)
        )
        print(
            f"      starts: nll - best = {[f'{d:.3g}' for d in spread]}; (m,s) of runs within 1e-3: {far}"
        )
    # closed form check for C point
    print(f"  C point closed form: m = mean ln y = {t.mean():.4f}, s = sd ln y = {t.std():.4f}")
    print(
        f"  observed:                         mean={y.mean():10.3f}  "
        + "  ".join(f">={tt}: {(y >= tt).sum():9d}" for tt in T)
    )
    store[name] = (vals, cnts, n, res)

    # page's numbers
    pg = {
        "state-based": ((-2.67, 2.86), (0.86, 1.95)),
        "non-state": ((-2.65, 2.63), (0.63, 1.85)),
        "one-sided": ((-18.05, 4.89), (0.26, 1.91)),
    }[name]
    fa = -(cnts * lib.lp_A_int(vals, *pg[0])).sum()
    fb = -(cnts * lib.lp_B(vals, *pg[1])).sum()
    print(
        f"  page Form A {pg[0]}: nll - my best = {fa - res['A interval (page Form A)'][2]:.3f};  "
        + "  ".join(f">={tt}: {n * lib.sf_A(tt, *pg[0]):9.1f}" for tt in T)
    )
    print(
        f"  page Form B {pg[1]}: nll - my best = {fb - res['B (page Form B)'][2]:.3f};  "
        + "  ".join(f">={tt}: {n * lib.sf_B(tt, *pg[1]):9.1f}" for tt in T)
    )

    # point vs interval at y = 1,2,3 at the A-interval fit and at the C-point fit
    mA, sA, _ = res["A interval (page Form A)"]
    mC, sC, _ = res["C plain, point lik."]
    print("  point density vs interval probability, y = 1,2,3,5,10,100:")
    for yv in (1, 2, 3, 5, 10, 100):
        a_pt, a_in = np.exp(lib.lp_A_pt(yv, mA, sA)), np.exp(lib.lp_A_int(yv, mA, sA))
        c_pt, c_in, c_mid = (
            np.exp(lib.lp_C_pt(yv, mC, sC)),
            np.exp(lib.lp_C_int(yv, mC, sC)),
            np.exp(lib.lp_C_mid(yv, mC, sC)),
        )
        print(
            f"    y={yv:4d} obs share {(y == yv).mean():.4f} | A at A-fit: density {a_pt:.4f} interval {a_in:.4f} ratio {a_pt / a_in:.3f} | C at C-point-fit: density {c_pt:.4f} [y,y+1) {c_in:.4f} ratio {c_pt / c_in:.3f}; [y-.5,y+.5) {c_mid:.4f} ratio {c_pt / c_mid:.3f}"
        )
    kk = np.arange(1, 2_000_001, dtype=float)
    print(
        f"    sum over whole y>=1 of the point density: A at A-fit {np.exp(lib.lp_A_pt(kk, mA, sA)).sum():.4f} ; A at its own point fit {np.exp(lib.lp_A_pt(kk, *res['A continuous, point lik.'][:2])).sum():.4f} ; C at C-point-fit {np.exp(lib.lp_C_pt(kk, mC, sC)).sum():.4f}  (1 would be a proper pmf)"
    )
    print(f"    C point fit: P(sample < 1) = Phi(-m/s) = {stats.norm.cdf(-mC / sC):.4f}")
np.save("fits.npy", {k: v[3] for k, v in store.items()}, allow_pickle=True)
