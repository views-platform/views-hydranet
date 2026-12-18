# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Continuous A with the density evaluated at y+1/2 (midpoint of [y, y+1)); P(Z<1/2) under the C point fit; A-continuous mean at the interval fit."""

import numpy as np
from scipy import stats, special
import lib

df = lib.load()
for tg, name in lib.TYPES:
    y = np.floor(df.loc[df[tg] >= 1, tg].to_numpy(float))
    n = len(y)
    vals, cnts = np.unique(y, return_counts=True)
    lp_mid = lambda v, m, s: lib.lp_A_pt(v + 0.5, m, s)
    m, s, f, runs = lib.fit(lp_mid, vals, cnts)
    mA, sA, fA, _ = lib.fit(lib.lp_A_int, vals, cnts, starts=((-3.0, 1.0), (-15.0, 1.6)))
    mC, sC = np.log(y).mean(), np.log(y).std()
    print(
        f"{name}: continuous A, density at y+1/2: m={m:.4f} s={s:.4f} S(1)={stats.norm.cdf(m / s):.4g}; all starts within {max(r[2] for r in runs) - f:.2g}; mean E[Z|Z>=1]={lib.mean_A_cont(m, s):.3f};"
        f" >=100: {n * lib.sf_A(100, m, s):.1f}, >=1000: {n * lib.sf_A(1000, m, s):.1f}, >=10000: {n * lib.sf_A(10000, m, s):.2f}"
    )
    print(
        f"   interval fit (m={mA:.4f}, s={sA:.4f}): E[Z|Z>=1] = {lib.mean_A_cont(mA, sA):.3f} against E[floor] = {lib.mean_A_int(mA, sA):.3f};  C point fit: P(Z<1/2) = {stats.norm.cdf((np.log(0.5) - mC) / sC):.4f}, P(Z<1) = {stats.norm.cdf(-mC / sC):.4f}"
    )
    al = 1 / np.log(y).mean()
    print(
        f"   limit of continuous A with point likelihood: Pareto index 1/mean(ln y) = {al:.4f}; >=100: {n * 100**-al:.1f}, >=1000: {n * 1000**-al:.1f}, >=10000: {n * 10000**-al:.1f}; mean {'infinite' if al <= 1 else al / (al - 1)}"
    )
