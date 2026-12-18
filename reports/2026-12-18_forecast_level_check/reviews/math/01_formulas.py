# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Check section 2 formulas with high-precision arithmetic (mpmath) and Monte Carlo for the samplers."""

import mpmath as mp
import numpy as np
from scipy import special, stats

mp.mp.dps = 40


def S(x, m, s):
    if x <= 0:
        return mp.mpf(1)
    return mp.ncdf(-(mp.log(x) - m) / s)


def tail_sum_S(K, m, s):
    """sum_{k>K} S(k) by Euler-Maclaurin: int_K^inf S - S(K)/2 + f(K)/12-ish (density term)"""
    # int_K^inf S(x) dx = E[(Z-K)+] = exp(m+s^2/2) Phi((m+s^2-lnK)/s) - K S(K)
    I = mp.exp(m + s**2 / 2) * mp.ncdf((m + s**2 - mp.log(K)) / s) - K * S(K, m, s)
    g = mp.npdf((mp.log(K) - m) / s) / (s * K)  # density at K;  S'(K) = -g
    # sum_{k=K}^{inf} S(k) = I + S(K)/2 - S'(K)/12 + ...  => sum_{k>K} = I - S(K)/2 + g/12
    return I - S(K, m, s) / 2 + g / 12


cases = [
    (-2.67, 2.86),
    (-2.65, 2.63),
    (-18.05, 4.89),
    (0.86, 1.95),
    (0.63, 1.85),
    (0.26, 1.91),
    (2.0, 0.5),
    (-1.0, 1.0),
]
K = 200000
print(
    "FORM A: sum of pmf, mean from pmf vs from survival sum, bounds, closed form E[Z|Z>=1] vs quadrature"
)
for m, s in cases:
    m, s = mp.mpf(m), mp.mpf(s)
    S1 = S(1, m, s)
    assert abs(S1 - mp.ncdf(m / s)) < mp.mpf(10) ** -30
    Sv = [S(k, m, s) for k in range(1, K + 2)]
    pmf_sum_head = sum((Sv[i] - Sv[i + 1]) for i in range(K)) / S1  # = 1 - S(K+1)/S1
    resid = 1 - pmf_sum_head - Sv[K] / S1
    mean_head_pmf = sum((i + 1) * (Sv[i] - Sv[i + 1]) for i in range(K)) / S1
    mean_head_sf = sum(Sv[:K]) / S1  # sum_{k=1..K} S(k)/S1
    # identity: sum_{k<=K} k f(k) = sum_{k<=K} S(k)/S1 - K S(K+1)/S1
    ident = mean_head_pmf - (mean_head_sf - K * Sv[K] / S1)
    mean = (sum(Sv[:K]) + tail_sum_S(K, m, s)) / S1
    closed = mp.exp(m + s**2 / 2) * mp.ncdf(m / s + s) / mp.ncdf(m / s)
    quad = (
        mp.quad(
            lambda t: mp.exp(t) * mp.npdf((t - m) / s) / s,
            mp.linspace(0, float(m) + 12 * float(s) + 60, 60),
        )
        / S1
        if True
        else None
    )
    print(
        f" m={float(m):7.2f} s={float(s):5.2f} S1={float(S1):.4g}  1-sum_pmf-S(K+1)/S1={float(resid):.1e}  ident={float(ident):.1e}"
        f"  E[y]={float(mean):.6g}  E[Z|Z>=1]={float(closed):.6g} quad={float(quad):.6g}  E[Z|.]-E[y]={float(closed - mean):.4f}"
        f"  bounds ok={closed - 1 < mean < closed}  tail share above K: {float(tail_sum_S(K, m, s) / S1 / mean):.3g}"
    )

print("\nFORM B: sum of pmf, P(y=1), mean, bounds")
for m, s in cases:
    m, s = mp.mpf(m), mp.mpf(s)
    Sv = [S(k, m, s) for k in range(0, K + 2)]  # Sv[k] = S(k)
    # f_B(k)=S(k-1)-S(k)
    head = sum(Sv[k - 1] - Sv[k] for k in range(1, K + 1))
    resid = 1 - head - Sv[K]
    p1 = Sv[0] - Sv[1]
    mean = (
        1 + sum(Sv[1 : K + 1]) + tail_sum_S(K, m, s)
    )  # E[y] = sum_{k>=1} P(y>=k) = sum_{k>=1} S(k-1) = 1 + sum_{k>=1} S(k)
    EZ = mp.exp(m + s**2 / 2)
    print(
        f" m={float(m):7.2f} s={float(s):5.2f} resid={float(resid):.1e}  P(y=1)-Phi(-m/s)={float(p1 - mp.ncdf(-m / s)):.1e}  E[y]={float(mean):.6g} E[Z]={float(EZ):.6g}"
        f"  E[y]-E[Z]={float(mean - EZ):.4f}  bounds ok={EZ < mean < EZ + 1}"
    )

print("\nSAMPLERS (Monte Carlo, float64, n=4e6): P(y>=k) empirical vs formula")
rng = np.random.default_rng(0)
n = 4_000_000
for m, s in [(-2.67, 2.86), (-18.05, 4.89), (0.86, 1.95)]:
    U = rng.random(n)
    logV = np.log(U) + special.log_ndtr(m / s)
    zA = np.exp(m - s * special.ndtri(np.exp(logV)))
    yA = np.floor(zA)
    e = rng.standard_normal(n)
    yB = 1 + np.floor(np.exp(m + s * e))
    print(f" m={m} s={s}: min zA={zA.min():.6f}  n(yA<1)={(yA < 1).sum()}")
    for k in (1, 2, 3, 10, 100, 1000):
        pa = stats.norm.sf((np.log(k) - m) / s) / stats.norm.cdf(m / s)
        pb = stats.norm.sf((np.log(k - 1) - m) / s) if k > 1 else 1.0
        ea, eb = (yA >= k).mean(), (yB >= k).mean()
        print(
            f"   k={k:5d}  A: emp {ea:.5f} formula {pa:.5f} z={(ea - pa) / np.sqrt(pa * (1 - pa) / n + 1e-300):+.2f}   B: emp {eb:.5f} formula {pb:.5f} z={(eb - pb) / np.sqrt(pb * (1 - pb) / n + 1e-300):+.2f}"
        )
