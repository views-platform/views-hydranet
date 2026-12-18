# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Exact (to ~1e-12) reference numbers for forms A and B and their continuous versions."""

import numpy as np, mpmath as mp
from scipy.special import log_ndtr
import ref


def S_np(x, m, s):
    return np.exp(log_ndtr(-(np.log(x) - m) / s))


def tail_sum(m, s, K0):
    """sum_{k > K0} S(k): Euler-Maclaurin from K0+1 with the closed-form integral."""
    m_, s_ = mp.mpf(m), mp.mpf(s)
    K = mp.mpf(K0 + 1)
    u = ref.u_of(K, m_, s_)
    integral = mp.exp(m_ + s_ * s_ / 2) * ref.SN(u - s_) - K * ref.SN(
        u
    )  # int_K^inf S(x) dx = E[(Z-K)+]
    return integral + ref.SN(u) / 2 + ref.phi(u) / (12 * s_ * K)


def stats(form, m, s, K0=2_000_000, thresholds=(10, 100, 1000, 10_000, 1_000_000), T=1000):
    m_, s_ = mp.mpf(m), mp.mpf(s)
    S = lambda x: ref.SN(ref.u_of(mp.mpf(x), m_, s_))
    S1 = ref.SN(-m_ / s_)
    k = np.arange(1, K0 + 1, dtype=np.float64)
    Sk = S_np(k, m, s)
    out = {}
    if form == "A":
        ge = lambda j: S(j) / S1  # P(y >= j)
        out["mean"] = float((mp.mpf(float(Sk.sum())) + tail_sum(m, s, K0)) / S1)
        out["mean_K0small"] = float((mp.mpf(float(Sk[:20000].sum())) + tail_sum(m, s, 20000)) / S1)
        out["partial"] = float(mp.mpf(float(Sk[:T].sum())) / S1 - T * ge(T + 1))
        EZ = mp.exp(m_ + s_ * s_ / 2) * ref.SN(-m_ / s_ - s_) / S1
        EZ2 = mp.exp(2 * m_ + 2 * s_ * s_) * ref.SN(-m_ / s_ - 2 * s_) / S1
        out["cont_gt"] = {t: float(S(t) / S1) for t in thresholds}
        out["cont_partial"] = float(
            mp.exp(m_ + s_ * s_ / 2)
            * (ref.SN(-m_ / s_ - s_) - ref.SN(ref.u_of(mp.mpf(T), m_, s_) - s_))
            / S1
        )
    else:
        ge = lambda j: S(j - 1) if j >= 2 else mp.mpf(1)
        out["mean"] = float(1 + mp.mpf(float(Sk.sum())) + tail_sum(m, s, K0))
        out["mean_K0small"] = float(1 + mp.mpf(float(Sk[:20000].sum())) + tail_sum(m, s, 20000))
        out["partial"] = float(1 + mp.mpf(float(Sk[: T - 1].sum())) - T * ge(T + 1))
        EZ = mp.exp(m_ + s_ * s_ / 2)
        EZ2 = mp.exp(2 * m_ + 2 * s_ * s_)
        out["cont_gt"] = {t: float(S(t)) for t in thresholds}
        out["cont_partial"] = float(
            mp.exp(m_ + s_ * s_ / 2) * (1 - ref.SN(ref.u_of(mp.mpf(T), m_, s_) - s_))
        )
    out["EZ"] = float(EZ)
    out["sdZ"] = float(mp.sqrt(EZ2 - EZ * EZ))
    out["p"] = {j: float(ge(j) - ge(j + 1)) for j in (1, 2, 3)}
    out["gt"] = {t: float(ge(t + 1)) for t in thresholds}
    return out
