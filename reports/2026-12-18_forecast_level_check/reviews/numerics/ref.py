# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""High-precision references (mpmath, 80 digits; interval probabilities are taken from the side
of the normal curve where they do not cancel, so 80 digits are enough everywhere)."""

import mpmath as mp

mp.mp.dps = 80
R2 = mp.sqrt(2)


def SN(u):
    return mp.erfc(u / R2) / 2


def phi(u):
    return mp.exp(-u * u / 2) / mp.sqrt(2 * mp.pi)


def u_of(x, m, s):
    return (mp.log(x) - m) / s


def interval(ua, ub):
    """Phi(ub) - Phi(ua), ua < ub."""
    if ua + ub > 0:
        return SN(ua) - SN(ub)
    return SN(-ub) - SN(-ua)


def log_interval(ua, ub):
    if ua < 0 < ub:
        return mp.log1p(-(SN(-ua) + SN(ub)))
    return mp.log(interval(ua, ub))


def log_cut(m, s):
    """log Phi(m/s) = log S_N(-m/s)."""
    if m / s > 5:
        return mp.log1p(-SN(m / s))
    return mp.log(SN(-m / s))


def logf(form, m, s, y):
    m, s, y = mp.mpf(m), mp.mpf(s), mp.mpf(y)
    if form == "A":
        return log_interval(u_of(y, m, s), u_of(y + 1, m, s)) - log_cut(m, s)
    if form == "B":
        if y == 1:
            return mp.log(SN(m / s))
        return log_interval(u_of(y - 1, m, s), u_of(y, m, s))
    u = u_of(y, m, s)
    c = -mp.log(y) - mp.log(s) - mp.log(2 * mp.pi) / 2 - u * u / 2
    if form == "C":
        return c
    if form == "Acont":
        return c - log_cut(m, s)
    raise ValueError(form)


def grad(form, m, s, y):
    """(d logf/dm, d logf/ds), analytic, high precision."""
    m, s, y = mp.mpf(m), mp.mpf(s), mp.mpf(y)

    def dS(u):  # (dS/dm, dS/ds) of S_N(u(x))
        return phi(u) / s, phi(u) * u / s

    def cut():  # d/dm, d/ds of log Phi(m/s)
        lam = phi(m / s) / (SN(-m / s) if m < 0 else 1 - SN(m / s))
        return lam / s, -lam * m / s**2

    if form == "A":
        ua, ub = u_of(y, m, s), u_of(y + 1, m, s)
        P = interval(ua, ub)
        da, db, dc = dS(ua), dS(ub), cut()
        return (da[0] - db[0]) / P - dc[0], (da[1] - db[1]) / P - dc[1]
    if form == "B":
        if y == 1:
            ub = -m / s
            P = SN(-ub)
            db = dS(ub)
            return -db[0] / P, -db[1] / P
        ua, ub = u_of(y - 1, m, s), u_of(y, m, s)
        P = interval(ua, ub)
        da, db = dS(ua), dS(ub)
        return (da[0] - db[0]) / P, (da[1] - db[1]) / P
    u = u_of(y, m, s)
    gm, gs = u / s, (u * u - 1) / s
    if form == "C":
        return gm, gs
    dc = cut()
    return gm - dc[0], gs - dc[1]


def upper_quantile(logp):
    """u with log S_N(u) = logp (any logp < 0), by Newton in the log domain."""
    logp = mp.mpf(logp)
    u = mp.sqrt(-2 * logp) if logp < -2 else mp.mpf(0)
    for _ in range(200):
        f = mp.log(SN(u)) - logp
        step = f / (phi(u) / SN(u))
        u = u + step
        if abs(step) < mp.mpf(10) ** -50:
            break
    return u
