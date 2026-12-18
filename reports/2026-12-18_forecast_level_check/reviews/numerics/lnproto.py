# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test rig (NOT the implementation): lognormal size part, forms A, B (whole numbers), C and A-cont.

Two versions of every log-probability:
  page_*   : the formulas exactly as written on the page (section 5 pseudocode)
  stable_* : the reformulation found by this review
"""

import math
import torch

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
INV_SQRT2 = 1.0 / math.sqrt(2.0)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
LN2 = math.log(2.0)
log_ndtr = torch.special.log_ndtr
ndtri = torch.special.ndtri
erfcx = torch.special.erfcx

# ----------------------------------------------------------------------------- page formulas


def page_logpmf_A(m, s, y):
    a = log_ndtr(-(torch.log(y) - m) / s)
    b = log_ndtr(-(torch.log(y + 1) - m) / s)
    c = log_ndtr(m / s)
    return a + torch.log1p(-torch.exp(b - a)) - c


def page_logpmf_B(m, s, y):
    a = log_ndtr(-(torch.log(y - 1) - m) / s)
    b = log_ndtr(-(torch.log(y) - m) / s)
    return a + torch.log1p(-torch.exp(b - a))


def page_nll(logpmf, m, s, target):
    """Section 5 nll, literally: where(pos, -log_pmf, 0), sum / count(pos)."""
    y = torch.round(torch.expm1(target))
    pos = y >= 1
    per = torch.where(pos, -logpmf(m, s, y), torch.zeros_like(m))
    return per.sum() / pos.sum()


def page_sample_A(m, s, k, generator=None, linear=False):
    """Section 5 (log form) or section 4 (linear form, linear=True). Returns z (before floor)."""
    shape = (*m.shape, k)
    U = torch.rand(shape, generator=generator, dtype=m.dtype)
    mm, ss = m.unsqueeze(-1), s.unsqueeze(-1)
    if linear:
        V = U * torch.special.ndtr(mm / ss)
    else:
        V = torch.exp(torch.log(U) + log_ndtr(mm / ss))
    return torch.exp(mm - ss * ndtri(V))


def page_sample_B(m, s, k, generator=None):
    """Returns z = exp(m + s e); the whole-number draw is 1 + floor(z)."""
    shape = (*m.shape, k)
    e = torch.randn(shape, generator=generator, dtype=m.dtype)
    return torch.exp(m.unsqueeze(-1) + s.unsqueeze(-1) * e)


# ----------------------------------------------------------------------------- stable pieces


def log_sf(u):
    """log P(N(0,1) >= u), with a gradient that stays accurate for very large u.

    u > 1 : -u^2/2 + log(erfcx(u/sqrt2)/2)   (autograd gives -u + small correction: no cancellation)
    u <= 1: log_ndtr(-u)
    Each branch only ever sees inputs from its own region (masked inputs), so the unused branch
    cannot put a NaN into the gradient.
    """
    big = u > 1.0
    ub = torch.where(big, u, torch.ones_like(u))
    us = torch.where(big, torch.zeros_like(u), u)
    tail = -0.5 * ub * ub + torch.log(0.5 * erfcx(ub * INV_SQRT2))
    cen = log_ndtr(-us)
    return torch.where(big, tail, cen)


def hazard(u):
    """phi(u) / S(u) for the standard normal, = sqrt(2/pi) / erfcx(u/sqrt2)."""
    return SQRT_2_OVER_PI / erfcx(u * INV_SQRT2)


def log_interval(ua, h, tau=0.1):
    """log[Phi(ua + h) - Phi(ua)] for h > 0, with finite gradients.

    Three regions, chosen from the midpoint c = ua + h/2 (after mirroring so that c >= 0):
      narrow  h*max(1,|c|) < tau : midpoint series  log phi(c) + log h + log1p(poly(c, h))
      tail    lo >= 1            : erfcx form, the exponent -h*c is formed as a product
      centre  otherwise          : difference of log_sf values
    """
    c0 = ua + 0.5 * h
    flip = c0 < 0
    lo = torch.where(flip, -(ua + h), ua)  # mirrored interval [lo, lo + h], midpoint >= 0
    c = lo + 0.5 * h
    narrow = h * torch.maximum(c, torch.ones_like(c)) < tau
    tail = (~narrow) & (lo >= 1.0)
    centre = (~narrow) & (lo < 1.0)

    one, zero = torch.ones_like(h), torch.zeros_like(h)
    # narrow: series
    hn = torch.where(narrow, h, 1e-3 * one)
    cn = torch.where(narrow, c, zero)
    c2, h2 = cn * cn, hn * hn
    he2 = c2 - 1.0
    he4 = (c2 - 6.0) * c2 + 3.0
    he6 = ((c2 - 15.0) * c2 + 45.0) * c2 - 15.0
    poly = h2 * (he2 / 24.0 + h2 * (he4 / 1920.0 + h2 * he6 / 322560.0))
    v_narrow = -0.5 * c2 - LOG_SQRT_2PI + torch.log(hn) + torch.log1p(poly)
    # tail: erfcx
    lt = torch.where(tail, lo, 2.0 * one)
    ht = torch.where(tail, h, one)
    e_lo = erfcx(lt * INV_SQRT2)
    e_hi = erfcx((lt + ht) * INV_SQRT2)
    delta = -ht * (lt + 0.5 * ht) + torch.log(e_hi / e_lo)
    v_tail = -0.5 * lt * lt + torch.log(0.5 * e_lo) + torch.log(-torch.expm1(delta))
    # centre: log_ndtr difference
    lc = torch.where(centre, lo, zero)
    hc = torch.where(centre, h, one)
    La = log_sf(lc)
    Lb = log_sf(lc + hc)  # log_sf, not log_ndtr: lc + hc can be far in the tail (gradient!)
    v_centre = La + torch.log(-torch.expm1(Lb - La))
    return torch.where(narrow, v_narrow, torch.where(tail, v_tail, v_centre))


def stable_logpmf_A(m, s, y):
    """log f_A(y), y whole number >= 1.  [S(y) - S(y+1)] / S(1)."""
    ua = (torch.log(y) - m) / s
    h = torch.log1p(1.0 / y) / s  # u(y+1) - u(y), NOT log(y+1) - log(y)
    return log_interval(ua, h) - log_sf(-m / s)


def stable_logpmf_B(m, s, y):
    """log f_B(y), y whole number >= 1.  S(y-1) - S(y), with S(0) = 1."""
    first = y < 1.5
    ys = torch.where(first, 2.0 * torch.ones_like(y), y) - 1.0  # safe: never log(0)
    gen = log_interval((torch.log(ys) - m) / s, torch.log1p(1.0 / ys) / s)
    return torch.where(first, log_sf(m / s), gen)  # f_B(1) = Phi(-m/s)


def logpdf_C(m, s, y):
    """Plain lognormal density at y (form C), constant included."""
    u = (torch.log(y) - m) / s
    return -torch.log(y) - torch.log(s) - LOG_SQRT_2PI - 0.5 * u * u


def page_logpdf_Acont(m, s, y):
    """Continuous form A as given: log phi(u) - log s - log y - log_ndtr(m/s)."""
    return logpdf_C(m, s, y) - log_ndtr(m / s)


def stable_logpdf_Acont(m, s, y):
    return logpdf_C(m, s, y) - log_sf(-m / s)


def activate(raw):
    return torch.stack([raw[..., 0], torch.nn.functional.softplus(raw[..., 1])], dim=-1)


def stable_nll(logpmf, params, target, weight=None, denominator="positives"):
    """nll with the zero cells really out of the graph (safe y BEFORE the formula)."""
    m, s = params[..., 0].double(), params[..., 1].double()
    y = torch.round(torch.expm1(target.double()))
    pos = y >= 1
    ys = torch.where(pos, y, torch.ones_like(y))
    per = torch.where(pos, -logpmf(m, s, ys), torch.zeros_like(m))
    w = pos.to(per.dtype)
    if weight is not None:
        w = w * torch.broadcast_to(weight.to(per), per.shape)
    num = (per * w).sum()
    if denominator == "positives":
        den = w.sum()
    else:
        den = (
            torch.tensor(float(per.numel()), dtype=per.dtype)
            if weight is None
            else torch.broadcast_to(weight.to(per), per.shape).sum()
        )
    return (num / torch.where(den > 0, den, torch.ones_like(den))).to(params.dtype)


# ----------------------------------------------------------------------------- stable sampler


def upper_quantile(logp):
    """u with log S_N(u) = logp (logp <= 0), from ndtri. Valid while exp(logp) does not underflow."""
    lowp = logp < -LN2
    a = -ndtri(torch.exp(torch.where(lowp, logp, torch.full_like(logp, -1.0))))
    b = ndtri(-torch.expm1(torch.where(lowp, torch.full_like(logp, -0.1), logp)))
    return torch.where(lowp, a, b)


DEEP_U1 = 30.0  # beyond this the tail probability exp(log S) is close to underflow in float64


def _excess_deep(u1, E, iters=4):
    """Same equation for a cut far in the tail (u1 > DEEP_U1), without ever forming exp(log S).

    log S_N(u) = -u^2/2 + log(erfcx(u/sqrt2)/2), so
        h(d) = log S_N(u1) - log S_N(u1+d) = d*(u1 + d/2) + log(R(u1)/R(u1+d)),  R(u) = erfcx(u/sqrt2)
    (a product plus a small slowly varying term: no cancellation). Newton from the start value
    d0 = 2E/(u1 + sqrt(u1^2 + 2E)) (the root when the R term is dropped; d0 >= root), h convex.
    """
    R1 = erfcx(u1 * INV_SQRT2)
    d = 2.0 * E / (u1 + torch.sqrt(u1 * u1 + 2.0 * E))
    for _ in range(iters):
        Rd = erfcx((u1 + d) * INV_SQRT2)
        hd = d * (u1 + 0.5 * d) + torch.log(R1 / Rd)
        d = d - (hd - E) * Rd / SQRT_2_OVER_PI  # hazard(u1+d) = sqrt(2/pi)/Rd
    return d


def excess_A(m, s, E, switch=1e-5):
    """d >= 0 with  log S_N(u1 + d) = log S_N(u1) - E,  u1 = -m/s,  E >= 0 an Exponential(1) draw.

    The draw is then  z = exp(s * d) >= 1  (ln z = m + s*(u1 + d) = s*d exactly).
    small E : series  d = (E/lam)(1 - E (lam - u1) / (2 lam)),   lam = hazard(u1)   -> a product of
              non-negative numbers; the inversion would lose all digits here
    else    : d = upper_quantile(log S_N(u1) - E) - u1, which is then far above rounding noise
    deep cut (u1 > DEEP_U1): Newton on the erfcx form, see _excess_deep
    """
    u1 = (-m / s).expand_as(E)
    lam = hazard(u1)  # underflows to 0 for u1 < -37.6 (cut far below the bulk): then never 'small'
    small = E * (lam - u1) < switch * lam
    deep = (~small) & (u1 > DEEP_U1)
    lam_s = torch.where(small, lam, torch.ones_like(lam))
    xs = torch.where(small, E * (lam - u1) / lam_s, torch.zeros_like(E))
    d_series = (E / lam_s) * (1.0 - 0.5 * xs)
    u1s = torch.where(deep, torch.zeros_like(u1), u1)
    d_inv = upper_quantile(log_sf(u1s) - E) - u1s
    d = torch.where(small, d_series, d_inv)
    if bool(deep.any()):
        d = d.clone()
        d[deep] = _excess_deep(u1[deep], E[deep])
    return d


def open_uniform(shape, generator=None):
    """Uniform on the OPEN interval: the 2^52 midpoints (j + 0.5) * 2^-52, all exact in float64.

    torch.rand returns exactly 0 with probability 2^-24 (float32) or 2^-53 (float64); 0 or 1 turn
    into an infinite or a zero draw further down. Midpoints can be neither.
    """
    j = torch.floor(torch.rand(shape, generator=generator, dtype=torch.float64) * 2.0**52)
    return (j + 0.5) * 2.0**-52


def stable_sample_A(m, s, k, generator=None):
    """Form A draw, continuous z >= 1 (take floor for whole numbers). Computed in float64."""
    md, sd = m.double().unsqueeze(-1), s.double().unsqueeze(-1)
    U = open_uniform((*m.shape, k), generator)
    E = -torch.log1p(-U)  # Exponential(1), 1.1e-16 <= E <= 36.7: never 0, never infinite
    return torch.exp(sd * excess_A(md, sd, E))


def stable_sample_B(m, s, k, generator=None):
    md, sd = m.double().unsqueeze(-1), s.double().unsqueeze(-1)
    e = torch.randn((*m.shape, k), generator=generator, dtype=torch.float64)
    return torch.exp(md + sd * e)
