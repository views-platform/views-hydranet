# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Section 3 gradients: exact (autograd, float64) vs the page's density-limit formulas; NB gradient."""

import math
import torch

torch.set_default_dtype(torch.float64)
N = torch.distributions.Normal(0.0, 1.0)
log_ndtr = torch.special.log_ndtr


def logdiff(La, Lb):  # log(exp(La)-exp(Lb)), La>Lb
    return La + torch.log1p(-torch.exp(Lb - La))


def nll_A(m, s, y):
    a = log_ndtr(-(torch.log(y) - m) / s)
    b = log_ndtr(-(torch.log(y + 1) - m) / s)
    return -(logdiff(a, b) - log_ndtr(m / s))


def nll_B(m, s, y):  # y>=2 ; y==1 handled apart
    if float(y) == 1.0:
        return -log_ndtr(-m / s)
    a = log_ndtr(-(torch.log(y - 1) - m) / s)
    b = log_ndtr(-(torch.log(y) - m) / s)
    return -logdiff(a, b)


def nll_Acont(m, s, y):  # continuous A, point density at y
    u = (torch.log(y) - m) / s
    return (
        0.5 * u * u + torch.log(s) + torch.log(y) + 0.5 * math.log(2 * math.pi) + log_ndtr(m / s)
    )


def lam(a):  # phi(a)/Phi(a)
    return torch.exp(N.log_prob(a) - log_ndtr(a))


def limit_A(m, s, x):  # page's formulas evaluated at u(x)
    u = (torch.log(x) - m) / s
    return (lam(m / s) - u) / s, (1 - u * u) / s - (m / s**2) * lam(m / s)


def grads(f, m, s, y):
    m = torch.tensor(m, requires_grad=True)
    s = torch.tensor(s, requires_grad=True)
    v = f(m, s, torch.tensor(float(y)))
    gm, gs = torch.autograd.grad(v, (m, s))
    return gm.item(), gs.item()


def fd(f, m, s, y, h=1e-6):
    y = torch.tensor(float(y))
    m = torch.tensor(m)
    s = torch.tensor(s)
    return ((f(m + h, s, y) - f(m - h, s, y)) / (2 * h)).item(), (
        (f(m, s + h, y) - f(m, s - h, y)) / (2 * h)
    ).item()


for m, s, name in [
    (-2.67, 2.86, "state-based pooled"),
    (-18.05, 4.89, "one-sided pooled"),
    (3.0, 1.0, "bulk above 1 (m=3,s=1)"),
    (0.0, 0.5, "narrow (m=0,s=0.5)"),
]:
    print(
        f"\nFORM A  m={m} s={s}  [{name}]   lambda(m/s)/s = {(lam(torch.tensor(m / s)) / s).item():.5f}"
    )
    print(
        "      y | exact dm (autograd)  finite-diff | page limit at u(y)  err | limit at u(y+1/2)  err || exact ds | page limit u(y) err | u(y+1/2) err | continuous-A point dm, ds"
    )
    for y in (1, 2, 5, 10, 100, 1000, 100000, 300000):
        gm, gs = grads(nll_A, m, s, y)
        fm, fs = fd(nll_A, m, s, y)
        lm, ls = limit_A(torch.tensor(m), torch.tensor(s), torch.tensor(float(y)))
        hm, hs = limit_A(torch.tensor(m), torch.tensor(s), torch.tensor(float(y) + 0.5))
        cm, cs = grads(nll_Acont, m, s, y)
        print(
            f" {y:6d} | {gm:+.6f} {fm:+.6f} | {lm.item():+.6f} {lm.item() - gm:+.2e} | {hm.item():+.6f} {hm.item() - gm:+.2e} || {gs:+.6f} | {ls.item():+.6f} {ls.item() - gs:+.2e} | {hs.item():+.6f} {hs.item() - gs:+.2e} | {cm:+.6f} {cs:+.6f}"
        )

for m, s in [(0.86, 1.95), (0.26, 1.91)]:
    print(
        f"\nFORM B  m={m} s={s}: exact dm, ds (autograd) vs density limit -u/s, (1-u^2)/s evaluated at x=y-1/2 (y>=2); y=1 closed form lambda(-m/s)/s"
    )
    for y in (1, 2, 3, 5, 10, 100, 1000, 100000):
        gm, gs = grads(nll_B, m, s, y)
        if y == 1:
            a = torch.tensor(-m / s)
            cm_ = (lam(a) / s).item()
            cs_ = (lam(a) * (m / s**2)).item()
            print(f" {y:6d} | dm {gm:+.6f} closed {cm_:+.6f} | ds {gs:+.6f} closed {cs_:+.6f}")
        else:
            u = (math.log(y - 0.5) - m) / s
            print(
                f" {y:6d} | dm {gm:+.6f} limit {-u / s:+.6f} err {-u / s - gm:+.2e} | ds {gs:+.6f} limit {(1 - u * u) / s:+.6f} err {(1 - u * u) / s - gs:+.2e}"
            )

print(
    "\nNB: d(-log NB)/d(log mu) autograd vs -(y-mu)*theta/(theta+mu);  zero-truncated NB vs -(y - mu/(1-p0))*theta/(theta+mu)"
)


def nb_logpmf(y, mu, th):
    return (
        torch.lgamma(y + th)
        - torch.lgamma(th)
        - torch.lgamma(y + 1)
        + th * torch.log(th / (th + mu))
        + y * torch.log(mu / (th + mu))
    )


for y, mu, th in [
    (1, 0.5, 0.01),
    (10, 3.0, 0.3),
    (1000, 50.0, 0.05),
    (100000, 200.0, 0.001),
    (5, 20.0, 2.0),
]:
    lmu = torch.tensor(math.log(mu), requires_grad=True)
    th_ = torch.tensor(th)
    y_ = torch.tensor(float(y))
    (g,) = torch.autograd.grad(-nb_logpmf(y_, torch.exp(lmu), th_), lmu)
    f = -(y - mu) * th / (th + mu)
    lmu2 = torch.tensor(math.log(mu), requires_grad=True)
    mu2 = torch.exp(lmu2)
    p0 = (th_ / (th_ + mu2)) ** th_
    (g2,) = torch.autograd.grad(-(nb_logpmf(y_, mu2, th_) - torch.log1p(-p0)), lmu2)
    p0v = (th / (th + mu)) ** th
    f2 = -(y - mu / (1 - p0v)) * th / (th + mu)
    print(
        f" y={y} mu={mu} theta={th}: NB autograd {g.item():+.8f} formula {f:+.8f} | ZTNB autograd {g2.item():+.8f} formula {f2:+.8f}"
    )
