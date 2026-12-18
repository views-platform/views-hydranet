# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Extra checks: (alpha, c) formulas; concavity in (m/s, 1/s); mean of the other forms; Poisson-lognormal; NB pull; deaths share."""

import numpy as np
from scipy import optimize, special, stats
import lib


def lam(a):
    return np.exp(stats.norm.logpdf(a) - special.log_ndtr(a))


rng = np.random.default_rng(3)

print("1. Euler-Maclaurin remainder of the mean: E[y] of Form A with the exact sum stopped at K0")
for m, s in ((-2.6703, 2.8573), (-18.045, 4.8927)):
    print(
        f"   m={m} s={s}: "
        + "  ".join(
            f"K0={K}: {lib.sum_S_from1(m, s, K) / stats.norm.cdf(m / s):.6f}"
            for K in (100, 1000, 10000, 100000, 1000000)
        )
    )

print(
    "\n2. (alpha, c) pair, alpha=-m/s^2, c=1/s^2:  log P(Z>=x | Z>=1) = -(alpha t + c t^2/2) + log erfcx((sqrt(c) t + alpha/sqrt(c))/sqrt2) - log erfcx(alpha/sqrt(2c)),  t = ln x"
)


def logG(t, al, c):
    return (
        -(al * t + c * t * t / 2)
        + np.log(special.erfcx((np.sqrt(c) * t + al / np.sqrt(c)) / np.sqrt(2)))
        - np.log(special.erfcx(al / np.sqrt(2 * c)))
    )


for m, s in ((-2.6703, 2.8573), (-18.045, 4.8927), (-500.0, 25.0)):
    al, c = -m / s**2, 1 / s**2
    for xv in (2.0, 100.0, 1e5):
        ref = lib.L(xv, m, s) - special.log_ndtr(m / s)
        print(
            f"   m={m} s={s} (alpha={al:.4f}, c={c:.5f}) x={xv:g}: erfcx form {logG(np.log(xv), al, c):.12f}  log_ndtr form {ref:.12f}  Pareto limit -alpha*ln x = {-al * np.log(xv):.6f}"
        )
print(
    "   c -> 0 with alpha fixed at 0.8: log P(Z>=100|Z>=1): "
    + "  ".join(
        f"c={c:g}: {logG(np.log(100.0), 0.8, c):.6f}" for c in (1e-1, 1e-2, 1e-3, 1e-5, 1e-8)
    )
    + f"   Pareto: {-0.8 * np.log(100.0):.6f}"
)
print(
    "   mean E[Z|Z>=1] = exp((1/2-alpha)/c) Phi((1-alpha)/sqrt c)/Phi(-alpha/sqrt c);  approximation for alpha<1, small c: alpha*sqrt(2 pi/c)*exp((1-alpha)^2/(2c))"
)
for al, c in (
    (0.7538, 0.0418),
    (0.7538, 0.02),
    (0.7538, 0.01),
    (0.7538, 0.005),
    (1.5, 0.01),
    (1.5, 0.0001),
):
    ex = np.exp(
        (0.5 - al) / c
        + special.log_ndtr((1 - al) / np.sqrt(c))
        - special.log_ndtr(-al / np.sqrt(c))
    )
    ap = al * np.sqrt(2 * np.pi / c) * np.exp((1 - al) ** 2 / (2 * c)) if al < 1 else al / (al - 1)
    print(
        f"     alpha={al} c={c}: exact {ex:.5g}   {'approximation' if al < 1 else 'Pareto alpha/(alpha-1)'} {ap:.5g}"
    )

df = lib.load()
print(
    "\n3. concavity of the log-likelihood in (gamma = m/s, tau = 1/s): smallest eigenvalue of the Hessian of nll/n at 300 random points (>= 0 everywhere means convex nll)"
)
for tg, name in lib.TYPES:
    y = np.floor(df.loc[df[tg] >= 1, tg].to_numpy(float))
    n = len(y)
    vals, cnts = np.unique(y, return_counts=True)
    out = {}
    for form, lp in (
        ("A interval", lib.lp_A_int),
        ("A continuous point", lib.lp_A_pt),
        ("B", lib.lp_B),
        ("C point", lib.lp_C_pt),
        ("round-to-nearest cut 1/2", lib.lp_Ahalf),
    ):
        f = lambda p: -(cnts * lp(vals, p[0] / p[1], 1 / p[1])).sum() / n
        mins = []
        for _ in range(300):
            g0, t0 = rng.uniform(-6, 2), rng.uniform(0.15, 1.5)
            H = lib.num_hess(f, [g0, t0], h=np.array([1e-3, 1e-3]))
            if np.all(np.isfinite(H)):
                mins.append(np.linalg.eigvalsh(H)[0])
        out[form] = (min(mins), np.mean(np.array(mins) < -1e-6))
    print(
        f"   {name}: "
        + "; ".join(
            f"{k}: min eig {v[0]:+.4f}, share of points with a negative eigenvalue {v[1]:.2f}"
            for k, v in out.items()
        )
    )

    # share of deaths in big cell-months, mean of other forms
    print(
        f"      share of recorded deaths in cell-months >=100: {y[y >= 100].sum() / y.sum():.3f}; >=1000: {y[y >= 1000].sum() / y.sum():.3f}; >=10000: {y[y >= 10000].sum() / y.sum():.3f}; the single largest: {y.max() / y.sum():.3f}; observed mean without the 10 largest cell-months {np.sort(y)[:-10].mean():.2f}"
    )
    # round-to-nearest, cut 1/2: mean = sum_{k>=1} S(k-1/2)/S(1/2)
    mD, sD, fD, _ = lib.fit(lib.lp_Ahalf, vals, cnts, starts=((-0.3, 0.8), (-2.0, 1.0)))
    k = np.arange(1, 400001, dtype=float)
    K = 400000.5
    tailI = np.exp(mD + sD**2 / 2) * stats.norm.cdf((mD + sD**2 - np.log(K)) / sD) - K * np.exp(
        lib.L(K, mD, sD)
    )
    meanD = (
        np.exp(lib.L(k - 0.5, mD, sD)).sum() + tailI + 0.5 * np.exp(lib.L(K, mD, sD))
    ) / np.exp(lib.L(0.5, mD, sD))
    print(
        f"      round-to-nearest cut at 1/2: m={mD:.4f} s={sD:.4f} mean {meanD:.3f} (E[Z|Z>=1/2] = {np.exp(mD + sD**2 / 2) * stats.norm.cdf((mD + sD**2 - np.log(0.5)) / sD) / np.exp(lib.L(0.5, mD, sD)):.3f})"
    )

    # Poisson-lognormal, zero-truncated
    tg_ = None

    def pln_logpmf(v, m, s, ngrid=6000):
        small = v <= 300
        t = np.linspace(m - 12 * s, min(m + 12 * s, 9.0), ngrid)
        dt = t[1] - t[0]
        wgt = stats.norm.pdf(t, m, s) * dt
        lam_ = np.exp(t)
        lp = np.empty(len(v))
        vs = v[small]
        lpm = vs[:, None] * t[None, :] - lam_[None, :] - special.gammaln(vs + 1)[:, None]
        lp[small] = np.log((np.exp(lpm) * wgt[None, :]).sum(1) + 1e-320)
        vb = v[~small]
        lp[~small] = -np.log(vb) + stats.norm.logpdf(
            special.digamma(vb), m, np.sqrt(s * s + special.polygamma(1, vb))
        )
        p0 = (np.exp(-lam_) * wgt).sum() + stats.norm.cdf(
            t[0], m, s
        )  # mass below the grid gives y=0
        return lp - np.log1p(-p0), p0

    def nllE(p):
        lp, p0 = pln_logpmf(vals, p[0], np.exp(p[1]))
        vv = -(cnts * lp).sum()
        return vv if np.isfinite(vv) else 1e300

    rs = [
        optimize.minimize(
            nllE, x0, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-6, maxiter=600)
        )
        for x0 in ((0.0, 0.6), (-3.0, 1.0))
    ]
    r = min(rs, key=lambda r_: r_.fun)
    mE, sE = r.x[0], np.exp(r.x[1])
    _, p0 = pln_logpmf(vals, mE, sE)
    # check: pmf sums to 1 over y>=1 (first 300 by grid, rest by tail of approximate form)
    allv = np.arange(1, 200001, dtype=float)
    tot = np.exp(pln_logpmf(allv, mE, sE)[0]).sum()
    # tail counts: P(y>=t | y>=1) by summing pmf
    pm = np.exp(pln_logpmf(np.arange(1, 3_000_001, dtype=float), mE, sE)[0])
    cum = 1 - np.cumsum(pm)
    sfE = lambda t_: 1.0 if t_ == 1 else cum[t_ - 2] + 0.0
    resid = cum[-1]
    print(
        f"      Poisson-lognormal cut at zero: m={mE:.4f} s={sE:.4f} P(0)={p0:.4f} nll/n={r.fun / n:.5f} (starts agree to {abs(rs[0].fun - rs[1].fun):.2g}); pmf summed to 3e6 = {1 - resid:.5f}; mean = exp(m+s^2/2)/(1-P0) = {np.exp(mE + sE**2 / 2) / (1 - p0):.3f};"
        f" cell-months >=100: {n * sfE(100):.1f}, >=1000: {n * sfE(1000):.1f}, >=10000: {n * sfE(10000):.2f}"
    )

    # zero-truncated NB pooled, and the pull of one cell-month on the centre
    def nllnb(p):
        mu, th = np.exp(p)
        q = th / (th + mu)
        return -(
            cnts * (stats.nbinom.logpmf(vals, th, q) - np.log(-np.expm1(th * np.log(q))))
        ).sum()

    rb = min(
        (
            optimize.minimize(
                nllnb, x0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-8, fatol=1e-8)
            )
            for x0 in ([1.0, -1.0], [0.0, -4.0], [-3.0, -6.0])
        ),
        key=lambda r_: r_.fun,
    )
    mu, th = np.exp(rb.x)
    p0nb = (th / (th + mu)) ** th
    mA, sA, _, _ = lib.fit(lib.lp_A_int, vals, cnts, starts=((-3.0, 1.0), (-15.0, 1.6)))
    mC, sC = np.log(y).mean(), np.log(y).std()
    print(
        f"      NB cut at zero, pooled: mu={mu:.4g} theta={th:.4g} nll/n={rb.fun / n:.5f}, mean {mu / (1 - p0nb):.2f}. Pull of one cell-month, d(-log f)/d(centre):"
    )
    for yv in (1, 10, 100, 1000, 10000):
        nbpull = -(yv - mu / (1 - p0nb)) * th / (th + mu)
        h = 1e-6
        apull = -(lib.lp_A_int(float(yv), mA + h, sA) - lib.lp_A_int(float(yv), mA - h, sA)) / (
            2 * h
        )
        print(
            f"         y={yv:6d}: NB (d/d log mu) {nbpull:+.4f} | Form A (d/dm) {apull:+.4f} | Form C (d/dm) {-(np.log(yv) - mC) / sC**2:+.4f}"
        )
