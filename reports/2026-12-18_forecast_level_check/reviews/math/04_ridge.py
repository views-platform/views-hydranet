# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Form A identifiability: Hessian, weak direction, profile over s, other parameterisations, Pareto limit, small samples."""

import numpy as np
from scipy import optimize, special, stats
import lib


def lam(a):
    return np.exp(stats.norm.logpdf(a) - special.log_ndtr(a))  # phi/Phi


df = lib.load()
MAXV = {}
for tg, name in lib.TYPES:
    y = np.floor(df.loc[df[tg] >= 1, tg].to_numpy(float))
    n = len(y)
    vals, cnts = np.unique(y, return_counts=True)
    MAXV[name] = y.max()
    nllA = lambda p: -(cnts * lib.lp_A_int(vals, p[0], p[1])).sum()
    nllB = lambda p: -(cnts * lib.lp_B(vals, p[0], p[1])).sum()
    print(f"\n===== {name} (n={n:,}) =====")
    for form, nll, lp, meanf in (
        ("A", nllA, lib.lp_A_int, lib.mean_A_int),
        ("B", nllB, lib.lp_B, lib.mean_B),
    ):
        m, s, f, _ = lib.fit(lp, vals, cnts, starts=((-3.0, 1.0), (0.5, 0.5), (-15.0, 1.6)))
        H = lib.num_hess(nll, [m, s])
        w, V = np.linalg.eigh(H)
        C = np.linalg.inv(H)
        se = np.sqrt(np.diag(C))
        rho = C[0, 1] / (se[0] * se[1])
        g = np.array(
            [
                (np.log(meanf(m + 1e-4, s)) - np.log(meanf(m - 1e-4, s))) / 2e-4,
                (np.log(meanf(m, s + 1e-4)) - np.log(meanf(m, s - 1e-4))) / 2e-4,
            ]
        )
        se_logmean = np.sqrt(g @ C @ g)
        print(
            f" Form {form}: m={m:.4f} s={s:.4f}; Hessian eigenvalues {w[0]:.4g}, {w[1]:.4g} (ratio {w[1] / w[0]:.1f}); weak direction (dm,ds) = ({V[0, 0] / V[1, 0]:.3f}, 1); "
            f"se(m)={se[0]:.4f} se(s)={se[1]:.4f} corr(m,s)={rho:+.4f}; d ln E[y]/dm={g[0]:.3f}, /ds={g[1]:.3f}; se(ln E[y]) = {se_logmean:.4f} (independence assumed)"
        )
        if form == "A":
            a = m / s
            print(
                f"   predicted ridge directions: constant -m/s^2 -> (2m/s, 1) = ({2 * m / s:.3f}, 1); constant lambda(m/s)/s -> see below"
            )

            # other parameterisations: theta = h(m,s); cov_theta = J C J^T
            def par(m_, s_):
                a_ = m_ / s_
                return dict(
                    alpha=-m_ / s_**2,
                    c=1 / s_**2,
                    alpha1=lam(a_) / s_,
                    tau=m_ + s_ * lam(a_),
                    logmean=np.log(lib.mean_A_int(m_, s_)),
                    q50=m_ - s_ * special.ndtri(0.5 * stats.norm.cdf(a_)),
                    s=s_,
                    m=m_,
                )

            p0 = par(m, s)
            h = 1e-5
            J = {
                k: np.array(
                    [
                        (par(m + h, s)[k] - par(m - h, s)[k]) / (2 * h),
                        (par(m, s + h)[k] - par(m, s - h)[k]) / (2 * h),
                    ]
                )
                for k in p0
            }
            print("   values: " + ", ".join(f"{k}={v:.4f}" for k, v in p0.items()))
            for k1, k2 in (
                ("m", "s"),
                ("alpha", "c"),
                ("alpha1", "c"),
                ("tau", "c"),
                ("tau", "s"),
                ("q50", "alpha1"),
                ("logmean", "s"),
                ("logmean", "c"),
            ):
                Jm = np.vstack([J[k1], J[k2]])
                Ct = Jm @ C @ Jm.T
                r = Ct[0, 1] / np.sqrt(Ct[0, 0] * Ct[1, 1])
                print(
                    f"   pair ({k1}, {k2}): corr of the two estimates = {r:+.4f}; condition number after scaling = {(1 + abs(r)) / (1 - abs(r)):.1f}; relative se: {np.sqrt(Ct[0, 0]) / abs(p0[k1]):.4f}, {np.sqrt(Ct[1, 1]) / abs(p0[k2]):.4f}"
                )
            # profile over s
            print(
                "   profile over s (m re-fitted at each s):  s | m | nll-min | S(1) | -m/s^2 | lambda(m/s)/s | tau=E ln Z|Z>=1 | E[y] | n*P(>=100) | n*P(>=1000) | n*P(>=10000)"
            )
            for sv in (
                s * 0.8,
                s * 0.9,
                s * 0.95,
                s,
                s * 1.05,
                s * 1.1,
                s * 1.25,
                s * 1.5,
                s * 2,
                s * 4,
                s * 10,
            ):
                r = optimize.minimize_scalar(
                    lambda mm: nllA([mm, sv]),
                    bracket=(m * (sv / s) ** 2 - 1, m * (sv / s) ** 2 + 1),
                    tol=1e-12,
                )
                mm = r.x
                aa = mm / sv
                print(
                    f"     {sv:8.3f} | {mm:10.3f} | {r.fun - f:10.3f} | {stats.norm.cdf(aa):.3g} | {-mm / sv**2:.4f} | {lam(aa) / sv:.4f} | {mm + sv * lam(aa):.4f} | {lib.mean_A_int(mm, sv):12.3f} | "
                    f"{n * lib.sf_A(100, mm, sv):8.1f} | {n * lib.sf_A(1000, mm, sv):8.1f} | {n * lib.sf_A(10000, mm, sv):8.2f}"
                )
            # discrete Pareto limit: P(y>=k) = k^-alpha
            nllP = lambda al: -(cnts * np.log(vals ** (-al) - (vals + 1) ** (-al))).sum()
            rp = optimize.minimize_scalar(nllP, bounds=(0.05, 5), method="bounded")
            print(
                f"   limit m->-inf (rounded-down Pareto, P(y>=k)=k^-alpha): alpha={rp.x:.4f}, nll - Form A min = {rp.fun - f:.2f}; n*P(>=1000)={n * 1000**-rp.x:.1f}, n*P(>=10000)={n * 10000**-rp.x:.1f}; mean {'infinite' if rp.x <= 1 else special.zeta(rp.x)}"
            )
            # the page's second pair for state-based
            if name == "state-based":
                for pr in ((-2.67, 2.86), (-3.59, 3.00)):
                    print(
                        f"   pair {pr}: nll - min = {nllA(pr) - f:.2f}; S(1)={stats.norm.cdf(pr[0] / pr[1]):.4f}; E[y]={lib.mean_A_int(*pr):.3f}; n*P(>=100,1000,10000) = {n * lib.sf_A(100, *pr):.1f}, {n * lib.sf_A(1000, *pr):.1f}, {n * lib.sf_A(10000, *pr):.2f}"
                    )
                k10 = vals >= 10
                m10, s10, f10, _ = lib.fit(
                    lambda v, mm, ss: lib.logdiff(lib.L(v, mm, ss), lib.L(v + 1, mm, ss))
                    - lib.L(10, mm, ss),
                    vals[k10],
                    cnts[k10],
                    starts=((-3.0, 1.0), (0.5, 0.5)),
                )
                print(f"   fit on cell-months >= 10 only (cut at 10): m={m10:.3f} s={s10:.3f}")

# small samples drawn from Form A itself: does the fit recover (m, s) and the mean?
print("\n===== samples drawn from Form A itself, then refitted (Form A interval likelihood) =====")
rng = np.random.default_rng(1)
for m0, s0, nm in (
    (-2.6703, 2.8573, "state-based pooled values"),
    (-18.045, 4.8927, "one-sided pooled values"),
):
    true_mean = lib.mean_A_int(m0, s0)
    for nn in (100, 1000, 10000, 100000):
        out = []
        for rep in range(60):
            U = rng.random(nn)
            z = np.exp(m0 - s0 * special.ndtri(U * stats.norm.cdf(m0 / s0)))
            yv = np.floor(z)
            yv = yv[yv >= 1]
            v, c = np.unique(yv, return_counts=True)
            mh, sh, fh, _ = lib.fit(lib.lp_A_int, v, c, starts=((m0, np.log(s0)), (-3.0, 1.0)))
            with np.errstate(all="ignore"):
                mu = lib.mean_A_int(mh, sh) if sh < 60 else np.inf
            out.append((mh, sh, lam(mh / sh) / sh, mu, yv.mean()))
        o = np.array(out)
        q = lambda col, p: np.nanquantile(o[:, col], p)
        print(
            f" {nm}, n={nn:6d}: m_hat 5/50/95% = {q(0, 0.05):9.2f} {q(0, 0.5):8.2f} {q(0, 0.95):8.2f} | s_hat = {q(1, 0.05):6.2f} {q(1, 0.5):6.2f} {q(1, 0.95):6.2f} | lambda(m/s)/s (true {lam(m0 / s0) / s0:.3f}) = {q(2, 0.05):.3f} {q(2, 0.5):.3f} {q(2, 0.95):.3f}"
            f" | fitted mean / true mean ({true_mean:.2f}) = {q(3, 0.05) / true_mean:.2f} {q(3, 0.5) / true_mean:.2f} {q(3, 0.95) / true_mean:.2f} | sample mean / true mean = {q(4, 0.05) / true_mean:.2f} {q(4, 0.5) / true_mean:.2f} {q(4, 0.95) / true_mean:.2f} | runs with m_hat < 10*m0: {(o[:, 0] < 10 * m0).sum()}/60"
        )
