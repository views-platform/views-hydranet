# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 3: samplers. 10 million draws per parameter set and sampler, against exact numbers."""

import math, sys, time
import numpy as np, torch, mpmath as mp
import lnproto as L, ref, exact

SETS = [(0.9, 1.9), (-2.7, 2.9), (-18.0, 4.9), (5.0, 0.3), (-40.0, 6.0), (8.0, 3.0)]
N, CH = 10_000_000, 2_500_000
TH = (10, 100, 1000, 10_000, 1_000_000)


def draws(kind, m, s, gen, n):
    if kind == "A page f32":
        return L.page_sample_A(
            torch.full((n,), m, dtype=torch.float32),
            torch.full((n,), s, dtype=torch.float32),
            1,
            gen,
        ).squeeze(-1)
    if kind == "A page f64":
        return L.page_sample_A(
            torch.full((n,), m, dtype=torch.float64),
            torch.full((n,), s, dtype=torch.float64),
            1,
            gen,
        ).squeeze(-1)
    if kind == "A stable":
        return L.stable_sample_A(
            torch.full((n,), m, dtype=torch.float32),
            torch.full((n,), s, dtype=torch.float32),
            1,
            gen,
        ).squeeze(-1)
    if kind == "B page f32":
        return L.page_sample_B(
            torch.full((n,), m, dtype=torch.float32),
            torch.full((n,), s, dtype=torch.float32),
            1,
            gen,
        ).squeeze(-1)
    if kind == "B f64":
        return L.stable_sample_B(
            torch.full((n,), m, dtype=torch.float32),
            torch.full((n,), s, dtype=torch.float32),
            1,
            gen,
        ).squeeze(-1)
    raise ValueError(kind)


def z(obs, p, n):
    sd = math.sqrt(n * p * (1 - p))
    return (obs - n * p) / sd if sd > 0 else float("nan")


print(
    f"[1] {N:.0e} draws per parameter set. 'z' = (observed - expected) / binomial sd; |z| < 3 is agreement."
)
print(
    "    y = floor(z) for form A, y = 1 + floor(z) for form B. 'cont' rows: the draw z itself, no floor.\n"
)
summary = []
for m, s in SETS:
    for form, kinds in (
        ("A", ("A page f32", "A page f64", "A stable")),
        ("B", ("B page f32", "B f64")),
    ):
        ex = exact.stats(form, m, float(torch.tensor(s, dtype=torch.float32)) if False else s)
        lo = ex["EZ"] - 1 if form == "A" else ex["EZ"]
        hi = ex["EZ"] if form == "A" else ex["EZ"] + 1
        print(f"=== form {form}, (m, s) = ({m}, {s})")
        print(
            f"    exact E[y] = {ex['mean']:.10g} (same with a remainder from 20,000 instead of 2,000,000: {ex['mean_K0small']:.10g});"
            f" page's bounds: {lo:.10g} < E[y] <= {hi:.10g} -> {'hold' if lo < ex['mean'] <= hi else 'VIOLATED'}"
        )
        print(
            f"    sd of one draw ~ {ex['sdZ']:.3g}; standard error of a mean of 1e7 draws = {ex['sdZ'] / math.sqrt(N):.3g}"
            f" = {100 * ex['sdZ'] / math.sqrt(N) / ex['mean']:.2g}% of E[y]; draws needed for 1%: {(ex['sdZ'] / (0.01 * ex['mean'])) ** 2:.2g}"
        )
        for kind in kinds:
            gen = torch.Generator().manual_seed(20261218)
            c = dict(
                nonfinite=0,
                below1=0,
                p={1: 0, 2: 0, 3: 0},
                gt={t: 0 for t in TH},
                cgt={t: 0 for t in TH},
                sum=0.0,
                psum=0.0,
                csum=0.0,
                cpsum=0.0,
                mx=0.0,
            )
            for _ in range(N // CH):
                zz = draws(kind, m, s, gen, CH).double()
                fin = torch.isfinite(zz)
                c["nonfinite"] += int((~fin).sum())
                zz = zz[fin]
                if form == "A":
                    c["below1"] += int((zz < 1).sum())
                y = torch.floor(zz) + (1.0 if form == "B" else 0.0)
                for j in (1, 2, 3):
                    c["p"][j] += int((y == j).sum())
                for t in TH:
                    c["gt"][t] += int((y > t).sum())
                    c["cgt"][t] += int((zz > t).sum())
                c["sum"] += float(y.sum())
                c["psum"] += float(y[y <= 1000].sum())
                c["csum"] += float(zz.sum())
                c["cpsum"] += float(zz[zz <= 1000].sum())
                c["mx"] = max(c["mx"], float(zz.max()))
            zs = [z(c["p"][j], ex["p"][j], N) for j in (1, 2, 3)] + [
                z(c["gt"][t], ex["gt"][t], N) for t in TH if N * ex["gt"][t] >= 5
            ]
            zc = [z(c["cgt"][t], ex["cont_gt"][t], N) for t in TH if N * ex["cont_gt"][t] >= 5]
            print(
                f"  {kind:11s}: not finite {c['nonfinite']}; z<1 (floor would be 0): {c['below1'] if form == 'A' else 'n/a'}; largest draw {c['mx']:.3g}"
            )
            print(
                "      share y=1,2,3: "
                + ", ".join(
                    f"{c['p'][j] / N:.6f} (exact {ex['p'][j]:.6f}, z {z(c['p'][j], ex['p'][j], N):+.1f})"
                    for j in (1, 2, 3)
                )
            )
            print(
                "      count y>t:     "
                + ", ".join(
                    f"t={t:g}: {c['gt'][t]} (exp {N * ex['gt'][t]:.4g}, z {z(c['gt'][t], ex['gt'][t], N):+.1f})"
                    for t in TH
                )
            )
            print(
                f"      mean of y {c['sum'] / N:.6g} (exact {ex['mean']:.6g}); mean of y*1[y<=1000] {c['psum'] / N:.6g} (exact {ex['partial']:.6g})"
            )
            print(
                "      cont z>t:      "
                + ", ".join(
                    f"t={t:g}: {c['cgt'][t]} (exp {N * ex['cont_gt'][t]:.4g}, z {z(c['cgt'][t], ex['cont_gt'][t], N):+.1f})"
                    for t in TH
                )
            )
            print(
                f"      cont mean of z {c['csum'] / N:.6g} (exact {ex['EZ']:.6g}); mean of z*1[z<=1000] {c['cpsum'] / N:.6g} (exact {ex['cont_partial']:.6g})"
            )
            summary.append(
                (
                    form,
                    m,
                    s,
                    kind,
                    c["nonfinite"],
                    c["below1"],
                    max(abs(v) for v in zs if not math.isnan(v)),
                    max([abs(v) for v in zc if not math.isnan(v)], default=float("nan")),
                    c["sum"] / N / ex["mean"],
                    c["psum"] / N / ex["partial"],
                )
            )
        print()
print(
    "[1-summary] sampler | (m,s) | not finite | z<1 | worst |z| whole numbers | worst |z| continuous | sample mean / exact | partial mean / exact"
)
for r in summary:
    print(
        f"   {r[3]:11s} ({r[1]:6.1f},{r[2]:4.1f}) {r[4]:8d} {str(r[5]) if r[0] == 'A' else '-':>6s}   {r[6]:6.1f}   {r[7]:6.1f}   {r[8]:8.4f}   {r[9]:8.5f}"
    )
