# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Numeric check of the two denominators of the size loss (made-up data).
One window-month = N cells of one kind of violence; n of them have deaths. Size model: ln y ~ N(m, s^2), s known.
Per-cell gradient of the negative log-likelihood with respect to m: -(ln y - m)/s^2.
  'positives' : loss_t = (1/n_t) * sum_pos nll   (0 if n_t = 0)   -> each month with deaths has weight 1
  'all_cells' : loss_t = (1/N)   * sum_pos nll                     -> each cell-month with deaths has weight 1/N
"""

import numpy as np

rng = np.random.default_rng(0)
N, s = 1024, 1.5
T = 200000
# clustered months: 60% none, 36% a single event, 4% a hot month with 30
kind = rng.choice(3, size=T, p=[0.60, 0.36, 0.04])
n = np.array([0, 1, 30])[kind]
print("share of months with 0 / 1 / 30 cell-months with deaths:", np.bincount(kind) / T)


def month_stats(mu_by_kind, m):
    """Returns per-month gradient wrt m under both denominators."""
    gp = np.zeros(T)
    ga = np.zeros(T)
    for k, nk in ((1, 1), (2, 30)):
        idx = np.where(kind == k)[0]
        lny = mu_by_kind[k] + s * rng.standard_normal((idx.size, nk))
        d = -(lny - m) / s**2
        gp[idx] = d.mean(1)
        ga[idx] = d.sum(1) / N
    return gp, ga


# (1) same centre everywhere, model off by 0.3: signal-to-noise of the summed gradient
gp, ga = month_stats({1: 2.0, 2: 2.0}, m=1.7)
for name, g in (("positives", gp), ("all_cells", ga)):
    print(
        f"{name:10s}: mean per month {g.mean(): .3e}  sd per month {g.std():.3e}  mean/sd {abs(g.mean()) / g.std():.4f}"
        f"   sd in months with n=0: {g[n == 0].std():.2e}, n=1: {g[n == 1].std():.3e}, n=30: {g[n == 30].std():.3e}"
    )
print(
    "efficiency of 'positives' relative to 'all_cells' (ratio of squared mean/sd):",
    round((gp.mean() / gp.std()) ** 2 / (ga.mean() / ga.std()) ** 2, 3),
    " ; formula harmonic mean / arithmetic mean of n over months with deaths:",
    round((1 / np.mean(1 / n[n > 0])) / n[n > 0].mean(), 3),
)
print(
    "ratio of typical size-gradient scale, positives / all_cells:",
    round(gp.std() / ga.std(), 1),
    "(N / typical n)",
)

# (2) one pooled centre, but lone events are small (ln y ~ 0.5) and hot-month events are large (ln y ~ 4)
mu = {1: 0.5, 2: 4.0}
lone = mu[1] + s * rng.standard_normal(int((kind == 1).sum()))
hot = mu[2] + s * rng.standard_normal((int((kind == 2).sum()), 30))
m_pos = (lone.sum() + hot.mean(1).sum()) / (
    lone.size + hot.shape[0]
)  # zero of the 'positives' gradient
m_all = (lone.sum() + hot.sum()) / (lone.size + hot.size)  # zero of the 'all_cells' gradient
print(
    f"pooled centre that each denominator converges to: positives {m_pos:.3f}  all_cells {m_all:.3f} "
    f"(share of cell-months with deaths that are in hot months: {hot.size / (hot.size + lone.size):.2f})"
)
