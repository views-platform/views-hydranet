"""Does the scaling find its own strength? Made-up data with a known answer (PLAN.md section 4).

    python simulate_strength.py

Six parts (a gate and a body per type), 36 forecast months, 13 origins. Every origin has a shared
shock per part, so cells within an origin are not independent, as in the real data. Each part is
wrong by a known shift and stretch. The scaling is fitted per month, then pulled towards the part's
own average and towards "no change" (partial pooling), by as much as the data's noise says.
Printed per part: the true shift and stretch, what comes back, and the error left in new data
compared with no scaling and with a separate fit per month without pooling.
"""

import numpy as np

RNG = np.random.default_rng(0)
STEPS, ORIGINS = 36, 13
PRIOR_SD = 1.0  # of a part's average shift and stretch around "no change"
# name: (true shift, true stretch, how much both vary between months, cells per origin)
PARTS = {
    "gate sb  (right already)": ("gate", 0.0, 0.0, 0.00, 4000),
    "gate ns  (weak)": ("gate", -0.3, 0.05, 0.03, 4000),
    "gate os  (strong)": ("gate", -1.2, 0.40, 0.10, 4000),
    "body sb  (strong)": ("body", 0.9, 0.30, 0.10, 250),
    "body ns  (weak)": ("body", 0.2, 0.05, 0.03, 120),
    "body os  (right already)": ("body", 0.0, 0.0, 0.00, 80),
}


def design(z):
    return np.column_stack([np.ones(z.size), z.ravel()])


def make(kind, coef, cells):
    """`z` is the network's own number on its scale, centred; `y` the outcome."""
    z = RNG.normal(0, 1.5 if kind == "gate" else 1.0, (ORIGINS, cells))
    shock = RNG.normal(0, 0.2, (ORIGINS, 1))
    base = -2.0 if kind == "gate" else 1.5
    eta = base + z + shock + coef[0] + coef[1] * z
    if kind == "gate":
        return z, base, RNG.random(z.shape) < 1 / (1 + np.exp(-eta))
    return z, base, eta + RNG.normal(0, 1.2, z.shape)  # log size


def fit(kind, z, base, y):
    """Shift and stretch by maximum likelihood, and their covariance clustered by origin."""
    x, offset, b = design(z), base + z.ravel(), np.zeros(2)
    y = y.ravel().astype(float)
    for _ in range(25):
        eta = offset + x @ b
        mean, w = (1 / (1 + np.exp(-eta)),) * 2 if kind == "gate" else (eta, np.ones_like(eta))
        w = w * (1 - w) if kind == "gate" else w
        bread = np.linalg.inv((x * w[:, None]).T @ x)
        step = bread @ x.T @ (y - mean)
        b = b + step
        if np.abs(step).max() < 1e-9:
            break
    score = (x * (y - mean)[:, None]).reshape(*z.shape, 2).sum(axis=1)
    return b, bread @ (score.T @ score) @ bread * ORIGINS / (ORIGINS - 1)


def pool(b, v):
    """Partial pooling of one coefficient over the months of one part.

    The spread between months is what is left of the observed spread after the noise. The part's
    average is itself pulled towards 0, "no change".
    """
    between = max(0.0, b.var(ddof=1) - v.mean())
    w = 1 / (between + v)
    average = (w * b).sum() / (w.sum() + 1 / PRIOR_SD**2)
    keep = between / (between + v)
    return average + keep * (b - average)


def loss(kind, z, base, y, coef):
    eta = base + z + coef[0] + coef[1] * z
    if kind == "gate":
        return (np.logaddexp(0, eta) - y * eta).mean()
    return ((y - eta) ** 2).mean()


print(
    "part | true shift, stretch | found (sd over months) | loss: no scaling | "
    "per month alone | pooled | best possible"
)
for name, (kind, shift, stretch, varies, cells) in PARTS.items():
    true = np.array([shift, stretch]) + varies * RNG.normal(size=(STEPS, 2))
    fits = [fit(kind, *make(kind, c, cells)) for c in true]
    raw = np.array([b for b, _ in fits])
    var = np.array([np.diag(v) for _, v in fits])
    pooled = np.column_stack([pool(raw[:, j], var[:, j]) for j in range(2)])
    rows = []
    for h in range(STEPS):
        new = [make(kind, true[h], cells) for _ in range(20)]
        rows.append(
            [
                np.mean([loss(kind, *n, c) for n in new])
                for c in (np.zeros(2), raw[h], pooled[h], true[h])
            ]
        )
    a = np.mean(rows, axis=0)
    m, s = pooled.mean(axis=0), pooled.std(axis=0)
    found = f"{m[0]:+.2f} ({s[0]:.2f}), {m[1]:+.2f} ({s[1]:.2f})"
    losses = " | ".join(f"{v:.4f}" for v in a)
    print(f"{name:25s} | {shift:+.2f}, {stretch:+.2f} | {found} | {losses}")
