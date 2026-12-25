"""Ways of combining one model's gate and body into a forecast, compared on known outcomes.

    python compose.py <run> <deaths.parquet> <levels.json> <gate fits from the OTHER run> <out.csv>

All chances are the network's stated ones (no draws), except the `draw_*` columns. Per cell and pass t:
gate chance p (averaged over the 16 passes), body X ~ NB(mu_t, theta_t), q_t = P(X > 0).

  delivered     1[p_t >= 0.20] * X                 (this model's own rule)
  soft          Bernoulli(p_t) * X                 (the rule of five FAO models; zeros twice)
  body          X                                  (no gate)
  hurdle_G      Bernoulli(G(p)) * (X given X > 0)                       mean  G(p) * mu / q
  anchored_G    Bernoulli(G(p)) * (X* given X* > 0), X* ~ NB(mu*, theta_t) with E[X* | X* > 0] = mu_t / G(p)
                so that the mean is the body's own mu_t; where mu_t < G(p) the size is 1.
  G: raw = p;  pw = odds divided by 2, the gate loss's weight on events;  fit = shift and stretch fitted on the other run.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-24_scaling_plan"))
import scaling  # noqa: E402
from exact_ap import at_least  # noqa: E402
from scale_run import DRAWS, Run  # noqa: E402
from score_run import TARGETS, Recorded  # noqa: E402

STEPS = (1, 6, 12, 18, 24, 36)
TINY = 1e-5  # below this chance a cell's size distribution is not worked out (see `anchored`)
POS_WEIGHT = 2.0


def cond_mean(log_mu, log_theta):
    """E[X | X > 0] of the negative binomial."""
    return np.exp(log_mu - scaling.log_positive(np.exp(log_mu), np.exp(log_theta)))


def anchor(m, log_theta):
    """log mu* such that E[X* | X* > 0] = m, for m > 1 (it rises from 1 at mu* = 0, and is >= mu*)."""
    lo, hi = np.full(m.shape, -40.0), np.log(m)
    for _ in range(60):
        mid = (lo + hi) / 2
        big = cond_mean(mid, log_theta) > m
        lo, hi = np.where(big, lo, mid), np.where(big, mid, hi)
    return (lo + hi) / 2


class Anchored:
    """The anchored sizes for one gate: only cells with a chance of at least TINY are worked out.
    In the others a level above 1 gets chance 0 (at most TINY too low per cell)."""

    def __init__(self, g, m, th):
        self.use = np.flatnonzero(g >= TINY)
        self.g, self.th = g, th[:, self.use]
        self.mean = np.exp(m[:, self.use]) / g[self.use]  # wanted E[size | deaths], per pass
        self.one = self.mean <= 1  # the mean cannot be below 1: the size is 1
        self.star = anchor(np.where(self.one, 2.0, self.mean), self.th)
        self.total = np.maximum(np.exp(m), g).mean(0).sum()

    def reach(self, level):
        """P(size >= level | deaths), averaged over the passes, for every cell."""
        r = at_least(level, self.star, self.th) / at_least(1, self.star, self.th)
        r = np.where(self.one, float(level <= 1), r)
        out = np.full(len(self.g), float(level <= 1))
        out[self.use] = r.mean(0)
        return out

    def draw(self, hit, u):
        """One size per pass for the cells `hit` (positions in all cells, one array per pass)."""
        out, place = [], np.full(len(self.g), -1)
        place[self.use] = np.arange(len(self.use))
        for t, (cells, uu) in enumerate(zip(hit, u)):
            j = place[cells]
            size = np.ones(len(cells))
            ok = (j >= 0) & ~self.one[t, np.maximum(j, 0)]
            size[ok] = scaling.sizes_at(uu[ok], np.exp(self.star[t, j[ok]]), np.exp(self.th[t, j[ok]]))
            out.append(size)
        return out


def main(folder, deaths, levels, fits, out):
    run = Run(folder)
    levels, fits = json.load(open(levels)), json.load(open(fits))
    recorded = Recorded(deaths, run.last_known(run.origins[0]) - 35)
    rows = []
    for origin in run.origins[int(os.environ.get('FROM', 0)) :]:
        logit_mean, mu, theta = run.load(origin)
        own = []
        for t in range(DRAWS):
            with np.load(run.folder / f"origin{origin}_t{t}.npz") as f:
                own.append(expit(f["logit_gate"].astype(np.float32)))
        own, last = np.stack(own), run.last_known(origin)
        for k, target in enumerate(TARGETS):
            fit = fits[target]
            past = recorded.get(k, np.arange(last - 35, last + 1), run.cells)
            for step in STEPS:
                h = step - 1
                rng = np.random.default_rng([20261225, origin, k, step])
                y = recorded.get(k, np.array([last + step]), run.cells)[0]
                hit = y > 0
                m, th = mu[:, h, k].astype(np.float64), theta[:, h, k].astype(np.float64)
                p_t = own[:, h, k].astype(np.float64)
                z = logit_mean[h, k]
                gates = {
                    "raw": expit(z),
                    "pw": expit(z - np.log(POS_WEIGHT)),
                    "fit": scaling.scaled_gate(z, np.array(fit["gate"][h]), fit["centres"][0]),
                }
                q = at_least(1, m, th)
                sizes = {g: Anchored(c, m, th) for g, c in gates.items()}
                row = {}

                def put(arm, **v):
                    row.setdefault(arm, {}).update(v)

                for name, level in levels[target].items():
                    raw = at_least(level, m, th)
                    cut = (raw / q).mean(0)  # P(size >= level | deaths) of the body as it is
                    said = {
                        "delivered": ((p_t >= 0.2) * raw).mean(0),
                        "soft": (p_t * raw).mean(0),
                        "body": raw.mean(0),
                        "last_36_months": (past >= level).mean(0),
                    }
                    for g, c in gates.items():
                        said[f"hurdle_{g}"] = c * cut
                        reach = sizes[g].reach(level)
                        said[f"anchored_{g}"] = c * reach
                        put(f"anchored_{g}", **{f"body_exp_{name}": reach[hit].sum()})
                        put(f"hurdle_{g}", **{f"body_exp_{name}": cut[hit].sum()})
                    for arm, c in said.items():
                        put(
                            arm,
                            **{
                                f"exp_{name}": c.sum(),
                                f"rec_{name}": (y >= level).sum(),
                                f"brier_{name}": ((c - (y >= level)) ** 2).mean(),
                            },
                        )
                e = np.exp(m)
                put("delivered", exp_total=((p_t >= 0.2) * e).mean(0).sum())
                put("soft", exp_total=(p_t * e).mean(0).sum())
                put("body", exp_total=e.mean(0).sum())
                put("last_36_months", exp_total=past.mean(0).sum())
                for g, c in gates.items():
                    put(f"hurdle_{g}", exp_total=(c * (e / q).mean(0)).sum())
                    put(f"anchored_{g}", exp_total=sizes[g].total)
                # 16 draws, one per pass: the world's deaths and number of cells with deaths per draw
                fire, place = rng.random((2, DRAWS, len(y)))
                made = {}
                on = [np.flatnonzero(p_t[t] >= 0.2) for t in range(DRAWS)]
                made["delivered"] = [
                    rng.negative_binomial(np.exp(th[t, c]), 1 / (1 + np.exp(m[t, c] - th[t, c])))
                    for t, c in enumerate(on)
                ]
                for g, c in gates.items():
                    on = [np.flatnonzero(fire[t] < c) for t in range(DRAWS)]
                    u = [place[t, cells] for t, cells in enumerate(on)]
                    made[f"hurdle_{g}"] = [
                        scaling.sizes_at(u[t], np.exp(m[t, cells]), np.exp(th[t, cells]))
                        for t, cells in enumerate(on)
                    ]
                    made[f"anchored_{g}"] = sizes[g].draw(on, u)
                for arm, draws in made.items():
                    total = np.array([d.sum() for d in draws], float)
                    cells = np.array([(d > 0).sum() for d in draws], float)
                    put(
                        arm,
                        draw_total_p05=np.quantile(total, 0.05),
                        draw_total_p50=np.median(total),
                        draw_total_p95=np.quantile(total, 0.95),
                        draw_total_max=total.max(),
                        draw_cells_p50=np.median(cells),
                        draw_largest=max((d.max() if len(d) else 0) for d in draws),
                    )
                for arm, r in row.items():
                    rows.append(
                        {"type": target[3:5], "origin": origin, "step": step, "arm": arm}
                        | r
                        | {"rec_total": y.sum(), "rec_largest": y.max()}
                    )
        print("origin", origin, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
