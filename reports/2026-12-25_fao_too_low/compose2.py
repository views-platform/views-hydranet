"""compose.py for any recorded model: negative binomial or mixture body, soft or threshold gate.

    python compose2.py <record> <deaths.parquet> <levels.json> <rule> <gate fits.json or -> <out.csv> [workers]

`<rule>` is the model's own `forecast_composition`: `soft_gate` or `threshold_gate:<threshold>`; it defines the
`delivered` arm. `<levels.json>`: {"lr_sb_best": {"any": 1, "p50": ...}, ...}. Without gate fits the `_fit` arms
are left out. The arms and columns are those of compose.py; see there. Differences:
- the sizes are worked out for every cell, with no smallest chance;
- the recorded body is floored as the package floors it before drawing (`bodies.NB.as_drawn`);
- two more gates: base36 and base12, one shift of all log-odds so that the expected number of cells equals the
  average number recorded per month in the last 36 / 12 known months. The plain hurdle is not scored for them.
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-24_scaling_plan"))
from bodies import NB, Anchored, Mixture  # noqa: E402
from score_run import FIRST_MONTH, TARGETS, Recorded  # noqa: E402

STEPS = (1, 6, 12, 18, 24, 36)
DRAWS = 16
POS_WEIGHT = 2.0
PLAIN = ("raw", "pw", "fit")  # gates for which the plain hurdle is scored too
PARTS = {
    "nb": ("log_mu", "log_theta"),
    "mixture_nb": ("logit_w", "log_mu1", "log_theta1", "log_mu2", "log_theta2"),
}


class Record:
    def __init__(self, folder: str):
        self.folder = Path(folder)
        self.origins = sorted(
            {
                int(re.search(r"origin(\d+)_t", f.name).group(1))
                for f in self.folder.glob("origin*_t*.npz")
            }
        )
        self.cells = np.load(self.folder / "cells.npz")["priogrid_id"]
        named = self.folder / "body.txt"
        self.kind = named.read_text().strip() if named.exists() else "nb"

    def load(self, origin: int) -> dict[str, np.ndarray]:
        """Every saved array as [trajectory, month, type, cell], float16."""
        if len(list(self.folder.glob(f"origin{origin}_t*.npz"))) != DRAWS:
            raise ValueError(f"origin {origin}: expected {DRAWS} trajectories")
        out = {n: [] for n in ("logit_gate", *PARTS[self.kind])}
        for t in range(DRAWS):
            with np.load(self.folder / f"origin{origin}_t{t}.npz") as f:
                for n in out:
                    out[n].append(f[n])
        return {n: np.stack(a) for n, a in out.items()}

    def body(self, saved, h: int, k: int):
        x = {n: saved[n][:, h, k].astype(np.float64) for n in PARTS[self.kind]}
        if self.kind == "nb":
            return NB.as_drawn(x["log_mu"], x["log_theta"])
        return Mixture(
            x["logit_w"],
            NB.as_drawn(x["log_mu1"], x["log_theta1"]),
            NB.as_drawn(x["log_mu2"], x["log_theta2"]),
        )


def scaled_gate(logit, coef, centre):
    return expit(logit + coef[0] + coef[1] * (logit - centre))


def matched(z, wanted):
    """The one shift of all log-odds with which the expected number of cells is `wanted`."""
    return expit(z + brentq(lambda a: expit(z + a).sum() - wanted, -40, 40))


def threshold_of(rule: str) -> float:
    """0 for soft_gate, the threshold for threshold_gate:<threshold>; anything else is refused."""
    kind, _, value = rule.partition(":")
    if kind == "soft_gate" and not value:
        return 0.0
    if kind == "threshold_gate" and value and 0 < float(value) < 1:
        return float(value)
    raise ValueError(
        f"rule must be soft_gate or threshold_gate:<threshold between 0 and 1>, got {rule!r}"
    )


def one_origin(args):
    folder, deaths, levels, rule, fits, origin = args
    record, limit = Record(folder), threshold_of(rule)
    last = origin + FIRST_MONTH
    recorded = Recorded(deaths, last - 35)
    saved, rows = record.load(origin), []
    for k, target in enumerate(TARGETS):
        past = recorded.get(k, np.arange(last - 35, last + 1), record.cells)
        for step in STEPS:
            h = step - 1
            rng = np.random.default_rng([20261225, origin, k, step])
            y = recorded.get(k, np.array([last + step]), record.cells)[0]
            hit = y > 0
            p_t = expit(saved["logit_gate"][:, h, k].astype(np.float64))
            mean_gate = p_t.mean(0)
            z = np.log(mean_gate) - np.log1p(-mean_gate)
            was = past > 0  # cells with deaths in each of the last 36 known months
            gates = {
                "raw": mean_gate,
                "pw": expit(z - np.log(POS_WEIGHT)),
                "base36": matched(z, was.sum(1).mean()),
                "base12": matched(z, was[-12:].sum(1).mean()),
            }
            if fits:
                f = fits[target]
                gates["fit"] = scaled_gate(z, np.array(f["gate"][h]), f["centres"][0])
            body = record.body(saved, h, k)
            mu, q = body.mean(), body.reach(1)
            own = (
                (p_t >= limit) if limit else p_t
            )  # the model's own rule, as a chance per trajectory
            sizes = {g: Anchored(body, mu / c) for g, c in gates.items()}
            row: dict[str, dict] = {}

            def put(arm, **v):
                row.setdefault(arm, {}).update(v)

            for name, level in levels[target].items():
                raw = body.reach(level)
                cut = (raw / q).mean(0)  # P(size >= level | deaths) of the body as it is
                said = {
                    "delivered": (own * raw).mean(0),
                    "soft": (p_t * raw).mean(0),
                    "body": raw.mean(0),
                    "last_36_months": (past >= level).mean(0),
                }
                for g, c in gates.items():
                    reach = sizes[g].given(level).mean(0)
                    said[f"anchored_{g}"] = c * reach
                    put(f"anchored_{g}", **{f"body_exp_{name}": reach[hit].sum()})
                    if g in PLAIN:
                        said[f"hurdle_{g}"] = c * cut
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
            put("delivered", exp_total=(own * mu).mean(0).sum())
            put("soft", exp_total=(p_t * mu).mean(0).sum())
            put("body", exp_total=mu.mean(0).sum())
            put("last_36_months", exp_total=past.mean(0).sum())
            for g, c in gates.items():
                put(f"anchored_{g}", exp_total=(c * sizes[g].cond_mean()).mean(0).sum())
                if g in PLAIN:
                    put(f"hurdle_{g}", exp_total=(c * (mu / q).mean(0)).sum())
            # 16 draws, one per trajectory: the world's deaths and number of cells with deaths per draw
            fire, place, pick, zero = rng.random((4, DRAWS, len(y)))
            made = {}
            on = [np.flatnonzero((fire[t] < own[t]) & (zero[t] < q[t])) for t in range(DRAWS)]
            made["delivered"] = [
                body.take((t, c)).sizes(place[t, c], pick[t, c]) for t, c in enumerate(on)
            ]
            for g, c in gates.items():
                on = [np.flatnonzero(fire[t] < c) for t in range(DRAWS)]
                if g in PLAIN:
                    made[f"hurdle_{g}"] = [
                        body.take((t, i)).sizes(place[t, i], pick[t, i]) for t, i in enumerate(on)
                    ]
                full = sizes[g]
                made[f"anchored_{g}"] = [
                    np.where(
                        full.one[t, i], 1.0, full.body.take((t, i)).sizes(place[t, i], pick[t, i])
                    )
                    for t, i in enumerate(on)
                ]
            for arm, draws in made.items():
                total = np.array([d.sum() for d in draws], float)
                cells = np.array([len(d) for d in draws], float)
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
    return rows


def without_value(rows) -> list[str]:
    """`arm: column` for every score that is not a number. The expected number and the Brier score
    are owed by every arm; the size-only number (`body_exp_`) only by the arms that change sizes."""
    frame = pd.DataFrame(rows)
    sized = frame["arm"].str.startswith(("anchored_", "hurdle_"))
    bad = []
    for col in frame.filter(regex="^(exp|brier|body_exp)_").columns:
        owed = sized if col.startswith("body_exp_") else pd.Series(True, index=frame.index)
        lacking = owed & ~np.isfinite(frame[col].astype(float))
        bad += [f"{a}: {col}" for a in frame.loc[lacking, "arm"].unique()]
        if (frame.loc[~owed, col].notna()).any():
            bad.append(f"unexpected: {col}")
    return bad


def main(folder, deaths, levels, rule, fits, out, workers="1"):
    threshold_of(rule)
    levels = json.load(open(levels))
    fits = None if fits == "-" else json.load(open(fits))
    jobs = [(folder, deaths, levels, rule, fits, o) for o in Record(folder).origins]
    rows = []
    with ProcessPoolExecutor(int(workers)) as pool:
        for part in pool.map(one_origin, jobs):
            rows += part
            bad = without_value(part)
            if bad:
                raise ValueError(f"origin {part[0]['origin']}: a score has no value: {bad[:5]}")
            print("origin", part[0]["origin"], flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
