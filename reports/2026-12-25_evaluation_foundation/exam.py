"""Run the exam of PREREGISTRATION_1.md.

    python exam.py prepare  <record folder of run A> <deaths of run A> <work folder>
    python exam.py strength <work folder>
    python exam.py run      <work folder> <workers>
    python exam.py report   <work folder> <out folder>

`prepare` saves the two known forecasts, `strength` picks rho (section 6.1), `run` scores 200
realities for each of 72 units and saves every single score, `report` turns them into win
shares and checks the controls. Nothing is printed about win shares before `report`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "2026-12-24_scaling_plan")]
import forecasts as fc  # noqa: E402
import measures as ms  # noqa: E402

TYPES, STEPS, STARTS = ("sb", "ns", "os"), (1, 6, 12, 18, 24, 36), 13
SAVED = {"sb": "lr_sb_best", "ns": "lr_ns_best", "os": "lr_os_best"}
LEVELS = ("any", "p50", "p80", "p95")
REPEATS, DRAWS, RHOS = 200, (16, 128), (0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5)
WRONG = [(e, s) for e in fc.ERRORS for s in ("weak", "strong")] + [("no deaths", "strong")]
NAMES = ["right", "copy", "recorded"] + [f"{e}|{s}" for e, s in WRONG]
BETTER_HIGH = {"AP"}
FROM_DRAWS_ONLY = {"CRPS", "QS99", "MCR", "RESOLUTION"}


def measure_names() -> list[tuple[str, str, str]]:
    """(measure, read from, level) in the order in which the scores are stored."""
    out = [
        (m, how, v)
        for how in ("16", "128", "exact")
        for v in LEVELS
        for m in ("AP", "BRIER", "MCB", "COUNT", "COUNT-A", "COUNT-Q", "CRPS")
        if not (m == "CRPS" and how == "exact")
    ]
    out += [(m, how, "none") for how in ("16", "128") for m in ("QS99", "MCR")]
    return out + [("PLACE", "exact", "none"), ("RESOLUTION", "128", "none")]


def prepare(record: str, deaths: str, work: str) -> None:
    import scaling
    from scale_run import Run
    from score_run import TARGETS, Recorded

    plan = HERE.parent / "2026-12-24_scaling_plan"
    fits, run = json.loads((plan / "fits_frozen.json").read_text()), Run(record)
    recorded, out = Recorded(deaths, run.last_known(run.origins[0]) - 35), Path(work)
    out.mkdir(parents=True, exist_ok=True)
    n = len(run.cells)
    keep = {k: np.zeros((3, 6, STARTS, n), np.float32) for k in ("p", "log_mu", "log_theta")}
    history = np.zeros((3, STARTS, 36, n), np.float32)
    first = np.zeros((3, STARTS, n), np.float32)  # recorded deaths in forecast month 1
    for i, origin in enumerate(run.origins):
        logit, mu, theta = run.load(origin)
        last = run.last_known(origin)
        for k, target in enumerate(TARGETS):
            fit = fits[target]
            for h, step in enumerate(STEPS):
                gate, body = (np.array(fit[part][step - 1]) for part in ("gate", "body"))
                m, t = (a[:, step - 1, k].astype(float).mean(axis=0) for a in (mu, theta))
                m, t = scaling.scaled_body(m, t, body, fit["centres"][1])
                keep["p"][k, h, i] = scaling.scaled_gate(
                    logit[step - 1, k], gate, fit["centres"][0]
                )
                keep["log_mu"][k, h, i], keep["log_theta"][k, h, i] = np.log(m), np.log(t)
            history[k, i] = recorded.get(k, np.arange(last - 35, last + 1), run.cells)
            first[k, i] = recorded.get(k, np.array([last + 1]), run.cells)[0]
        print("start month", last + 1, flush=True)
    levels = json.loads((plan / "run_A" / "levels.json").read_text())
    np.save(out / "history.npy", history), np.save(out / "first.npy", first)
    np.save(out / "grid.npy", run.cells)
    for k, v in keep.items():
        np.save(out / f"{k}.npy", v)
    (out / "levels.json").write_text(json.dumps({t: levels[SAVED[t]] for t in TYPES}))


def right_forecasts(work: Path, source: str, k: int, h: int) -> tuple[list, list]:
    """The right forecast of each start month, and which cells had deaths in the last 12 months."""
    history = np.load(work / "history.npy", mmap_mode="r")[k]
    active = [np.asarray(history[i, -12:]).sum(axis=0) > 0 for i in range(STARTS)]
    out = []
    for i in range(STARTS):
        if source == "S2":
            past = np.asarray(history[i], float)
            p, sizes = (past > 0).mean(axis=0), fc.RecordedSizes(past)
        else:
            p, mu, theta = (
                np.load(work / f"{name}.npy", mmap_mode="r")[k, h, i].astype(float)
                for name in ("p", "log_mu", "log_theta")
            )
            sizes = fc.NegativeBinomialSizes(np.exp(mu), np.exp(theta))
        out.append(fc.Forecast(p, sizes, np.arange(len(p))))
    return out, active


def strength(work: str) -> None:
    """Section 6.1. Prints the measured and the simulated numbers, and saves the chosen rho."""
    work = Path(work)
    first, block = np.load(work / "first.npy"), fc.blocks(np.load(work / "grid.npy"))
    chosen = {}
    for k, name in enumerate(TYPES):
        right, _ = right_forecasts(work, "S1", k, 0)
        expected = sum(np.bincount(block, f.p) for f in right)
        scale = sum((f.p * (1 - f.p)).sum() for f in right)

        def number(cells):
            seen = sum(np.bincount(block[c], minlength=len(expected)) for c in cells)
            return ((seen - expected) ** 2).sum() / scale

        real = number([np.flatnonzero(first[k, i] > 0) for i in range(STARTS)])
        rng, made = np.random.default_rng([1, k]), {}
        for rho in RHOS:
            many = [number([c for c, _ in fc.reality(right, block, rho, rng)]) for _ in range(50)]
            made[rho] = float(np.median(many))
        best = strong_enough(made, real)
        chosen[name] = {"rho": best, "recorded": float(real), "simulated": made}
        print(name, chosen[name], flush=True)
    (work / "strength.json").write_text(json.dumps(chosen, indent=1))


def strong_enough(simulated: dict[float, float], recorded: float) -> float:
    """The weakest shared luck that spreads the blocks at least as much as the recorded deaths."""
    enough = [rho for rho, spread in simulated.items() if spread >= recorded]
    if not enough:
        raise ValueError("no strength spreads the blocks as much as the recorded deaths")
    return min(enough)


def _ratio(expected, recorded):
    """abs log of expected / recorded; no value when nothing was recorded."""
    if not recorded:
        return np.nan
    return abs(np.log(expected / recorded)) if expected else np.inf


def _unit(job) -> str:
    work, source, kind, k, h = job
    out = Path(work) / "scores" / f"{source}_{kind}_{TYPES[k]}_{STEPS[h]}.npz"
    if out.exists():
        return f"had {out.name}"
    work, seed = Path(work), [2, source == "S2", kind == "clustered", k, h]
    grid, levels = np.load(work / "grid.npy"), json.loads((work / "levels.json").read_text())
    levels = [float(np.ceil(v)) for v in levels[TYPES[k]].values()]
    rho = json.loads((work / "strength.json").read_text())[TYPES[k]]["rho"] * (kind == "clustered")
    block, rng = fc.blocks(grid), np.random.default_rng(seed)
    right, active = right_forecasts(work, source, k, h)
    given = {"right": right, "copy": right}
    for e, s in WRONG:
        size = None if e == "no deaths" else fc.ERRORS[e][s == "strong"]
        given[f"{e}|{s}"] = [fc.with_error(f, e, size, grid, rng) for f in right]
    for name in given:
        if name.split("|")[0] in ("copy", "too small", "too large", "wrong sizes"):
            if any(not np.array_equal(g.p, f.p) for g, f in zip(given[name], right)):
                raise ValueError(f"{name} changes the chance of deaths")
    exact = {
        n: [[ms.Chances(f.chance(v), a) for v in levels] for f, a in zip(fs, active)]
        for n, fs in given.items()
        if n != "copy"
    }
    exact["copy"], columns = exact["right"], measure_names()
    scores = np.full((REPEATS, len(NAMES), len(columns)), np.nan)
    recorded = np.zeros((REPEATS, 4))
    for r in range(REPEATS):
        real = fc.reality(right, block, rho, rng)
        hits = [[c[y >= v] for v in levels] for c, y in real]
        recorded[r] = [sum(len(h[v]) for h in hits) for v in range(4)]
        pairs = [ms.Pairs(y) for _, y in real]
        for f, name in enumerate(NAMES):
            scores[r, f] = _score(
                name, given.get(name), exact.get(name), real, hits, pairs, active, levels, rng
            )
    # what each forecast expects, for control C3, and what was recorded, for C4
    expects = np.array([[[c.expected[0] for c in m] for m in exact[n]] for n in given])
    out.parent.mkdir(exist_ok=True)
    part = out.with_suffix(".part.npz")
    np.savez_compressed(part, scores=scores, recorded=recorded, expects=expects, rho=rho)
    os.replace(part, out)
    return f"done {out.name}"


def _score(name, months, exact, real, hits, pairs, active, levels, rng) -> list[float]:
    """Every measure for one forecast and one reality: the mean over the start months."""
    n, got = len(active[0]), {}
    drawn = {}
    for s in DRAWS:
        drawn[s] = [
            ms.Draws(np.repeat(c, s), np.repeat(y, s), s, n, a)
            if name == "recorded"
            else ms.Draws(*months[i].draws(s, rng), s, n, a)
            for i, ((c, y), a) in enumerate(zip(real, active))
        ]
    for how in (*DRAWS, "exact"):
        for v, level in enumerate(levels):
            if how == "exact":
                if name == "recorded":
                    continue
                stated = [m[v] for m in exact]
            else:
                stated = [d.chances(level) for d in drawn[how]]
            hit = [h[v] for h in hits]
            key = (str(how), LEVELS[v])
            got["AP", *key] = _mean_where_events([c.ap(x) for c, x in zip(stated, hit)], hit)
            got["BRIER", *key] = np.mean([c.brier(x) for c, x in zip(stated, hit)])
            got["MCB", *key] = np.mean([c.mcb(x) for c, x in zip(stated, hit)])
            expected = np.sum([c.expected for c in stated], axis=0)
            busy = sum(a[x].sum() for a, x in zip(active, hit))
            total = sum(len(x) for x in hit)
            for m, e, o in zip(("", "-A", "-Q"), expected, (total, busy, total - busy)):
                got["COUNT" + m, *key] = _ratio(e, o)
            if how != "exact":
                got["CRPS", *key] = np.mean([d.crps(*x, level) for d, x in zip(drawn[how], real)])
    for s in DRAWS:
        got["QS99", str(s), "none"] = np.mean([d.qs99(*x) for d, x in zip(drawn[s], real)])
        ratio = sum(d.mean.sum() for d in drawn[s]) / sum(y.sum() for _, y in real)
        got["MCR", str(s), "none"] = abs(ratio - 1)
    if name not in ("recorded", "no deaths|strong"):
        place = [ms.places(m, c, y, rng) for m, (c, y) in zip(months, real)]
        got["PLACE", "exact", "none"] = ms.uneven(np.concatenate(place))
        far = [p.resolution(d.mean[c]) for p, d, (c, _) in zip(pairs, drawn[128], real)]
        got["RESOLUTION", "128", "none"] = np.median(far)
    return [got.get(key, np.nan) for key in measure_names()]


def _mean_where_events(values, hit):
    values = [v for v, h in zip(values, hit) if len(h)]
    return np.mean(values) if values else np.nan


def _code() -> str:
    files = [HERE / f for f in ("forecasts.py", "measures.py", "exam.py")]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def run(work: str, workers: str) -> None:
    stamp = Path(work) / "scores" / "code.txt"
    stamp.parent.mkdir(exist_ok=True)
    if stamp.exists() and stamp.read_text() != _code():
        raise SystemExit("these scores were made by other code; start in an empty folder")
    stamp.write_text(_code())
    jobs = [
        (work, source, kind, k, h)
        for h in range(6)
        for k in range(3)
        for source in ("S1", "S2")
        for kind in ("clustered", "independent")
    ]
    with ProcessPoolExecutor(int(workers)) as pool:
        for done in pool.map(_unit, jobs):
            print(done, flush=True)


def win_share(right: np.ndarray, wrong: np.ndarray, high_is_better: bool) -> float:
    """Share of realities the right forecast wins; ties count a half; no value is a loss.

    Scores closer than one part in 10^9 are a tie: they differ only by rounding."""
    right, wrong = (-right, -wrong) if high_is_better else (right, wrong)
    tie = np.isclose(right, wrong, rtol=1e-9, atol=0)
    return round(float(((right < wrong) & ~tie).mean() + 0.5 * tie.mean()), 9)


def report(work: str, out: str) -> None:
    work, out, rows, bad = Path(work), Path(out), [], []
    out.mkdir(parents=True, exist_ok=True)
    columns = measure_names()
    for source in ("S1", "S2"):
        for kind in ("clustered", "independent"):
            for t in TYPES:
                for step in STEPS:
                    unit = f"{source}_{kind}_{t}_{step}"
                    with np.load(work / "scores" / f"{unit}.npz") as f:
                        scores, recorded, expects = f["scores"], f["recorded"], f["expects"]
                    if scores.shape != (REPEATS, len(NAMES), len(columns)):
                        raise ValueError(f"{unit}: wrong shape")
                    for c, (m, how, level) in enumerate(columns):
                        for name in NAMES[1:]:
                            if name == "recorded" and how == "exact":
                                continue
                            if name in ("recorded", "no deaths|strong") and m in (
                                "PLACE",
                                "RESOLUTION",
                            ):
                                continue
                            pair = scores[:, 0, c], scores[:, NAMES.index(name), c]
                            share = win_share(*pair, m in BETTER_HIGH)
                            lost = float(np.isnan(pair).any(axis=0).mean())
                            error, _, size = name.partition("|")
                            rows.append(
                                (
                                    t,
                                    level,
                                    kind,
                                    source,
                                    step,
                                    f"{m}|{how}",
                                    error,
                                    size,
                                    share,
                                    lost,
                                )
                            )
                    bad += [f"{unit}: {x}" for x in _controls(scores, recorded, expects, columns)]
    (out / "controls.txt").write_text("\n".join(bad or ["C1 to C4 passed"]) + "\n")
    (out / "win_shares.csv").unlink(missing_ok=True)
    if bad:
        raise SystemExit(f"VOID: {len(bad)} control failures, see {out / 'controls.txt'}")
    names = ["type", "level", "reality", "source", "step", "measure", "error", "strength", "share"]
    table = pd.DataFrame([r[:-1] for r in rows], columns=names)
    table["no_value"] = [r[-1] for r in rows]
    control = table.error.isin(["copy", "recorded"])
    table[~control].to_csv(out / "win_shares.csv", index=False)
    table[control].to_csv(out / "controls.csv", index=False)
    print("controls passed; table written")


def _controls(scores, recorded, expects, columns) -> list[str]:
    bad, given = [], [n for n in NAMES if n != "recorded"]
    for c, (m, how, level) in enumerate(columns):
        high = m in BETTER_HIGH
        right, copy, truth = (scores[:, NAMES.index(n), c] for n in ("right", "copy", "recorded"))
        if m in ("AP", "CRPS", "BRIER") and how != "exact":
            valid = np.isfinite(right)
            if win_share(right[valid], truth[valid], high) > 0:
                bad.append(f"C1: the recorded values do not always win in {m}|{how} {level}")
        both = ~np.isnan(right) & ~np.isnan(copy)
        if both.any() and (how != "exact" or m == "PLACE"):
            share = win_share(right[both], copy[both], high)
            if not 0.3 <= share <= 0.7:
                bad.append(f"C2: a copy of the right forecast gives {share} in {m}|{how} {level}")
    total = expects.sum(axis=1)  # forecast x level, summed over the start months
    base = total[given.index("right")]
    for e, s in WRONG:
        now = total[given.index(f"{e}|{s}")]
        factor = fc.ERRORS[e][s == "strong"] if e in ("too rare", "too often") else 1.0
        want = 0.0 if e == "no deaths" else factor * base[0]
        if abs(now[0] - want) > 1e-3 * base[0]:
            bad.append(f"C3: {e} {s} expects {now[0]:.2f} cells, not {want:.2f}")
        if e == "wrong cells" and np.abs(now - base).max() > 1e-3 * base[0]:
            bad.append(f"C3: {e} {s} changes a total")
    error = recorded.std(axis=0, ddof=1) / np.sqrt(len(recorded))
    for v, level in enumerate(LEVELS):
        if abs(recorded[:, v].mean() - base[v]) > 5 * error[v]:
            bad.append(f"C4: {recorded[:, v].mean():.2f} cells at {level}, expected {base[v]:.2f}")
    return bad


if __name__ == "__main__":
    {"prepare": prepare, "strength": strength, "run": run, "report": report}[sys.argv[1]](
        *sys.argv[2:]
    )
