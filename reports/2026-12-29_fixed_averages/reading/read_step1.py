"""Read step 1 of the battery by the rules of PREREGISTRATION.md (sections 5, 6 and 8).

    python read_step1.py <deaths.parquet> <out folder> B42=<reader folder> B43=... F42=... F43=...
        X42=... X43=... T42=... Tx42=... [--untrained X42,F43] [--resamples 2000]
        [--test 504-516] [--training 432-492]

A reader folder is the output of `../reader/read_month1.py` for a point body. An arm is named by
its letters and its seed. Every arm that is not B is compared with arm B of the same seed.
`--untrained` names runs that signs 1 to 3 (`read_log.py`, from the training log) already marked.

Out: `start_months.csv` (every start month by itself), `pooled.csv`, `REPORT.txt`.

Where the text of the pre-registration leaves something open, this script does the following.
  a. Signs 4 to 6 are read in state-based violence, over the 13 test start months together.
  b. An arm counts as trained only if both its seeds trained: every label needs both.
  c. "The one with the larger C" (best of F and X) is the one with the larger average of its two
     seeds' C. If the other one is "larger" and the best is not, the report says so.
  d. Best "no difference" and the other neither "no difference" nor untrained: the table has no
     row; the class is "between". The same for "smaller".
  e. "Too high" (overshoot): the replacement's own E-fit is above +0.2 on both seeds. On one seed
     only, it is noted and changes nothing.
  f. A class average gives every cell-start-month the same weight. An interval is the 5th to the
     95th percentile over resamples of cells.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reader"))
from check_reader import CLASSES, EDGES, deaths_in, load  # noqa: E402

NAMES = ("sb", "ns", "os")
DELTA = 0.2
JUDGED = ("100-999", "1000+")
SOFTPLUS = "mse_softplus_point"


class Run:
    def __init__(self, name, folder, months):
        found = re.fullmatch(r"(.*?)(\d+)", name)
        if not found:
            raise SystemExit(f"{name!r}: write the arm and its seed, for example B42")
        self.name, self.arm, self.seed = name, found[1], int(found[2])
        folder, self.model, self.cells = load(folder)
        if "z" not in self.model["arrays"]:
            raise SystemExit(f"{name}: {self.model['body_setting']} is not a point body")
        origin_of = dict(zip(self.model["last_known_months"], self.model["origins"]))
        missing = sorted(set(months) - set(origin_of))
        if missing:
            raise SystemExit(f"{name}: start months {missing} are not in {folder}")
        z, gate = [], []
        for month in months:
            with np.load(folder / f"month1_origin{origin_of[month]}.npz") as f:
                z.append(f["z"].astype(np.float64).mean(0).astype(np.float32))
                p = 1 / (1 + np.exp(-f["logit_gate"].astype(np.float64)))
                gate.append(p.mean(0).astype(np.float32))
        self.z, self.gate = np.stack(z), np.stack(gate)  # [start month, type, cell]


def interval(values, cell, draws, seed=0):
    """Average of `values` and its 90% interval; resamples cells, a cell brings all its rows."""
    values = np.asarray(values, np.float64)
    _, where = np.unique(cell, return_inverse=True)
    total, count = np.bincount(where, values), np.bincount(where)
    rng, n, means = np.random.default_rng(seed), len(count), []
    step = max(1, 2_000_000 // n)
    for i in range(0, draws, step):
        take = rng.integers(n, size=(min(step, draws - i), n))
        means.append(total[take].sum(1) / count[take].sum(1))
    low, high = np.percentile(np.concatenate(means), [5, 95])
    return {"value": values.mean(), "low": low, "high": high, "n": len(values), "cells": n}


def label(seeds):
    """The word for one replacement in one class, from its contrast on each seed."""
    if len(seeds) < 2:
        return "one seed"
    if all(s["value"] >= DELTA and s["low"] > 0 for s in seeds):
        return "larger"
    if all(s["low"] > -DELTA and s["high"] < DELTA for s in seeds):
        return "no difference"
    if all(s["value"] <= -DELTA and s["high"] < 0 for s in seeds):
        return "smaller"
    return "between"


def anchor(seeds):
    if len(seeds) < 2:
        return "one seed"
    if all(s["high"] < -DELTA for s in seeds):
        return "short"
    if all(s["low"] > -DELTA for s in seeds):
        return "not short"
    return "undecided"


def class_verdict(labels, contrasts, short, too_high, trained):
    """Section 8, one class. `labels`, `contrasts` (average over seeds), `too_high` and `trained`
    by arm. Returns the verdict and the notes that go with it."""
    notes = []
    if not trained["B"]:
        return "not answered", ["arm B did not train"]
    usable = [a for a in ("F", "X") if trained.get(a)]
    notes += [f"arm {a} did not train" for a in ("F", "X") if a in trained and not trained[a]]
    if not usable:
        return "not answered", notes
    best = max(usable, key=lambda a: contrasts[a])
    others = [a for a in usable if a != best]
    notes.append(f"best of F and X: {best}")
    for a in others:
        if labels[a] != labels[best]:
            notes.append(
                f"the two disagree: {best} {labels[best]} ({contrasts[best]:+.2f}), "
                f"{a} {labels[a]} ({contrasts[a]:+.2f})"
            )
    if labels[best] == "larger":
        if too_high[best]:
            notes.append(f"arm {best} is above +{DELTA} on its own training months on both seeds")
        if short == "short":
            return ("larger, and too high" if too_high[best] else "supported"), notes
        return {
            "not short": "larger, not a repair",
            "undecided": "larger; repair not decided",
        }[short], notes
    if all(labels[a] == "no difference" for a in usable):
        return "refuted", notes
    if all(labels[a] == "smaller" for a in usable):
        return "refuted, and it helps", notes
    return "between", notes


def overall(verdicts):
    refuted = [v.startswith("refuted") for v in verdicts]
    if "supported" in verdicts and not any(refuted):
        return "supported"
    if all(refuted):
        return "refuted"
    return "the two classes are reported as they are"


def ranks(x):
    order, first, count = np.unique(x, return_inverse=True, return_counts=True)[0:3]
    ends = np.cumsum(count)
    return (ends - (count - 1) / 2)[first]


def signs(z, last, body):
    """Signs 4, 5 and 6 over the cells with deaths in the last known month."""
    active = last > 0
    a, d, out = z[active].astype(np.float64), last[active], []
    spread = a.std()
    if spread < 0.05:
        out.append(f"sign 4 (spread of z {spread:.3f})")
        follows = 0.0
    else:
        follows = np.corrcoef(ranks(a), ranks(d))[0, 1]
    if follows < 0.3:
        out.append(f"sign 5 (rank correlation {follows:.2f})")
    big = last >= 100
    if body == SOFTPLUS and big.any() and (z[big] < 0.01).all():
        out.append("sign 6 (z below 0.01 in every cell with 100 or more deaths)")
    return out, spread, follows


def months_in(text):
    low, _, high = text.partition("-")
    return list(range(int(low), int(high or low) + 1))


def write(path, rows):
    names = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, names)
        w.writeheader()
        w.writerows(rows)


def words(s):
    return (
        f"{s['value']:+.2f} ({s['low']:+.2f} to {s['high']:+.2f}; {s['n']} in {s['cells']} cells)"
    )


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("deaths")
    p.add_argument("out", type=Path)
    p.add_argument("runs", nargs="+")
    p.add_argument("--untrained", default="")
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--test", type=months_in, default=months_in("504-516"))
    p.add_argument("--training", type=months_in, default=months_in("432-492"))
    o = p.parse_args(argv)
    if set(o.test) & set(o.training):
        raise SystemExit("a start month is in both ranges")
    months = sorted(o.training + o.test)
    runs = {}
    for text in o.runs:
        name, _, folder = text.partition("=")
        if name in runs or not folder:
            raise SystemExit(f"{text!r}: write each run once, as B42=<folder>")
        runs[name] = Run(name, folder, months)
    marked = {n for n in o.untrained.split(",") if n}
    if marked - set(runs):
        raise SystemExit(f"--untrained names runs that are not here: {sorted(marked - set(runs))}")
    one = next(iter(runs.values()))
    for r in runs.values():
        if r.model["types"] != one.model["types"] or any(
            not np.array_equal(r.cells[k], one.cells[k]) for k in one.cells
        ):
            raise SystemExit(f"{r.name} and {one.name} do not hold the same cells and types")
        if f"B{r.seed}" not in runs and r.arm != "Tx":
            raise SystemExit(f"{r.name}: arm B with seed {r.seed} is not here")

    ids = one.cells["priogrid_id"]
    held = sorted(set(months) | {m + 1 for m in months})
    record = deaths_in(o.deaths, held, ids, one.model["types"])
    at = {m: i for i, m in enumerate(held)}
    last = np.stack([record[at[m]] for m in months])  # [start month, type, cell]
    truth = np.stack([record[at[m + 1]] for m in months])
    t, persist = np.log1p(truth), np.log1p(last)
    size = np.digitize(last, EDGES)
    is_test = np.isin(months, o.test)
    parts = {"test": np.flatnonzero(is_test), "training": np.flatnonzero(~is_test)}
    cell_no = np.broadcast_to(np.arange(len(ids)), (len(months), len(ids)))

    pooled, single, found = [], [], {}

    def add(what, run, part, k, values):
        """`values` [start month, cell] of one type: the pooled row and one row per start month."""
        for c, name in enumerate(CLASSES):
            i = parts[part]
            pick = size[i, k] == c
            if not pick.any():
                continue
            v = values[i]
            s = interval(v[pick], cell_no[i][pick], o.resamples)
            key = {"what": what, "run": run, "months": part, "type": NAMES[k], "class": name}
            pooled.append(key | s)
            found[what, run, part, NAMES[k], name] = s
            for row, m in enumerate(i):
                if pick[row].any():
                    here = v[row][pick[row]]
                    single.append(
                        key | {"last_known_month": months[m], "n": len(here), "value": here.mean()}
                    )

    log, untrained = [], {}
    for r in runs.values():
        reasons, spread, follows = signs(
            r.z[parts["test"], 0], last[parts["test"], 0], r.model["body_setting"]
        )
        if r.name in marked:
            reasons.append("marked from its training log (signs 1 to 3)")
        untrained[r.name] = reasons
        log.append(
            f"  {r.name}: {r.model['body_setting']}, normalisation {r.model['normalisation']}; "
            f"spread of z {spread:.2f}, rank correlation {follows:.2f}: "
            + (f"DID NOT TRAIN: {'; '.join(reasons)}" if reasons else "no sign")
        )
        for k in range(len(NAMES)):
            for part in parts:
                add("E", r.name, part, k, r.z[:, k] - t[:, k])
            if r.arm != "B" and f"B{r.seed}" in runs:
                add(
                    "C",
                    r.name,
                    "test",
                    k,
                    r.z[:, k].astype(np.float64) - runs[f"B{r.seed}"].z[:, k],
                )
            i = parts["test"]
            active = last[i, k] > 0
            if active.any():
                x, y = persist[i, k][active], r.z[i, k][active].astype(np.float64)
                slope = np.polyfit(x, y, 1)[0] if np.ptp(x) > 0 else np.nan
                pooled.append(
                    {
                        "what": "slope of z on log(1 + deaths last month)",
                        "run": r.name,
                        "months": "test",
                        "type": NAMES[k],
                        "class": "all with deaths",
                        "value": slope,
                        "n": int(active.sum()),
                    }  # fmt: skip
                )
            brier = np.mean((r.gate[i, k].astype(np.float64) - (truth[i, k] > 0)) ** 2)
            pooled.append(
                {
                    "what": "gate Brier score",
                    "run": r.name,
                    "months": "test",
                    "type": NAMES[k],
                    "class": "all cells",
                    "value": brier,
                    "n": truth[i, k].size,
                }  # fmt: skip
            )
    for k in range(len(NAMES)):
        for part in parts:
            add(
                "yardstick: same as last month minus outcome",
                "record",
                part,
                k,
                persist[:, k] - t[:, k],
            )
            add("yardstick: average outcome", "record", part, k, t[:, k])
    arms = {}
    for r in runs.values():
        arms.setdefault(r.arm, []).append(r)
    for arm, two in arms.items():
        two.sort(key=lambda r: r.seed)
        if len(two) == 2:
            for k in range(len(NAMES)):
                add(
                    f"seed {two[1].seed} minus seed {two[0].seed}", arm, "test", k,
                    two[1].z[:, k].astype(np.float64) - two[0].z[:, k],
                )  # fmt: skip

    trained = {arm: all(not untrained[r.name] for r in two) for arm, two in arms.items()}

    def seeds(what, arm, part, kind, name):
        keys = [(what, r.name, part, kind, name) for r in arms[arm]]
        return [found[key] for key in keys if key in found]

    said = [
        "STEP 1, read by PREREGISTRATION.md sections 5, 6 and 8",
        "",
        "Did it train?",
        *log,
        "",
    ]
    verdicts = []
    for name in JUDGED:
        said.append(f"State-based violence, {name} deaths in the last known month")
        labels, average, too_high = {}, {}, {}
        for arm in arms:
            fit = seeds("E", arm, "training", "sb", name)
            for r, s in zip(arms[arm], fit):
                said.append(f"  {r.name}: E on training months {words(s)}")
            too_high[arm] = len(fit) >= 2 and all(s["value"] > DELTA for s in fit)
            if arm == "B":
                continue
            both = seeds("C", arm, "test", "sb", name)
            if not both:
                continue
            for r, s in zip(arms[arm], both):
                said.append(f"  {r.name} minus B{r.seed}: C {words(s)}")
            labels[arm] = label(both)
            average[arm] = float(np.mean([s["value"] for s in both]))
            shown = labels[arm] if trained[arm] else "did not train, no label"
            said.append(f"  arm {arm}: {shown}")
        short = anchor(seeds("E", "B", "training", "sb", name))
        said.append(f"  arm B on its own training months: {short}")
        ready = all(a in labels for a in ("F", "X")) and "one seed" not in (
            short, *(labels[a] for a in ("F", "X")))  # fmt: skip
        if not ready:
            said += ["  VERDICT: not read (arms B, F and X on two seeds are needed)", ""]
            continue
        verdict, notes = class_verdict(labels, average, short, too_high, trained)
        verdicts.append(verdict)
        said += [f"  VERDICT: {verdict}", *(f"    {n}" for n in notes), ""]
    if len(verdicts) == len(JUDGED):
        said.append(f"H-BN over the two classes: {overall(verdicts)}")
    if "Tx" in arms and "X" in arms:
        if trained["Tx"]:
            trap = "not confirmed (Tx trained)"
        elif trained["X"]:
            trap = "confirmed in HydraNet (Tx did not train and X did)"
        else:
            trap = "not read (neither Tx nor X trained)"
        said.append(f"Trap M2, a softplus on a log-scale output: {trap}")

    o.out.mkdir(parents=True, exist_ok=True)
    write(o.out / "pooled.csv", pooled)
    write(o.out / "start_months.csv", single)
    text = "\n".join(said) + "\n"
    (o.out / "REPORT.txt").write_text(text)
    print(text)
    return verdicts, found


if __name__ == "__main__":
    main(sys.argv[1:])
