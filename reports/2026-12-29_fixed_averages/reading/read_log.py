"""Signs 1 to 3 of "did not train" (PREREGISTRATION.md section 6), from the per-lesson files.

    python read_log.py --last 10 B42=<trajectory.csv> F42=... X42=... T42=... Tx42=...

`--last` is how many lessons at the end are read: 10, so lessons 291 to 300 of a run and 31 to 40
of a rehearsal. The body's loss is that of state-based violence.

  sign 1  a loss is not a number at any lesson
  sign 2  over the last lessons, the loss is 0.9 or more of the loss of the best single number
  sign 3  over the last lessons, the loss of F and X is more than 1.5 times that of arm B with the
          same seed, and that of Tx more than 1.5 times that of arm T

If an arm B shows sign 2, the sign is at fault: it is dropped for every arm, and that is said.
The windows of one seed must be the same in every arm; the loss of the best single number depends
on the windows alone, so it is compared, and a difference stops the script.
"""

import argparse
import re

import numpy as np
import pandas as pd

LOSS, BEST = "loss/body/lr_sb_best", "best_constant/body/lr_sb_best"
PARTNER = {"F": "B", "X": "B", "Tx": "T"}


def read(runs, last):
    """`runs` {name: table}. Returns {name: list of signs} and the lines to print."""
    ends, signs, said = {}, {n: [] for n in runs}, []
    for name, table in runs.items():
        losses = table[[c for c in table.columns if c.startswith("loss/")]].to_numpy(float)
        bad = np.flatnonzero(~np.isfinite(losses).all(axis=1))
        if len(bad):
            signs[name].append(f"sign 1 (lesson {table['lesson'].iloc[bad[0]]})")
            said.append(f"{name}: signs 2 and 3 are not read, its loss is not a number")
            continue
        if len(table) < last:
            raise SystemExit(f"{name}: {len(table)} lessons, fewer than the {last} to read")
        ends[name] = table.tail(last)
    for name, end in ends.items():
        arm, seed = re.fullmatch(r"(.*?)(\d+)", name).groups()
        partner = f"{PARTNER.get(arm)}{seed}"
        own, best = end[LOSS].mean(), end[BEST].mean()
        ratio, against = own / best, None
        for other, rows in ends.items():
            if other.endswith(seed) and len(rows) == len(end):
                if not np.allclose(rows[BEST], end[BEST], rtol=1e-4):
                    raise SystemExit(f"{name} and {other} did not train on the same windows")
        if ratio >= 0.9:
            signs[name].append(f"sign 2 ({ratio:.2f} of the best single number)")
        if partner in ends:
            against = own / ends[partner][LOSS].mean()
            if against > 1.5:
                signs[name].append(f"sign 3 ({against:.2f} times {partner})")
        first, final = end["lesson"].iloc[0], end["lesson"].iloc[-1]
        said.append(
            f"{name}: lessons {first} to {final}: loss {own:.4g}, {ratio:.3f} of the best single "
            f"number" + (f", {against:.3f} times {partner}" if against is not None else "")
        )
    if any(n.startswith("B") and any("sign 2" in s for s in v) for n, v in signs.items()):
        signs = {n: [s for s in v if "sign 2" not in s] for n, v in signs.items()}
        said.append("An arm B shows sign 2: the sign is dropped for every arm. Tell the owner.")
    for name, v in signs.items():
        said.append(f"{name}: " + ("DID NOT TRAIN: " + "; ".join(v) if v else "no sign"))
    return signs, said


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--last", type=int, default=10)
    p.add_argument("runs", nargs="+")
    o = p.parse_args()
    tables = {n: pd.read_csv(f) for n, _, f in (r.partition("=") for r in o.runs)}
    marks, lines = read(tables, o.last)
    print("\n".join(lines))
    print("--untrained " + (",".join(n for n, v in marks.items() if v) or "(none)"))
