"""Is the reader's forecast month 1 the month 1 of a full forecast? Compare it with a record.

    python check_reader.py <reader folder> <record folder> <deaths.parquet> [--allow X]

`<reader folder>` is the output of `read_month1.py`. `<record folder>` is a record of a full
forecast of the same model, written by `record_forecast2.py` (one file per trajectory, float16).
`<deaths.parquet>` is the run's own data file with the recorded deaths as counts (`month_id`,
`priogrid_id` and one column per type).

First: both must hold the same cells in the same order, the same family of body, and the same
number of trajectories. Then, for every start month both have and every dropout pass (the
record's trajectory k belongs to pass k // trajectories per pass; its trajectories of one pass
must agree in month 1), one line per type, per size class of the cell's recorded deaths in the
last known month (0, 1-9, 10-99, 100-999, 1000+) and per number: the body's mean, its shape, the
gate. A line passes when all three hold:

  1. the sum over the cells (of the mean, of the shape, of the gate's probability) is within 1%
     of the record's;
  2. the correlation over the cells (of log mean, log shape, the gate's log-odds) is at least
     0.999. With fewer than two cells or no spread it is not defined and is left out;
  3. no cell differs by more than float16 rounding alone can cause.

The tolerance of 3. The record keeps each number x (a logarithm or log-odds) as the nearest
float16, which is at most half a float16 step from x: 2**-11 of the power of two below |x|, so
at most 0.049% of |x| (0.002 at |x| = 5, 0.004 at |x| = 10), and 3e-8 for |x| below 6e-5. The
reader keeps float32, one float32 step is added for it. A cell is "beyond rounding" when
|reader - record| is above that. Both scripts compute x with the same formula from the same
float32 output of the network, so the same forward pass gives no cell beyond rounding.

If no cell is beyond rounding, 1. and 2. are not held against the line: the reader then equals
the record as far as the record can say, and a sum or correlation off by more comes from the
record's rounding (for a sum, only above |x| = 20; for a correlation, when the cells of a class
differ from each other by less than the rounding). The numbers are printed all the same.

`--allow X` (default 0) widens 3. by X, in the units of x. Two runs of the same model on
different hardware can differ by more than nothing; then the lines show how much, and X is a
decision for whoever reads them. 1. and 2. then decide with it.

A start month of the record with fewer trajectories than the others (a run that stopped) is
compared in the passes it holds completely. Exit status 0 only if no line failed and at least
one comparison was made.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

CLASSES = ("0", "1-9", "10-99", "100-999", "1000+")
EDGES = (0.5, 9.5, 99.5, 999.5)
SUM_WITHIN, CORRELATION = 0.01, 0.999


def chance(x):
    return 1 / (1 + np.exp(-x))


NUMBERS = (
    ("mean", "log_mu", np.exp),
    ("shape", "log_theta", np.exp),
    ("gate", "logit_gate", chance),
)


def rounding(record, reader):
    """The largest |reader - record| that rounding alone can cause, per value (finite values)."""
    half_step = 0.5 * np.spacing(np.abs(record).astype(np.float16)).astype(np.float64)
    return half_step + np.spacing(np.abs(reader).astype(np.float32)).astype(np.float64)


def deaths_in(parquet, months, cells, types):
    """Recorded deaths [month, type, cell] for `months` (sorted) and `cells` (sorted)."""
    import pyarrow.parquet as pq

    file, months = pq.ParquetFile(parquet), np.asarray(months)
    out = np.full((len(months), len(types), len(cells)), np.nan)
    for i in range(file.num_row_groups):
        table = file.read_row_group(i, columns=["month_id", "priogrid_id", *types])
        month, cell = table["month_id"].to_numpy(), table["priogrid_id"].to_numpy()
        use = np.isin(month, months) & np.isin(cell, cells)
        m, c = np.searchsorted(months, month[use]), np.searchsorted(cells, cell[use])
        for k, name in enumerate(types):
            out[m, k, c] = table[name].to_numpy()[use]
    if np.isnan(out).any():
        raise SystemExit(f"FAIL: {parquet} lacks a recorded value for a cell in months {months}")
    if (out < 0).any() or not np.array_equal(out, np.rint(out)):
        raise SystemExit(
            f"FAIL: {parquet} does not hold counts (a value is negative or a fraction)"
        )
    return out


def compare(reader, record, natural, allow):
    """One line's numbers for the cells of one class. `reader` float32, `record` float16."""
    a, b = reader.astype(np.float64), record.astype(np.float64)
    finite = np.isfinite(a) & np.isfinite(b)
    odd = int((~finite & (a != b)).sum())  # an infinity on one side only, or a missing value
    a, b, limit = a[finite], b[finite], rounding(record[finite], reader[finite])
    apart = np.abs(a - b)
    said = {
        "cells": len(reader),
        "odd": odd,
        "beyond": int((apart > limit + allow).sum()),
        "only_rounding": odd == 0 and not (apart > limit).any(),
        "worst": float((apart / limit).max()) if len(a) else 0.0,
        "apart": float(apart.max()) if len(a) else 0.0,
        "sum": None,
        "correlation": None,
    }
    total_a, total_b = natural(a).sum(), natural(b).sum()
    if total_b > 0:
        said["sum"] = float(total_a / total_b)
    elif total_a == 0:
        said["sum"] = 1.0
    if len(a) >= 2 and a.std() > 0 and b.std() > 0:
        said["correlation"] = float(np.corrcoef(a, b)[0, 1])
    sum_ok = said["sum"] is not None and abs(said["sum"] - 1) <= SUM_WITHIN
    correlation_ok = said["correlation"] is None or said["correlation"] >= CORRELATION
    said["ok"] = (
        odd == 0 and said["beyond"] == 0 and (said["only_rounding"] or (sum_ok and correlation_ok))
    )
    return said


def words(said):
    total = "not defined" if said["sum"] is None else f"{said['sum']:.5f}"
    together = "not defined" if said["correlation"] is None else f"{said['correlation']:.6f}"
    text = (
        f"{said['cells']} cells, sum {total} of the record's, correlation {together}, "
        f"{said['beyond']} cells beyond rounding (largest difference {said['apart']:.2e}; "
        f"at most {said['worst']:.2f} of what float16 rounding allows)"
    )
    if said["odd"]:
        text += f", {said['odd']} cells infinite or missing on one side only"
    return text


def load(folder):
    folder = Path(folder)
    for name in ("model.json", "cells.npz"):
        if not (folder / name).exists():
            raise SystemExit(f"FAIL: {folder / name} is missing")
    with np.load(folder / "cells.npz") as f:
        cells = {name: f[name] for name in ("priogrid_id", "h", "w")}
    return folder, json.loads((folder / "model.json").read_text()), cells


def main(reader, record, parquet, allow=0.0):
    """Print one line per comparison. Returns the number of failed lines, or exits if the two
    folders cannot be compared at all."""
    failed = compared = 0

    def line(what, ok, text):
        nonlocal failed
        failed += not ok
        print(f"{what}: {text}: {'PASS' if ok else 'FAIL'}", flush=True)
        return ok

    reader, mine, my_cells = load(reader)
    record, theirs, their_cells = load(record)
    if mine["body"] != "nb" or theirs.get("body") != "nb":
        raise SystemExit(
            f"FAIL: only a body with a mean and a shape can be compared (reader "
            f"{mine['body']!r}, record {theirs.get('body')!r})"
        )
    same = all(np.array_equal(my_cells[n], their_cells[n]) for n in ("priogrid_id", "h", "w"))
    n = len(my_cells["priogrid_id"])
    line(
        "cells",
        same,
        f"reader {n}, record {len(their_cells['priogrid_id'])}, same ids, rows "
        "and columns in the same order",
    )
    line(
        "family",
        mine["family"] == theirs.get("family"),
        f"reader {mine['family']!r} ({mine.get('name')}), record {theirs.get('family')!r} "
        f"({theirs.get('name')})",
    )
    if "trajectories_per_pass" not in theirs:
        raise SystemExit("FAIL: the record does not say how many trajectories one pass has")
    per_pass, passes = int(theirs["trajectories_per_pass"]), int(mine["passes"])
    held = {}
    for path in record.glob("origin*_t*.npz"):
        origin, k = map(int, re.fullmatch(r"origin(\d+)_t(\d+)", path.stem).groups())
        held.setdefault(origin, set()).add(k)
    most = max((len(ks) for ks in held.values()), default=0)
    fits = line(
        "trajectories",
        most == passes * per_pass and per_pass == mine["trajectories_per_pass"],
        f"reader {passes} passes of {mine['trajectories_per_pass']}, record {most} "
        f"trajectories of {per_pass} per pass",
    )
    if not (same and fits):
        print(f"SUMMARY: the two cannot be compared cell by cell; {failed} lines failed")
        return failed
    last_known = dict(zip(mine["origins"], mine["last_known_months"]))
    both = sorted(set(last_known) & set(held))
    print(
        f"start months in both: {both}; reader only: {sorted(set(last_known) - set(held))}; "
        f"record only: {sorted(set(held) - set(last_known))}"
    )
    if not both:
        print("SUMMARY: no start month is in both; nothing was compared: FAIL")
        return failed + 1
    types = mine["types"]
    months = sorted(last_known[o] for o in both)
    deaths = deaths_in(parquet, months, my_cells["priogrid_id"], types)

    for origin in both:
        size = np.digitize(deaths[months.index(last_known[origin])], EDGES)  # [type, cell]
        with np.load(reader / f"month1_origin{origin}.npz") as f:
            read = {name: f[name] for _, name, _ in NUMBERS}
        for pass_ in range(passes):
            where = f"origin {origin} (last known month {last_known[origin]}) pass {pass_}"
            ks = [pass_ * per_pass + j for j in range(per_pass)]
            if not set(ks) <= held[origin]:
                print(f"{where}: the record does not hold all its trajectories; not compared")
                continue
            month1 = []
            for k in ks:
                with np.load(record / f"origin{origin}_t{k}.npz") as f:
                    month1.append({name: f[name][0] for _, name, _ in NUMBERS})
            shapes = {a.shape for one in month1 for a in one.values()}
            if shapes != {(len(types), n)}:
                line(where, False, f"the record's arrays are {sorted(shapes)} per month")
                continue
            agree = all(
                np.array_equal(one[name], month1[0][name], equal_nan=True)
                for one in month1[1:]
                for name in one
            )
            line(where, agree, f"the record's {per_pass} trajectories agree in month 1")
            for v, kind in enumerate(types):
                for c, label in enumerate(CLASSES):
                    use = size[v] == c
                    for number, name, natural in NUMBERS:
                        what = f"{where} {kind} {label} {number}"
                        if not use.any():
                            print(f"{what}: no cells")
                            continue
                        said = compare(
                            read[name][pass_, v][use], month1[0][name][v][use], natural, allow
                        )
                        line(what, said["ok"], words(said))
                        compared += 1
    if not compared:
        failed += 1
    print(
        f"SUMMARY: {compared} comparisons of cells, {failed} lines failed"
        + (f", with {allow} allowed on top of float16 rounding" if allow else "")
    )
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("reader")
    parser.add_argument("record")
    parser.add_argument("deaths")
    parser.add_argument("--allow", type=float, default=0.0)
    args = parser.parse_args()
    sys.exit(1 if main(args.reader, args.record, args.deaths, args.allow) else 0)
