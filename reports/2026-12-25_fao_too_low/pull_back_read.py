"""The outputs of pull_back_simulation.py for several seeds, side by side.

    python pull_back_read.py <output of seed 0> <output of seed 1> ...

One line per form and quantity; the values are in the order of the files given.
"""

import re
import sys

FORMS = ("free", "slope_only", "bounded_last", "bounded_mix")


def read(path):
    """{form: {quantity: text}} of one seed."""
    out, form, lines = {}, None, open(path).read().splitlines()
    for line, following in zip(lines, lines[1:] + [""]):
        if line.strip() in FORMS:
            form = line.strip()
            out[form] = {}
        elif form and line.startswith("  1."):
            for part in following.split(";"):
                name, value = part.rsplit(":", 1)
                out[form]["month 1, no feedback, last month " + name.strip()] = value.split()[0]
        elif form and line.startswith("  2."):
            months, stops, largest = following.split(";")
            for name, value in re.findall(r"(month \d+): (\d+%)", months):
                out[form]["world total, " + name] = value
            out[form]["world: trajectories with a stop, of 32"] = stops.split()[-3]
            out[form]["world: largest draw / largest training value"] = largest.split()[-1]
        elif form and line.startswith("  3."):
            together, alone = re.findall(r"(-?\d+\.\d+) when", following)
            out[form]["slope beyond the data, both grow"] = together
            out[form]["slope beyond the data, only last month grows"] = alone
        elif form and "times the largest training value: stopped" in line:
            k = line.split()[2]
            out[form][f"cell at {k}x: stopped, of 200"] = line.split("stopped ")[1].split()[0]
            for name, value in re.findall(r"(month \d+): (\d+%|none left)", line):
                out[form][f"cell at {k}x, {name}"] = value
    seen = float(re.search(r"largest training value (\d+)", lines[0]).group(1))
    for quantities in out.values():
        key = "world: largest draw / largest training value"
        quantities[key] = f"{float(quantities[key]) / seen:.1f}"
    return out


def main(*paths):
    seeds = [read(p) for p in paths]
    for form in FORMS:
        print(f"\n{form}")
        for quantity in seeds[0][form]:
            print(f"  {quantity:48s} " + "  ".join(f"{s[form][quantity]:>6s}" for s in seeds))


if __name__ == "__main__":
    main(*sys.argv[1:])
