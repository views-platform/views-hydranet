"""Expected against recorded number of cells reaching each level, delivered and scaled, split by
whether the cell had deaths in the last 12 known months."""

import json, sys
import numpy as np, pandas as pd
from scale_run import Run, arms
from score_run import TARGETS, Recorded, forecasts

arch, deaths, rec, first, lev, out = sys.argv[1:]
first = int(first)
fits = json.load(open("fits_frozen.json"))
L = json.load(open(lev))
recd = Recorded(deaths, first - 48)
run = Run(rec)
rows = []
have = (None, None)


def add(name, t, k, o, months, cells, get):
    last = int(months[0]) - 1
    y = recd.get(k, months, cells)
    act = recd.get(k, np.arange(last - 11, last + 1), cells).sum(0) > 0
    for h in range(36):
        d = get(h)
        for l, v in L[t].items():
            p = (d >= v).mean(1)
            for g, m in (("deaths last 12m", act), ("none last 12m", ~act)):
                rows.append((t[3:5], o, h + 1, l, name, g, p[m].sum(), int((y[h] >= v)[m].sum())))


for t, months, cells, cube in forecasts(arch):
    k = TARGETS.index(t)
    add("delivered", t, k, int(months[0]) - 1, months, cells, lambda h: cube[h])
print("delivered done", flush=True)
for o in run.origins:
    z, mu, th = run.load(o)
    last = run.last_known(o)
    for k, t in enumerate(TARGETS):
        rng = np.random.default_rng([k, o])
        add(
            "scaled",
            t,
            k,
            last,
            last + 1 + np.arange(36),
            run.cells,
            lambda h: arms(z[h, k], mu[:, h, k], th[:, h, k], fits[t], h, rng)["scaled"],
        )
pd.DataFrame(rows, columns="type last step level arm group expected recorded".split()).to_csv(
    out, index=False
)
print("OK")
