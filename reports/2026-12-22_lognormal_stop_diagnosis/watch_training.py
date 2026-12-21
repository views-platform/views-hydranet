# ruff: noqa
"""Why does training widen the lognormal's spread? Watch it lesson by lesson (#829).

Runs the model's own training (`main.py -r calibration -t`) with one read-only tap on
`TrainingForensics.record_params`, which the training loop already calls at every step of every
window with the body's activated numbers `(m, s)` per cell and the recorded log1p deaths. Nothing
in the package is changed.

Per lesson and target, over the cells with deaths in the training windows, it records:

* the model's spread `s`: median, 90th and 99th percentile, largest; share above 5 and above 10;
* the model's `m` (log of the median): median;
* `s_wanted`: the one spread that makes the recorded deaths most likely GIVEN the model's own `m`
  (searched on a grid of 80 values from 0.2 to 40, with the body's own `log_prob_counts`).
  If the model's `s` follows `s_wanted`, the spread is wide because the median `m` is far from the
  recorded sizes (the spread pays for a poorly placed median). If the model's `s` is far above
  `s_wanted`, something else widens it;
* the same, split by recorded size: 1 to 3 deaths, 4 to 100, above 100;
* the spread in cells WITHOUT deaths (the loss does not read them): median and 99th percentile;
* the number of death cells and the largest recorded count.

A "lesson" here is one call of `TrainingForensics.finalize_lesson`. The training loop calls it
once per lesson and once more for the BatchNorm recalibration pass at the end; the rows are
numbered in call order, and the last row is marked when the log says recalibration ran.

Usage, on a pod with the 0.3.0 venv and data of `pod_run_model.sh`, total_lessons set as for the
rehearsal (40):

    cd <views-models>/models/calm_lognormal
    DIAG_OUT=/workspace/watch WANDB_MODE=offline <venv>/bin/python <path>/watch_training.py -r calibration -t

Output: `$DIAG_OUT/lessons.jsonl` (one line per lesson, written as it goes) and each line also in
the log, prefixed `WATCH `.
"""

import json
import math
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

from views_hydranet.distributions.lognormal import LognormalFamily
from views_hydranet.utils.training_forensics import TrainingForensics

OUT = Path(os.environ.get("DIAG_OUT", "watch_out"))
S_GRID = torch.logspace(math.log10(0.2), math.log10(40.0), 80, dtype=torch.float64)
GROUPS = {"1-3": (1, 3), "4-100": (4, 100), ">100": (101, float("inf"))}

_buf: dict = {}
_lesson = {"n": 0}


def _record_params(self, namespaced_key, params, y, step_idx=None):
    _original_record_params(self, namespaced_key, params, y, step_idx=step_idx)
    p = params.detach().to("cpu", torch.float64).reshape(-1, params.shape[-1])
    yv = y.detach().to("cpu", torch.float64).reshape(-1)
    _buf.setdefault(namespaced_key, []).append((p[:, 0], p[:, 1], yv))


def _q(v):
    if v.numel() == 0:
        return None
    v = v.numpy()
    return {"q50": float(np.quantile(v, 0.5)), "q90": float(np.quantile(v, 0.9)),
            "q99": float(np.quantile(v, 0.99)), "max": float(v.max())}


def _s_wanted(m, y):
    if m.numel() == 0:
        return None
    # log-likelihood of the recorded counts for each spread on the grid, the model's m held fixed
    ll = torch.stack([LognormalFamily.log_prob_counts(m, torch.full_like(m, s), y).sum() for s in S_GRID])
    return float(S_GRID[int(torch.argmax(ll))])


def _finalize_lesson(self):
    _original_finalize(self)
    _lesson["n"] += 1
    row = {"lesson_call": _lesson["n"], "targets": {}}
    for key, chunks in _buf.items():
        m = torch.cat([c[0] for c in chunks])
        s = torch.cat([c[1] for c in chunks])
        y = torch.round(torch.expm1(torch.cat([c[2] for c in chunks])))
        dead = y >= 1
        md, sd, yd = m[dead], s[dead], y[dead]
        t = {
            "death_cells": int(dead.sum()),
            "largest_count": float(yd.max()) if yd.numel() else None,
            "s_death": _q(sd),
            "share_s_above_5": float((sd > 5).double().mean()) if sd.numel() else None,
            "share_s_above_10": float((sd > 10).double().mean()) if sd.numel() else None,
            "m_death_median": float(md.median()) if md.numel() else None,
            "s_wanted": _s_wanted(md, yd),
            "s_no_death": _q(s[~dead]),
            "by_size": {},
        }
        for g, (lo, hi) in GROUPS.items():
            sel = (yd >= lo) & (yd <= hi)
            t["by_size"][g] = {
                "n": int(sel.sum()),
                "s_median": float(sd[sel].median()) if sel.any() else None,
                "m_median": float(md[sel].median()) if sel.any() else None,
                "log_count_median": float(torch.log(yd[sel]).median()) if sel.any() else None,
                "s_wanted": _s_wanted(md[sel], yd[sel]),
            }
        row["targets"][key] = t
    _buf.clear()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "lessons.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print("WATCH " + json.dumps(row), flush=True)


_original_record_params = TrainingForensics.record_params
_original_finalize = TrainingForensics.finalize_lesson
TrainingForensics.record_params = _record_params
TrainingForensics.finalize_lesson = _finalize_lesson

if __name__ == "__main__":
    sys.argv = ["main.py"] + sys.argv[1:]
    # The full path: ModelPathManager reads the model name from main.py's __file__.
    runpy.run_path(str(Path("main.py").resolve()), run_name="__main__")
