"""Part e: copy one example of each kind of .npz the counts run wrote, and list what is in it.

python 02_copy_example_arrays.py <folder outside the repository>   (after 01_end_to_end.py identity)"""

import shutil
import sys
from pathlib import Path

from common import COUNTS, GATES, GIANT, ROOT, work_dir

import numpy as np

dest = Path(sys.argv[1]).resolve()
assert not dest.is_relative_to(ROOT)
dest.mkdir(parents=True, exist_ok=True)
src = work_dir("identity") / "reports"  # the diagnostics' own folder
found = sorted(src.rglob("*.npz"))
kinds = {}
for f in found:
    kinds.setdefault(tuple(np.load(f).files), []).append(f)
lines = [
    "# Example arrays from the counts run on made-up data", "",
    "The package saves one kind of `.npz`: one per training window, beside its PNG, written by",
    "`_save_biopsy_arrays` (`views_hydranet/utils/visual_diagnostics.py:1319`). The forecast saves",
    f"pictures but no `.npz`. This run wrote {len(found)} `.npz` files of {len(kinds)} kind(s).", "",
    "Axes: `[time step, row, column, type]`. Row 0 is north. The types are, in order,",
    f"{COUNTS} for `y_reg`, `y_hat_reg`, `y_hat_forecast` and {GATES} for `y_cls`, `y_hat_cls`.", "",
    "- `y_reg`: recorded deaths. `y_hat_reg`: the body's raw output for the same month (one month",
    "  ahead from recorded input, dropout off, taken before this lesson's weight update).",
    "- `y_cls`: 1 if there was a death. `y_hat_cls`: the gate's probability.",
    "- `y_hat_forecast`: gate times body. This is NOT what the forecast delivers for this body",
    "  (it delivers the body alone).",
    "- `time_indices`: the month id of each time step.",
    "- `units`: a text. WRONG for this run: it says log1p counts, the values are counts.",
    "- The real run has windows of 32 x 32 cells; these are 16 x 16. File names contain `:` and",
    "  brackets.", "",
]
for kind, files in kinds.items():
    # the example with the 200,000 cell in it if there is one
    pick = next((f for f in files if np.load(f)["y_reg"].max() == GIANT["value"]), files[-1])
    shutil.copy2(pick, dest / pick.name)
    a = np.load(pick)
    lines += [f"## `{pick.name}`", "", f"One of {len(files)}.", "",
              "| key | shape | dtype | min | max | values below 0 |", "|---|---|---|---|---|---|"]
    for k in a.files:
        v = a[k]
        if v.dtype.kind in "US":
            lines.append(f"| `{k}` | `{v.shape}` | `{v.dtype}` | text: {v.item()} | | |")
        else:
            lines.append(f"| `{k}` | `{v.shape}` | `{v.dtype}` | {v.min():.6g} | {v.max():.6g} | {(v < 0).sum()} |")
    lines += ["", "Per type (min, max):", ""]
    for k in ("y_reg", "y_hat_reg", "y_hat_forecast", "y_cls", "y_hat_cls"):
        names = GATES if "cls" in k else COUNTS
        lines.append(f"- `{k}`: " + "; ".join(f"{n} {a[k][..., j].min():.6g}, {a[k][..., j].max():.6g}" for j, n in enumerate(names)))
    lines += [f"- `time_indices`: {a['time_indices'].tolist()}", ""]
(dest / "LISTING.md").write_text("\n".join(lines))
print("\n".join(lines))
