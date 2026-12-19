# ruff: noqa
import json, sys, glob, os

d = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(d + "/results/lean_*.json")):
    r = json.load(open(f))
    print(
        f"== {r['model']} body={r['config']['body']} comp={r['config']['forecast_composition']} seed={r['config']['torch_seed']} | {r.get('seconds')} s | GPU {r.get('gpu_peak_gib')} GiB | whole {r.get('whole_numbers')} finite {r.get('finite')} different {r.get('trajectories_all_different')} | largest {r.get('largest_value')} | problems {r['problems'] or 'none'}"
    )
    if "stopped" in r:
        print("   STOPPED:", r["stopped"][:500])
        continue
    for tg, per in r["by_target_and_month"].items():
        row = []
        for k in ("1", "6", "12", "18", "24", "36"):
            s = per[k]
            row.append(
                f"m{k}: {s['total_new'][0]:.0f}/{s['total_dec'][0]:.0f} g{100 * (s['gate_mean_new'] / s['gate_mean_dec'] - 1):+.1f}%"
            )
        print(
            "  ",
            tg,
            "new/Dec world total, gate difference |",
            " | ".join(row),
            "| Dec not whole:",
            per["december_values_not_whole"],
            "| outside land:",
            max(
                per[k]["deaths_outside_land_cells_new"] for k in ("1", "6", "12", "18", "24", "36")
            ),
        )
