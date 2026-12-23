import base64, glob, io, sys
import pandas as pd
from PIL import Image
S, R = sys.argv[1], sys.argv[2]
runs = {"NB, 40 lessons": pd.read_csv(f"{S}/eval_copper_kettle/rows.csv"),
        "NB, 300 lessons": pd.read_csv(f"{S}/eval_ck300/rows.csv"),
        "Persistence": pd.read_csv(f"{S}/insights/persistence_rows.csv")}
STEPS = [1, 6, 12, 18, 24, 36]
TYPES = [("lr_sb_best", "State-based (sb)"), ("lr_ns_best", "Non-state (ns)"), ("lr_os_best", "One-sided (os)")]
STATS = [("ap_draws", "Finding the cells with deaths: average precision of the draws", "higher is better; 1 is perfect", True, None),
         ("ap_gate", "Finding the cells with deaths: average precision of the gate", "higher is better; persistence row repeats its draws' AP", True, None),
         ("crps_events", "Error in cells that had deaths: CRPS", "lower is better", False, None),
         ("crps_all", "Error over all cells: CRPS", "lower is better", False, None),
         ("level_top10_ratio", "Size in the 10 largest cells: forecast ÷ recorded", "1 is right; cells chosen by deaths in the 12 months before the origin", None, None),
         ("level_next90_ratio", "Size in the next 90 cells: forecast ÷ recorded", "1 is right", None, None),
         ("world_ratio", "World total: forecast ÷ recorded", "1 is right", None, None),
         ("level_quiet_forecast", "Deaths forecast in quiet cells (no deaths in the 12 months before)", "recorded in brackets", None, "level_quiet_recorded"),
         ("exceed_100_forecast", "Cells forecast above 100 deaths", "expected count; recorded in brackets", None, "exceed_100_recorded")]

def fmt(v):
    if pd.isna(v): return "–"
    a = abs(v)
    if a == 0: return "0"
    if a >= 100: return f"{v:,.0f}"
    if a >= 10: return f"{v:.1f}"
    if a >= 1: return f"{v:.2f}"
    if a >= 0.01: return f"{v:.3f}"
    return f"{v:.1e}"

def table(t, col, higher, rec):
    h = ["<div class='scroll'><table><thead><tr><th>Model</th>" + "".join(f"<th>Step {s}</th>" for s in STEPS) + "</tr></thead><tbody>"]
    for name, d in runs.items():
        if col not in d.columns: continue
        tds = []
        for s in STEPS:
            g = d[(d.target == t) & (d.step == s)]
            x = g[col].dropna()
            if x.empty: tds.append("<td>–</td>"); continue
            extra = f" <span class='rec'>({fmt(g[rec].median())})</span>" if rec else ""
            tds.append(f"<td><b>{fmt(x.median())}</b>{extra}<span class='rng'>{fmt(x.min())} to {fmt(x.max())}</span></td>")
        cls = " class='hl'" if name == "NB, 300 lessons" else ""
        h.append(f"<tr{cls}><th>{name}</th>" + "".join(tds) + "</tr>")
    if higher is not None:
        a, p = runs["NB, 300 lessons"], runs["Persistence"]
        tds = []
        for s in STEPS:
            x = a[(a.target == t) & (a.step == s)].set_index("origin")[col]
            y = p[(p.target == t) & (p.step == s)].set_index("origin")[col if col in p.columns else "ap_draws"].reindex(x.index)
            ok = x.notna() & y.notna()
            w = int(((x > y) if higher else (x < y))[ok].sum())
            tds.append(f"<td>{w} of {int(ok.sum())}</td>")
        h.append("<tr class='wins'><th>Origins where NB 300 beats persistence</th>" + "".join(tds) + "</tr>")
    h.append("</tbody></table></div>")
    return "".join(h)

def img(paths, horizontal, width):
    ims = [Image.open(p).convert("RGB") for p in paths]
    if horizontal:
        W = sum(i.size[0] for i in ims); H = max(i.size[1] for i in ims)
    else:
        W = max(i.size[0] for i in ims); H = sum(i.size[1] for i in ims)
    c = Image.new("RGB", (W, H), "white"); o = 0
    for i in ims:
        c.paste(i, (o, 0) if horizontal else (0, o)); o += i.size[0] if horizontal else i.size[1]
    c.thumbnail((width, 10000))
    b = io.BytesIO(); c.save(b, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()

M = ["copper_kettle", "tidal_lantern", "russet_lynx"]
def p(m, name): return glob.glob(f"{R}/{m}/plots/22*/02_training_dynamics/{name}.png")[0]
loss = [img([p(m, "loss_evolution_log")], False, 700) for m in M]
sb = [img([p(m, "forensic_reg_lr_sb_best")], False, 1500) for m in M]

sections = []
for t, label in TYPES:
    blocks = "".join(f"<h4>{lab}</h4><p class='note'>{note}</p>{table(t, col, hi, rec)}" for col, lab, note, hi, rec in STATS)
    sections.append(f"<section id='{t[3:5]}'><h3>{label}</h3>{blocks}</section>")
open(f"{S}/insights/tables_fragment.html", "w").write("\n".join(sections))
open(f"{S}/insights/img_fragment.txt", "w").write("\n".join(loss + sb))
print("ok", sum(len(x) for x in loss + sb) // 1024, "KB of images")
