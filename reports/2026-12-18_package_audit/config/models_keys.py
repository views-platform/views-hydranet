# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
# Parse each HydraNet model's config_hyperparameters.py with ast (no import, no bytecode) and
# tabulate the literal keys and values written.
import ast, sys, pathlib, json, collections

root = pathlib.Path("/home/simon/Documents/scripts/views_platform/views-models/models")
fields = set(json.load(open("fields.json")))
models = []
for m in sorted(root.iterdir()):
    main = m / "main.py"
    if not main.exists():
        continue
    t = main.read_text()
    if "views_hydranet" not in t and "HydranetManager" not in t:
        continue
    models.append(m)
vals = collections.defaultdict(dict)


def collect(tree):
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Dict):
            for k, v in zip(n.keys, n.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    try:
                        out[k.value] = ast.literal_eval(v)
                    except Exception:
                        out[k.value] = "<expr> " + ast.unparse(v)[:60]
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript):
            s = n.targets[0]
            if isinstance(s.slice, ast.Constant) and isinstance(s.slice.value, str):
                try:
                    out[s.slice.value] = ast.literal_eval(n.value)
                except Exception:
                    out[s.slice.value] = "<expr> " + ast.unparse(n.value)[:60]
    return out


for m in models:
    for f in (
        "config_hyperparameters.py",
        "config_meta.py",
        "config_deployment.py",
        "config_partitions.py",
    ):
        p = m / "configs" / f
        if p.exists():
            for k, v in collect(ast.parse(p.read_text())).items():
                vals[k][m.name] = (f, v)
print(len(models), "models")
keys = sys.argv[1:]
if not keys:
    for k in sorted(vals):
        vs = collections.Counter(repr(v[1])[:50] for v in vals[k].values())
        tag = "" if k in fields else "  [NOT A FIELD]"
        print(
            f"{k:34s} n={len(vals[k]):2d}{tag}  {dict(vs.most_common(4)) if len(repr(dict(vs))) < 400 else str(dict(vs.most_common(3)))[:300]}"
        )
    print("--- fields never written by any model:")
    print(sorted(f for f in fields if f not in vals))
else:
    for k in keys:
        print(k, {m: v[1] for m, v in vals[k].items()})
