# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import ast, re, sys, pathlib, json

src = pathlib.Path(sys.argv[1])
cfg = src / "views_hydranet/utils/config_initializer.py"
tree = ast.parse(cfg.read_text())
cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HydraNetConfig"][0]
fields = []
for n in cls.body:
    if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
        default = "REQUIRED"
        v = n.value
        if v is None:
            default = "(none)"
        elif isinstance(v, ast.Call) and getattr(v.func, "id", "") == "Field":
            if v.args:
                a = v.args[0]
                default = (
                    "REQUIRED"
                    if isinstance(a, ast.Constant) and a.value is Ellipsis
                    else ast.unparse(a)
                )
            for k in v.keywords:
                if k.arg == "default":
                    default = ast.unparse(k.value)
                if k.arg == "default_factory":
                    default = ast.unparse(k.value) + "()"
        else:
            default = ast.unparse(v)
        fields.append((n.target.id, n.lineno, default))
print(len(fields), "fields", file=sys.stderr)
files = [p for p in (src / "views_hydranet").rglob("*.py")]
out = {}
for name, lineno, default in fields:
    pat = re.compile(
        r"""(["'])%s\1|\.%s\b|\b%s\s*=""" % (re.escape(name), re.escape(name), re.escape(name))
    )
    hits = []
    for p in files:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if p == cfg and cls.lineno <= i <= cls.end_lineno:
                continue
            if pat.search(line):
                s = line.strip()
                hits.append((str(p.relative_to(src)), i, s[:150]))
    out[name] = dict(line=lineno, default=default, hits=hits)
json.dump(out, open(sys.argv[2], "w"), indent=1)
for name, d in out.items():
    code = [h for h in d["hits"] if not h[2].startswith("#")]
    print(
        f"{name:34s} L{d['line']:<5d} default={d['default'][:30]:30s} hits={len(d['hits']):3d} noncomment={len(code):3d} files={sorted(set(h[0].split('/')[-1] for h in code))}"
    )
