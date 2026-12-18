# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import re, sys, pathlib, json

src = pathlib.Path(sys.argv[1])
fields = set(json.load(open("fields.json")))
pat = re.compile(
    r"""\b(?:self\.)?_?(?:config|configs|cfg|_cfg|arch_config|hp|config_snapshot)\s*(?:\.get\(\s*|\[\s*)(["'])([A-Za-z_0-9]+)\1(\s*,\s*([^)\n]+))?"""
)
res = {}
for p in (src / "views_hydranet").rglob("*.py"):
    for i, l in enumerate(p.read_text().splitlines(), 1):
        for m in pat.finditer(l):
            res.setdefault(m.group(2), []).append(
                (str(p.relative_to(src / "views_hydranet")), i, l.strip()[:140])
            )
print("=== keys read but NOT declared fields ===")
for k in sorted(res):
    if k not in fields:
        print(k)
        for h in res[k]:
            print("    ", *h)
print("=== .get with default, for declared fields ===")
for k in sorted(res):
    if k in fields:
        for h in res[k]:
            if ".get(" in h[2] and re.search(r'get\(\s*["\']%s["\']\s*,' % k, h[2]):
                print(k, "|", *h)
