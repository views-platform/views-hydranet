# ruff: noqa
"""Do the model configs of views-models still build? Read only. Prints one line per config: the
set of validation messages (shortened). Run under the old code and the new code and compare."""

import importlib.util, sys, json, logging
from pathlib import Path

logging.disable(logging.CRITICAL)
from views_hydranet.utils.config_initializer import HydraNetConfig

root = Path("/home/simon/Documents/scripts/views_platform/views-models/models")
out = {}
for d in sorted(root.iterdir()):
    f = d / "configs" / "config_hyperparameters.py"
    if not f.exists() or "'body'" not in f.read_text() and '"body"' not in f.read_text():
        continue
    cfg = {}
    for name, fn in (
        ("config_meta", "get_meta_config"),
        ("config_hyperparameters", "get_hp_config"),
    ):
        p = d / "configs" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"{d.name}_{name}", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cfg.update(getattr(mod, fn)())
    cfg.setdefault("run_type", "calibration")
    try:
        HydraNetConfig(**cfg)
        out[d.name] = "builds"
    except Exception as e:
        msgs = (
            sorted({(str(err.get("loc")), str(err.get("msg"))[:110]) for err in e.errors()})
            if hasattr(e, "errors")
            else [("", str(e)[:200])]
        )
        out[d.name] = msgs
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(len(out), "configs;", sum(v == "builds" for v in out.values()), "build")
