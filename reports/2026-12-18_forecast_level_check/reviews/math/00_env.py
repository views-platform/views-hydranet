# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
import numpy, scipy, pandas, torch

print(numpy.__version__, scipy.__version__, pandas.__version__, torch.__version__)
try:
    import mpmath

    print("mpmath", mpmath.__version__)
except Exception as e:
    print("no mpmath", e)
import pandas as pd

P = "/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-13_hydranet_695_rehearsal/leg3/forecasting_datafactory_df.parquet"
df = pd.read_parquet(P)
print(df.shape, df.index.names, list(df.columns)[:40])
print(df[["lr_sb_best", "lr_ns_best", "lr_os_best"]].describe())
d = df.reset_index()
print(d.month_id.min(), d.month_id.max(), d.priogrid_id.nunique())
from datafactory_query import regions

pg = regions.load_region_pgids("land_gaul")
print(type(pg), len(pg))
