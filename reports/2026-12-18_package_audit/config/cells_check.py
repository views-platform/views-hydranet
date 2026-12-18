# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
# What happens to a cell that is absent from one month of the input file?
import numpy as np, pandas as pd, warnings, logging

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
from views_hydranet.utils.data_fetcher import DataFetcher
from views_hydranet.utils.data_sniffer import DataSniffer
from views_hydranet.utils.feature_scaler import FeatureScaler
from views_hydranet.utils.volume_handler import VolumeHandler
from views_hydranet.utils.prediction_frame_assembler import PredictionFrameAssembler

cfg = dict(
    height=1,
    width=4,
    time_col="month_id",
    id_col="priogrid_id",
    spatial_cols=["row", "col"],
    row_offset=1,
    col_offset=1,
    identity_cols=["month_id", "priogrid_id", "row", "col"],
    index_names=["month_id", "priogrid_id"],
    features=["lr_sb_best"],
    regression_targets=["lr_sb_best"],
    classification_targets=[],
    transformations={"log1p": ["lr_sb_best"]},
    derivations={},
)
rows = [(m, c, 1, c, 50.0) for m in (500, 501, 502) for c in (1, 2, 3, 4)]
rows = [r for r in rows if not (r[0] == 502 and r[1] == 4)]  # cell 4 absent from the LAST month
rows = [r for r in rows if not (r[0] == 501 and r[1] == 2)]  # cell 2 absent from a middle month
rows.append((502, 0, 1, 3, 77.0))
rows = [r for r in rows if not (r[0] == 502 and r[1] == 3)]  # cell 3's id is 0 in the last month
df = pd.DataFrame(rows, columns=["month_id", "priogrid_id", "row", "col", "lr_sb_best"]).set_index(
    ["month_id", "priogrid_id"]
)
print("rows in file:", len(df))
d = DataFetcher.standardize_raw_df(df, cfg)
print("rows after standardize_raw_df:", len(d), "(no log line, no error)")
DataSniffer(dict(cfg)).sniff_ingestion(d)
print("DataSniffer.sniff_ingestion: passed")
d = FeatureScaler(cfg).fit_transform(d)
vh = VolumeHandler.from_df(d, cfg)
DataSniffer(dict(cfg, row_offset=1, col_offset=1)).sniff_forecast_alignment(
    d, vh, is_forecast=False
)
print("sniff_forecast_alignment: passed")
print("month_ids():", vh.month_ids().tolist())
f = vh.channel_map.index("lr_sb_best")
i = vh.channel_map.index("priogrid_id")
print("volume lr_sb_best in counts, month x cell:\n", np.expm1(vh.data[:, 0, :, f]).round(1))
print("volume id channel, month x cell:\n", vh.data[:, 0, :, i])
fut = vh.extrapolate_time(3)
pred = fut.wrap_predictions(
    np.ones((3, 1, 4, 1, 2), dtype=np.float32), target_names=["lr_sb_best"]
)
pf = PredictionFrameAssembler().assemble_evaluation(
    signal=pred, history=fut, start_idx=0, all_targets=["lr_sb_best"]
)["lr_sb_best"]
import collections

print(
    "forecast rows per month:",
    dict(collections.Counter(np.asarray(pf.index.time).tolist())),
    "cells emitted:",
    sorted(set(np.asarray(pf.index.unit).tolist())),
    "of 4",
)
