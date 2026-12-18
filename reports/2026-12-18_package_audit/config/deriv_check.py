# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
# Same call order as HydranetManager._run_data_pipeline (hydranet_manager.py:195-235):
# standardize_raw_df (apply_blueprint on RAW counts) -> FeatureScaler.fit_transform -> VolumeHandler.from_df
import numpy as np, pandas as pd, warnings, logging

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
from views_hydranet.utils.data_fetcher import DataFetcher
from views_hydranet.utils.feature_scaler import FeatureScaler
from views_hydranet.utils.volume_handler import VolumeHandler
from views_hydranet.utils.body_supervision import event_threshold_from_config
import views_hydranet

print(views_hydranet.__file__)
for thr in (0, 25):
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
        classification_targets=["by_sb_best"],
        transformations={"log1p": ["lr_sb_best"]},
        derivations={"binary": [{"from": "lr_sb_best", "to": "by_sb_best", "threshold": thr}]},
    )
    df = pd.DataFrame(
        {
            "month_id": [500] * 4,
            "priogrid_id": [1, 2, 3, 4],
            "row": [1] * 4,
            "col": [1, 2, 3, 4],
            "lr_sb_best": [0.0, 3.0, 30.0, 3000.0],
        }
    ).set_index(["month_id", "priogrid_id"])
    d = DataFetcher.standardize_raw_df(df, cfg)
    raw_path = d["by_sb_best"].to_numpy()  # what prepare_actuals_df gives the evaluation
    d = FeatureScaler(cfg).fit_transform(d)
    vh = VolumeHandler.from_df(d, cfg)
    vol_path = vh.data[0, 0, :, vh.channel_map.index("by_sb_best")]  # what the gate is trained on
    print(
        f"threshold={thr}: deaths=[0,3,30,3000]  raw-count path by_sb_best={raw_path.tolist()}  "
        f"volume (training) path by_sb_best={vol_path.tolist()}  supervision-window threshold used on log1p values={event_threshold_from_config(cfg)}"
    )
