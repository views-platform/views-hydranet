"""
Declarative and Stateful Feature Scaling for HydraNet.
"""

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, Union

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from views_hydranet.utils.volume_handler import VolumeHandler

from views_hydranet.utils.config_initializer import TRANSFORMS
from views_hydranet.utils.volume_handler import BINARY_PREFIX, PRED_PREFIX

logger = logging.getLogger(__name__)


class FeatureScaler:
    """
    A one-shot stateful gateway for DataFrame feature transformations.

    Matches the pipeline configuration 1-to-1: consumes the 'transformations' dict.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize with the explicit 'transformations' dictionary.
        """
        self._transform_config = config.get("transformations", {})
        self._features = config.get("features", [])
        self._is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fits the scaler (locks state) and applies transformations.
        """
        if self._is_fitted:
            err_msg = "FeatureScaler is a one-shot gate and is already fitted."

            logger.error(err_msg)

            raise RuntimeError(err_msg)

        df_out = df.copy()

        # Guard: reject NaN or Inf in any configured feature column BEFORE transforms.
        # log1p(NaN)=NaN, asinh(Inf)=Inf — poison propagates silently into loss → NaN weights.
        for col in self.configured_columns:
            if col in df_out.columns:
                col_series = df_out[col]
                if col_series.isnull().any():
                    nan_count = col_series.isnull().sum()
                    err_msg = (
                        f"[CRITICAL DATA ERROR] FeatureScaler: NaN values detected!\n"
                        f"Feature '{col}' contains {nan_count} NaN value(s).\n"
                        f"NaN poison will propagate through transforms into training loss, "
                        f"causing NaN weights and model collapse. Clean the data before scaling."
                    )
                    logger.error(err_msg)
                    raise ValueError(err_msg)

                if np.isinf(col_series.values).any():
                    inf_count = np.isinf(col_series.values).sum()
                    err_msg = (
                        f"[CRITICAL DATA ERROR] FeatureScaler: Inf values detected!\n"
                        f"Feature '{col}' contains {inf_count} Inf value(s).\n"
                        "Inf poison will propagate through transforms into training loss, "
                        "causing invalid gradients and model collapse. "
                        "Clean the data before scaling."
                    )
                    logger.error(err_msg)
                    raise ValueError(err_msg)

        # Guard: every configured feature must appear in the transformations dict.
        # Catches bypass of HydraNetConfig validation (direct instantiation, inference, tests).
        if self._features:
            unmapped = [
                f
                for f in self._features
                if f in df_out.columns and f not in self.configured_columns
            ]
            if unmapped:
                err_msg = (
                    f"[CRITICAL DATA ERROR] FeatureScaler: Unmapped feature column(s) detected!\n"
                    "The following features are present in the DataFrame but absent "
                    "from the 'transformations' dict:\n"
                    f"  {unmapped}\n"
                    "Raw values would pass through untransformed, causing gradient explosion "
                    "in training.\n"
                    "Add these columns to the 'transformations' config dict to resolve."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)

        total_scaled = sum(len(cols) for cols in self._transform_config.values())
        logger.info(
            f"💫 FeatureScaler: Entering Semantic Space ({total_scaled} features to transform)"
        )

        for method, columns in self._transform_config.items():
            if not columns or method not in TRANSFORMS:
                continue

            forward_func, _ = TRANSFORMS[method]
            logger.info(f"  → Applying [{method:.10}] to {len(columns)} features")

            for col in columns:
                if col not in df_out.columns:
                    err_msg = (
                        f"[CRITICAL DATA ERROR] FeatureScaler Fit Failure!\n"
                        f"Requested feature '{col}' missing from Raw DataFrame."
                    )

                    logger.error(err_msg)

                    raise ValueError(err_msg)

                df_out[col] = forward_func(df_out[col])

        self._is_fitted = True
        self._log_data_state(df_out, space="SEMANTIC")

        return df_out

    def _log_data_state(self, df: pd.DataFrame, space: str = "SEMANTIC") -> None:
        """Internal: Generates a beautiful diagnostic report."""
        stats = []

        method_lookup = {}
        for method, cols in self._transform_config.items():
            for col in cols:
                method_lookup[col] = method

        for col in self.configured_columns:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                c_min, c_max = df[col].min(), df[col].max()
                method = method_lookup.get(col, "unknown")
                stats.append(
                    f"  [{method:^10}] {col:.<30} min: {c_min:>10.4f} | max: {c_max:>10.4f}"
                )

        report = "\n\n" + "➡️" + "=" * 78 + "\n"
        report += f"  FEATURE SCALER: {space} SPACE REPORT\n"
        report += "  " + "-" * 76 + "\n"
        if stats:
            report += "\n".join(stats)
        else:
            report += "  (No transformed features found)"
        report += "\n" + "➡️" + "=" * 78 + "\n"
        logger.info(report)

    @property
    def configured_columns(self) -> List[str]:
        """Returns a flat list of all columns configured for scaling."""
        all_cols = []
        for cols in self._transform_config.values():
            all_cols.extend(cols)
        return all_cols

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Reverses the transformations to restore the Raw count space.
        """
        if not self._is_fitted:
            err_msg = "FeatureScaler Contract Violation: Must be FITTED before inverse pass."

            logger.error(err_msg)

            raise RuntimeError(err_msg)

        df_out = df.copy()
        logger.info(
            "🔙 FeatureScaler: Returning to Raw Space "
            f"({len(self.configured_columns)} features to invert)"
        )

        for method, columns in self._transform_config.items():
            if not columns:
                continue

            _, inverse_func = TRANSFORMS[method]
            logger.info(f"  ← Reversing [{method:.<10}]")

            for col in columns:
                if col not in df_out.columns:
                    continue

                df_out[col] = inverse_func(df_out[col])

        self._log_data_state(df_out, space="RAW")
        return df_out

    def to_own_units(self, column: str, values: np.ndarray) -> np.ndarray:
        """
        Brings values of ONE named column from the scaled space back to the column's own units.

        The same inverse that `inverse_transform_volume` applies to that column's channel, for a
        caller that holds a few values and not a volume (ADR-082: the largest training value).
        The number type of `values` is kept.
        """
        if not self._is_fitted:
            err_msg = "FeatureScaler Contract Violation: Must be FITTED before inverse pass."

            logger.error(err_msg)

            raise RuntimeError(err_msg)

        # The last transform that lists the column, as `inverse_transform_volume` reads it.
        methods = [m for m, columns in self._transform_config.items() if column in columns]
        if methods:
            _, inverse_func = TRANSFORMS[methods[-1]]
            return inverse_func(np.asarray(values))

        err_msg = (
            f"FeatureScaler: column {column!r} has no transform configured "
            f"({self._transform_config}), so its values cannot be brought back to its own units."
        )

        logger.error(err_msg)

        raise ValueError(err_msg)

    def inverse_transform_volume(self, vh: "VolumeHandler") -> "VolumeHandler":
        """
        Directly inverts a VolumeHandler's internal data array.
        Essential for accurate Arithmetic Mean collapse (ADR 021).
        """
        if not self._is_fitted:
            err_msg = "FeatureScaler Contract Violation: Must be FITTED before inverse pass."

            logger.error(err_msg)

            raise RuntimeError(err_msg)

        from views_hydranet.utils.volume_handler import VolumeHandler

        logger.info(f"🔙 FeatureScaler: Inverting Volume {vh.shape} to Raw Space")

        # 1. Align internal lookup
        method_lookup = {}
        for method, cols in self._transform_config.items():
            for col in cols:
                method_lookup[col] = method

        # 2. Vectorized Math on underlying array
        import torch

        work_data = vh.data.detach().cpu().numpy() if torch.is_tensor(vh.data) else vh.data.copy()

        c_idx = vh.get_axis_idx("C")

        for i, channel_name in enumerate(vh.channel_map):
            # ADR 032: Handle both actuals (lr_sb) and predictions (pred_lr_sb)
            # 1. Identify intent (Linear vs Binary)
            if channel_name.startswith(BINARY_PREFIX):
                # Binary/Probability heads are never inverse-transformed
                continue

            # 2. Extract base target name by stripping standard prefixes
            # Example: pred_lr_sb_best -> lr_sb_best
            # Example: lr_sb_best -> lr_sb_best
            base_name = channel_name.removeprefix(PRED_PREFIX)

            method = method_lookup.get(base_name)
            if method and method in TRANSFORMS:
                _, inverse_func = TRANSFORMS[method]
                logger.debug(f"  ← Volume Channel {i} ({channel_name}): Inverting via {method}")

                # Slicing the 5D/4D volume on the channel axis
                slc: List[Union[slice, int]] = [slice(None)] * work_data.ndim
                slc[c_idx] = i
                work_data[tuple(slc)] = inverse_func(work_data[tuple(slc)])

        result = VolumeHandler(
            data=work_data,
            axes=vh.axes,
            channel_map=vh.channel_map,
            time_col=vh.time_col,
            id_col=vh.id_col,
            spatial_cols=vh.spatial_cols,
            identity_cols=vh.identity_cols,
            feature_cols=vh.feature_cols,
            spatial_offset=vh.spatial_offset,
            static_cols=vh.static_cols,
            target_cols=vh.target_cols,
            model_input_cols=vh.model_input_cols,
        )
        result._metadata = replace(result._metadata, spatial_convention=vh.spatial_convention)
        return result
