"""
Normalization & Scaling pipeline.

Input  : data/processed/featured_selected.csv  (output of feature_selection.py)
Output : data/processed/featured_scaled.csv    -- dataset with scaled numeric features
         data/processed/scaler_info.csv         -- per-feature scale documentation

Design
------
Scaler : RobustScaler  =>  X_scaled = (X - median) / IQR
  - Median/IQR are resistant to outliers (important for GDP and cr distributions).
  - Preferred over StandardScaler when distributions are skewed.

What IS scaled (numeric, non-binary):
  cr_lag1, cr_delta1, income_ord, log_gdp, year_norm

What is NOT scaled:
  region_* dummies   -- already 0/1 binary; scaling changes interpretation
  completion_rate    -- target, never scaled in feature matrix
  ID columns         -- Country Name, Country Code, year
  Flag columns       -- completion_rate_imputed, gdp_imputed

Data-leakage note
-----------------
This script fits the scaler on the FULL dataset for documentation purposes.
In model training, the scaler MUST be fit only on the TRAIN split and
applied to val/test separately (see scaling.py: fit_scaler / apply_scaler).

Run from project root:
  python -m src.features.normalize
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.features.scaling import get_numeric_feature_cols

logger = logging.getLogger(__name__)

_BINARY_PREFIXES = ("region_",)


def _is_binary(series: pd.Series) -> bool:
    vals = series.dropna().unique()
    return set(vals).issubset({0, 1, 0.0, 1.0})


def _build_scaler_info(
    df: pd.DataFrame,
    all_feature_cols: list[str],
    numeric_cols: list[str],
    scaler: RobustScaler,
    df_scaled: pd.DataFrame,
) -> pd.DataFrame:
    """Build per-feature scale documentation table."""
    rows = []
    scaled_set = set(numeric_cols)

    for f in all_feature_cols:
        s = df[f]
        if f in scaled_set:
            idx = numeric_cols.index(f)
            center = float(scaler.center_[idx])
            scale = float(scaler.scale_[idx])
            scale_type = "RobustScaler"
            after_min = float(df_scaled[f].min())
            after_max = float(df_scaled[f].max())
            after_mean = float(df_scaled[f].mean())
            after_std = float(df_scaled[f].std())
        elif _is_binary(s):
            center = scale = float("nan")
            scale_type = "binary_0_1 (no scale)"
            after_min = after_max = after_mean = after_std = float("nan")
        else:
            center = scale = float("nan")
            scale_type = "other_no_scale"
            after_min = after_max = after_mean = after_std = float("nan")

        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))

        rows.append({
            "feature": f,
            "scale_type": scale_type,
            "original_min": round(float(s.min()), 4),
            "original_max": round(float(s.max()), 4),
            "original_mean": round(float(s.mean()), 4),
            "original_median": round(float(s.median()), 4),
            "original_std": round(float(s.std()), 4),
            "original_q1": round(q1, 4),
            "original_q3": round(q3, 4),
            "original_iqr": round(q3 - q1, 4),
            "scaler_center_median": round(center, 4) if not np.isnan(center) else float("nan"),
            "scaler_scale_iqr": round(scale, 4) if not np.isnan(scale) else float("nan"),
            "scaled_min": round(after_min, 4) if not np.isnan(after_min) else float("nan"),
            "scaled_max": round(after_max, 4) if not np.isnan(after_max) else float("nan"),
            "scaled_mean": round(after_mean, 4) if not np.isnan(after_mean) else float("nan"),
            "scaled_std": round(after_std, 4) if not np.isnan(after_std) else float("nan"),
        })

    return pd.DataFrame(rows)


def _print_report(info: pd.DataFrame, numeric_cols: list[str]) -> None:
    sep = "-" * 72
    print("\n" + "=" * 72)
    print("NORMALIZATION & SCALING REPORT")
    print("=" * 72)

    print(f"\n  Scaler         : RobustScaler  (X_scaled = (X - median) / IQR)")
    print(f"  Scaled cols    : {len(numeric_cols)}")
    print(f"  Unscaled cols  : {len(info) - len(numeric_cols)}  (binary dummies)")

    print(f"\n{sep}")
    print(f"  {'Feature':<42} {'Scale Type':<25}")
    print(sep)
    for _, row in info.iterrows():
        print(f"  {row['feature']:<42} {row['scale_type']:<25}")

    print(f"\n{sep}")
    print("SCALE DETAILS (numeric features only)")
    print(sep)
    header = f"  {'Feature':<20} {'Orig range':<22} {'Median':>9} {'IQR':>9} {'Scaled range':<20}"
    print(header)
    print("  " + "-" * 68)
    for _, row in info[info["scale_type"] == "RobustScaler"].iterrows():
        orig_range = f"[{row['original_min']:.3f}, {row['original_max']:.3f}]"
        scaled_range = f"[{row['scaled_min']:.3f}, {row['scaled_max']:.3f}]"
        print(
            f"  {row['feature']:<20} {orig_range:<22}"
            f" {row['scaler_center_median']:>9.4f} {row['scaler_scale_iqr']:>9.4f}"
            f"  {scaled_range:<20}"
        )

    print(f"\n{sep}")
    print("BINARY FEATURES (not scaled - already 0/1):")
    for _, row in info[info["scale_type"].str.startswith("binary")].iterrows():
        print(f"  {row['feature']}")
    print("=" * 72)


def run(
    filepath: str | Path = "data/processed/featured_selected.csv",
    out_scaled_path: str | Path = "data/processed/featured_scaled.csv",
    out_info_path: str | Path = "data/processed/scaler_info.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load featured_selected.csv, scale numeric features, save outputs."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    df = pd.read_csv(filepath)
    logger.info("Loaded: %d rows, %d cols", len(df), df.shape[1])

    # Get all feature cols from the dataset (exclude ID/target/flags/raw categoricals)
    from src.features.selection import FLAG_COLS, ID_COLS, TARGET
    non_feature = set(ID_COLS) | {TARGET} | set(FLAG_COLS) | {"Region", "IncomeGroup"}
    all_feature_cols = [c for c in df.columns if c not in non_feature]

    # Identify which features to scale (numeric, non-binary)
    numeric_cols = [
        c for c in all_feature_cols
        if not any(c.startswith(p) for p in _BINARY_PREFIXES)
        and not _is_binary(df[c])
    ]
    logger.info("Scaling %d numeric cols: %s", len(numeric_cols), numeric_cols)

    # Fit scaler (note: production use should fit on train split only)
    scaler = RobustScaler()
    scaler.fit(df[numeric_cols])

    # Apply scaling
    df_scaled = df.copy()
    df_scaled[numeric_cols] = scaler.transform(df[numeric_cols])

    # Build documentation table
    info = _build_scaler_info(df, all_feature_cols, numeric_cols, scaler, df_scaled)

    _print_report(info, numeric_cols)

    # Save
    Path(out_scaled_path).parent.mkdir(parents=True, exist_ok=True)
    df_scaled.to_csv(out_scaled_path, index=False)
    logger.info("Saved scaled dataset: %s (%d rows, %d cols)", out_scaled_path, len(df_scaled), df_scaled.shape[1])

    info.to_csv(out_info_path, index=False)
    logger.info("Saved scaler info: %s", out_info_path)

    return df_scaled, info


if __name__ == "__main__":
    run()
