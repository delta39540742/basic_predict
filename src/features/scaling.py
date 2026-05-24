"""
Scaling tiện ích cho feature matrix.

Thiết kế
--------
- Scaler phải được FIT trên tập train, TRANSFORM trên val/test (tránh data leakage).
- Module này cung cấp:
    * get_numeric_feature_cols() — danh sách cột cần scale
    * fit_scaler() / apply_scaler() — wrapper tiện dụng
- Các model tree-based (Random Forest, XGBoost) không cần scale;
  linear/SVM/KNN cần StandardScaler hoặc RobustScaler.
"""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

# Cột nhận dạng và target — không bao giờ scale
_EXCLUDE = {
    "Country Name", "Country Code", "year",
    "completion_rate",           # target
    "completion_rate_imputed",   # flag
    "gdp_imputed",               # flag
    "Region", "IncomeGroup",     # raw categorical (đã encode sang region_*/income_ord)
}


def get_numeric_feature_cols(df: pd.DataFrame) -> list[str]:
    """Trả về danh sách cột số có thể scale (loại trừ id, target, flag, raw categorical).

    Bao gồm: gdp, log_gdp, lag/rolling/delta features, year_norm, income_ord, v.v.
    Không bao gồm: region_* dummies (đã là 0/1, không cần scale).
    """
    exclude = set(_EXCLUDE)
    # region dummies không cần scale
    region_dummies = {c for c in df.columns if c.startswith("region_")}
    exclude |= region_dummies

    return [
        c for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]


def fit_scaler(
    df_train: pd.DataFrame,
    feature_cols: list[str],
    method: str = "robust",
) -> RobustScaler | StandardScaler:
    """Fit scaler trên tập train.

    Parameters
    ----------
    method : ``"robust"`` (default, ít bị ảnh hưởng bởi outlier)
             hoặc ``"standard"`` (zero-mean, unit-variance).
    """
    scaler = RobustScaler() if method == "robust" else StandardScaler()
    scaler.fit(df_train[feature_cols])
    return scaler


def apply_scaler(
    df: pd.DataFrame,
    scaler: RobustScaler | StandardScaler,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Transform ``feature_cols`` trong df bằng scaler đã fit.

    Trả về df mới với các cột đã được scale (in-place copy).
    """
    df = df.copy()
    df[feature_cols] = scaler.transform(df[feature_cols])
    return df
