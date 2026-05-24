"""
Feature selection tiện ích.

Định nghĩa tập cột chuẩn cho modeling:
  * ID_COLS    — nhận dạng, không dùng làm feature
  * TARGET     — biến mục tiêu
  * FLAG_COLS  — cờ imputation (thông tin meta, không dùng làm feature)
  * RAW_COLS   — cột gốc đã được thay thế bởi encoded/transformed version

get_feature_cols() trả về danh sách cột feature sẵn sàng cho model.
drop_nan_rows()    loại bỏ hàng có NaN trong feature_cols (từ lag/rolling).
"""

from __future__ import annotations

import pandas as pd

TARGET = "completion_rate"

ID_COLS = ["Country Name", "Country Code", "year"]

FLAG_COLS = ["completion_rate_imputed", "gdp_imputed"]

# Cột gốc đã được encode/transform — không dùng trực tiếp làm feature
RAW_COLS = ["Region", "IncomeGroup", "gdp"]


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Trả về danh sách cột feature (loại trừ id, target, flag, raw categorical/gdp).

    Bao gồm: log_gdp, lag/rolling/delta, year_norm, income_ord, region_* dummies.
    """
    exclude = set(ID_COLS) | {TARGET} | set(FLAG_COLS) | set(RAW_COLS)
    return [c for c in df.columns if c not in exclude]


def drop_nan_rows(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Loại bỏ hàng có NaN trong bất kỳ feature column nào.

    Dùng sau build_features() để dọn NaN từ lag/rolling trước khi train.
    Nếu feature_cols=None, dùng get_feature_cols(df).
    """
    cols = feature_cols if feature_cols is not None else get_feature_cols(df)
    before = len(df)
    df = df.dropna(subset=cols).reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        import logging
        logging.getLogger(__name__).info(
            "drop_nan_rows: dropped %d rows (%.1f%%) with NaN in feature cols",
            dropped, dropped / before * 100,
        )
    return df


def split_X_y(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Tách feature matrix X và target y từ df.

    Returns
    -------
    X : pd.DataFrame với feature_cols
    y : pd.Series với TARGET
    """
    cols = feature_cols if feature_cols is not None else get_feature_cols(df)
    return df[cols].copy(), df[TARGET].copy()
