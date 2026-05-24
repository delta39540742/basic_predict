"""
Feature Engineering pipeline cho panel time-series.

Input  : data/processed/merged_clean.csv (output của preprocess_merged())
Output : data/processed/featured.csv

Features được tạo thêm
----------------------
Temporal   : year_norm                            — năm chuẩn hoá về [0, 1]
Lag        : cr_lag1, cr_lag2                     — completion_rate trễ 1-2 năm
             log_gdp_lag1                         — log_gdp trễ 1 năm
Rolling    : cr_ma3, cr_ma5                       — trung bình trượt 3/5 năm
Delta      : cr_delta1                            — biến động YoY của CR
             gdp_growth_rate                      — tốc độ tăng trưởng GDP YoY
Encoding   : income_ord (0–3)                     — IncomeGroup ordinal
             region_* (one-hot)                   — Region dummies

Lưu ý về NaN
------------
Lag và rolling tạo NaN cho những năm đầu của mỗi quốc gia.
  cr_lag1   → 1 hàng NaN/quốc gia
  cr_lag2   → 2 hàng NaN/quốc gia
  cr_ma5    → 5 hàng NaN/quốc gia (min_periods=5)
Cần drop những hàng này trước khi train (xem src/features/selection.py).

Chạy từ project root:
  python -m src.features.engineering
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.features.encoding import encode_income_group, encode_region

logger = logging.getLogger(__name__)

YEAR_MIN = 1990
YEAR_MAX = 2023


# ── Helpers ──────────────────────────────────────────────────────────────────

def _add_lag_features(df: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    """Thêm lag của completion_rate và log_gdp per-country."""
    df = df.copy()
    cr = df.groupby("Country Code")["completion_rate"]
    for lag in lags:
        df[f"cr_lag{lag}"] = cr.shift(lag)
    df["log_gdp_lag1"] = df.groupby("Country Code")["log_gdp"].shift(1)
    return df


def _add_rolling_features(df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """Thêm rolling mean của completion_rate per-country.

    Dùng shift(1) trước khi rolling để tránh data leakage:
    cr_ma{w} của năm t chỉ dùng thông tin từ t-1 trở về trước.
    """
    df = df.copy()
    for w in windows:
        df[f"cr_ma{w}"] = (
            df.groupby("Country Code")["completion_rate"]
            .transform(lambda s, _w=w: s.shift(1).rolling(_w, min_periods=_w).mean())
        )
    return df


def _add_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm biến dong YoY cho completion_rate va toc do tang GDP.

    cr_delta1 = cr_lag1 - cr_lag2  (momentum: change from t-2 to t-1).
    Dung shift(1) va shift(2) nen hoan toan biet tai thoi diem du doan nam t.
    Tranh dung completion_rate(t) vi do chinh la target can du doan (leakage).
    """
    df = df.copy()
    # Momentum: fully lagged delta, no leakage
    df["cr_delta1"] = (
        df.groupby("Country Code")["completion_rate"].shift(1)
        - df.groupby("Country Code")["completion_rate"].shift(2)
    )

    prev_gdp = df.groupby("Country Code")["gdp"].shift(1)
    # Tranh chia cho 0 hoac gia tri rat nho
    df["gdp_growth_rate"] = (df["gdp"] - prev_gdp) / prev_gdp.abs().replace(0, float("nan"))
    return df


def _add_temporal_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hoá year về [0, 1] dựa trên khoảng 1990–2023."""
    df = df.copy()
    df["year_norm"] = (df["year"] - YEAR_MIN) / (YEAR_MAX - YEAR_MIN)
    return df


# ── Public API ────────────────────────────────────────────────────────────────

def build_features(
    df: pd.DataFrame,
    *,
    lag_years: list[int] | None = None,
    rolling_windows: list[int] | None = None,
) -> pd.DataFrame:
    """
    Toàn bộ feature engineering pipeline.

    Parameters
    ----------
    df              : DataFrame từ merged_clean.csv
    lag_years       : các bước trễ cho CR và log_gdp (default [1, 2])
    rolling_windows : cửa sổ rolling mean (default [3, 5])

    Returns
    -------
    pd.DataFrame chứa tất cả cột gốc + các feature được tạo mới.
    Sắp xếp theo (Country Code, year).
    """
    if lag_years is None:
        lag_years = [1, 2]
    if rolling_windows is None:
        rolling_windows = [3, 5]

    df = df.sort_values(["Country Code", "year"]).reset_index(drop=True)

    df = _add_lag_features(df, lag_years)
    df = _add_rolling_features(df, rolling_windows)
    df = _add_delta_features(df)
    df = _add_temporal_feature(df)
    df = encode_income_group(df)
    df = encode_region(df)

    return df


def run(
    filepath: str | Path = "data/processed/merged_clean.csv",
    out_path: str | Path = "data/processed/featured.csv",
) -> pd.DataFrame:
    """Load cleaned data, build features, save to out_path."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    df = pd.read_csv(filepath)
    logger.info("Loaded: %d rows, %d countries", len(df), df["Country Code"].nunique())

    df_feat = build_features(df)
    new_cols = df_feat.shape[1] - df.shape[1]

    # NaN ở các feature lag/rolling (expected)
    nan_counts = {
        col: int(df_feat[col].isna().sum())
        for col in ["cr_lag1", "cr_lag2", "cr_ma3", "cr_ma5"]
        if col in df_feat.columns
    }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df_feat.to_csv(out_path, index=False)
    logger.info("Saved: %s (%d rows, %d cols)", out_path, len(df_feat), df_feat.shape[1])

    sep = "-" * 55
    print(f"\n{sep}")
    print("FEATURE ENGINEERING SUMMARY")
    print(sep)
    print(f"  Rows                 : {len(df_feat):,}")
    print(f"  Countries            : {df_feat['Country Code'].nunique()}")
    print(f"  Total columns        : {df_feat.shape[1]}")
    print(f"  New features added   : {new_cols}")
    print(sep)
    print("  NaN counts (lag/rolling — expected):")
    for col, n in nan_counts.items():
        print(f"    {col:<12} : {n}")
    print(sep)
    print(f"  Output -> {out_path}")
    print(sep)

    return df_feat


if __name__ == "__main__":
    run()
