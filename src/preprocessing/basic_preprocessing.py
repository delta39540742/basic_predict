"""
Tiền xử lý 2 bộ dataset World Bank và merge kết quả.

Dataset 1: Primary completion rate, female (SE.PRM.CMPT.FE.ZS)
Dataset 2: GDP, current US$ (NY.GDP.MKTP.CD)

Pipeline:
  1. Load raw CSV (wide format, skiprows=4)
  2. Chuyển wide → long (một hàng/quốc gia-năm)
  3. Lọc bỏ các aggregate region của WB (chỉ giữ quốc gia thực)
  4. Lọc khoảng năm 1990–2023
  5. Kiểm tra duplicate
  6. Ghi file interim
  7. Merge hai dataset theo (Country Code, year), gắn Region/IncomeGroup
  8. Ghi file processed

Chạy từ project root:
  python -m src.preprocessing.basic_preprocessing
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.preprocessing.transformation import load_raw, wide_to_long
from src.preprocessing.clean_data import check_duplicates, deduplicate

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Đường dẫn mặc định (relative to project root) ───────────────────────────
_EDU_CSV = Path(
    "data/raw/API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749/"
    "API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv"
)
_GDP_CSV = Path(
    "data/raw/API_NY.GDP.MKTP.CD_DS2_en_csv_v2_126992/"
    "API_NY.GDP.MKTP.CD_DS2_en_csv_v2_126992.csv"
)
_EDU_META = Path(
    "data/raw/API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749/"
    "Metadata_Country_API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv"
)

YEAR_MIN = 1990
YEAR_MAX = 2023


# ── Helpers ──────────────────────────────────────────────────────────────────

def _true_country_codes(meta_path: Path) -> set[str]:
    """Trả về Country Code của các quốc gia thực (loại bỏ aggregate WB)."""
    meta = pd.read_csv(meta_path)
    return set(
        meta.loc[
            meta["Region"].notna() & (meta["Region"].str.strip() != ""),
            "Country Code",
        ]
    )


# ── Bước 1 & 2: Tiền xử lý từng dataset ────────────────────────────────────

def preprocess_completion_rate(
    filepath: Path = _EDU_CSV,
    meta_path: Path = _EDU_META,
    year_min: int = YEAR_MIN,
    year_max: int = YEAR_MAX,
) -> pd.DataFrame:
    """
    Load và chuẩn hóa dataset tỉ lệ hoàn thành tiểu học (nữ).

    Returns
    -------
    pd.DataFrame
        Long-format, columns: Country Name, Country Code, year, completion_rate
    """
    logger.info("── Preprocessing: completion rate ──────────────────────")

    raw = load_raw(filepath)
    logger.info("  Raw: %d rows × %d cols", *raw.shape)

    # Wide → long
    df = wide_to_long(raw, value_name="completion_rate")
    logger.info("  After wide→long: %d rows", len(df))

    # Lọc quốc gia thực
    true_codes = _true_country_codes(meta_path)
    df = df[df["Country Code"].isin(true_codes)].copy()
    logger.info(
        "  After removing WB aggregates: %d countries, %d rows",
        df["Country Code"].nunique(), len(df),
    )

    # Lọc năm
    df = df[(df["year"] >= year_min) & (df["year"] <= year_max)].copy()
    logger.info("  After year filter %d–%d: %d rows", year_min, year_max, len(df))

    # Kiểm tra và xóa duplicate
    dup = check_duplicates(df)
    if dup["duplicate_rows"] > 0:
        df = deduplicate(df)

    missing_pct = df["completion_rate"].isna().mean() * 100
    logger.info("  completion_rate missing: %.1f%%", missing_pct)

    df = (
        df[["Country Name", "Country Code", "year", "completion_rate"]]
        .reset_index(drop=True)
    )
    logger.info("  Final rows: %d", len(df))
    return df


def preprocess_gdp(
    filepath: Path = _GDP_CSV,
    meta_path: Path = _EDU_META,
    year_min: int = YEAR_MIN,
    year_max: int = YEAR_MAX,
) -> pd.DataFrame:
    """
    Load và chuẩn hóa dataset GDP (current US$).

    Returns
    -------
    pd.DataFrame
        Long-format, columns: Country Name, Country Code, year, gdp
    """
    logger.info("── Preprocessing: GDP ──────────────────────────────────")

    raw = load_raw(filepath)
    logger.info("  Raw: %d rows × %d cols", *raw.shape)

    # Wide → long
    df = wide_to_long(raw, value_name="gdp")
    logger.info("  After wide→long: %d rows", len(df))

    # Lọc quốc gia thực (dùng metadata của education dataset)
    true_codes = _true_country_codes(meta_path)
    df = df[df["Country Code"].isin(true_codes)].copy()
    logger.info(
        "  After removing WB aggregates: %d countries, %d rows",
        df["Country Code"].nunique(), len(df),
    )

    # Lọc năm
    df = df[(df["year"] >= year_min) & (df["year"] <= year_max)].copy()
    logger.info("  After year filter %d–%d: %d rows", year_min, year_max, len(df))

    # Kiểm tra và xóa duplicate
    dup = check_duplicates(df)
    if dup["duplicate_rows"] > 0:
        df = deduplicate(df)

    missing_pct = df["gdp"].isna().mean() * 100
    logger.info("  gdp missing: %.1f%%", missing_pct)

    df = (
        df[["Country Name", "Country Code", "year", "gdp"]]
        .reset_index(drop=True)
    )
    logger.info("  Final rows: %d", len(df))
    return df


# ── Bước 3: Merge ────────────────────────────────────────────────────────────

def merge_datasets(
    df_cr: pd.DataFrame,
    df_gdp: pd.DataFrame,
    meta_path: Path = _EDU_META,
) -> pd.DataFrame:
    """
    Merge completion rate và GDP theo (Country Code, year).

    Chiến lược: left join từ completion rate sang GDP.
    Gắn thêm Region, IncomeGroup từ metadata.

    Returns
    -------
    pd.DataFrame
        Columns: Country Name, Country Code, year,
                 completion_rate, gdp, Region, IncomeGroup
    """
    logger.info("── Merging datasets ────────────────────────────────────")

    df = df_cr.merge(
        df_gdp[["Country Code", "year", "gdp"]],
        on=["Country Code", "year"],
        how="left",
    )
    logger.info(
        "  After merge: %d rows | GDP coverage: %.1f%%",
        len(df),
        df["gdp"].notna().mean() * 100,
    )

    # Gắn Region + IncomeGroup
    meta = pd.read_csv(meta_path)
    meta_cols = [c for c in ("Region", "IncomeGroup") if c in meta.columns]
    if meta_cols:
        df = df.merge(
            meta[["Country Code"] + meta_cols].drop_duplicates(),
            on="Country Code",
            how="left",
        )
        logger.info("  Metadata columns added: %s", meta_cols)

    df = df.sort_values(["Country Code", "year"]).reset_index(drop=True)
    logger.info(
        "  Final merged: %d rows, %d countries",
        len(df), df["Country Code"].nunique(),
    )
    return df


# ── Main ─────────────────────────────────────────────────────────────────────

def run() -> None:
    """Chạy toàn bộ pipeline: preprocess → save interim → merge → save processed."""
    interim = Path("data/interim")
    processed = Path("data/processed")
    interim.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    # Tiền xử lý từng dataset
    df_cr = preprocess_completion_rate()
    df_gdp = preprocess_gdp()

    # Lưu interim
    cr_out = interim / "completion_rate_long.csv"
    gdp_out = interim / "gdp_long.csv"
    df_cr.to_csv(cr_out, index=False)
    df_gdp.to_csv(gdp_out, index=False)
    logger.info("Saved: %s", cr_out)
    logger.info("Saved: %s", gdp_out)

    # Merge và lưu
    df_merged = merge_datasets(df_cr, df_gdp)
    merged_out = processed / "merged.csv"
    df_merged.to_csv(merged_out, index=False)
    logger.info("Saved: %s", merged_out)

    # In tóm tắt
    cr_cov = df_merged["completion_rate"].notna().mean()
    gdp_cov = df_merged["gdp"].notna().mean()
    sep = "-" * 55
    print(f"\n{sep}")
    print("PREPROCESSING SUMMARY")
    print(sep)
    print(f"  Completion rate rows : {len(df_cr):,}")
    print(f"  GDP rows             : {len(df_gdp):,}")
    print(f"  Merged rows          : {len(df_merged):,}")
    print(f"  Countries            : {df_merged['Country Code'].nunique()}")
    print(f"  Year range           : {df_merged['year'].min()}-{df_merged['year'].max()}")
    print(f"  Completion rate cov. : {cr_cov:.1%}")
    print(f"  GDP coverage         : {gdp_cov:.1%}")
    print(sep)
    print(f"  Interim   -> data/interim/completion_rate_long.csv")
    print(f"            -> data/interim/gdp_long.csv")
    print(f"  Processed -> data/processed/merged.csv")
    print(sep)


# ── Bước 4: Tiền xử lý dataset đã merge ─────────────────────────────────────

# Giá trị điền thủ công cho các quốc gia thiếu IncomeGroup
_INCOME_GROUP_FIXES: dict[str, str] = {
    "ETH": "Low income",
    "VEN": "Upper middle income",
}

# Ngưỡng cắt trên cho completion_rate (theo World Bank domain bound)
_CR_CAP = 150.0


def preprocess_merged(
    filepath: str | Path = "data/processed/merged.csv",
    out_path: str | Path = "data/processed/merged_clean.csv",
    min_obs_pct: float = 0.30,
    knn_neighbors: int = 5,
) -> pd.DataFrame:
    """
    Tiền xử lý dataset đã merge sẵn (dùng KNN imputation).

    Pipeline (theo thứ tự):
      1. Xóa quốc gia không có bất kỳ quan sát completion_rate nào
      2. Vá IncomeGroup cho Ethiopia và Venezuela
      3. GDP — pass 1: nội suy tuyến tính trong nước
                pass 2: KNN per-year (features: Region, IncomeGroup)
      4. Thêm log_gdp (dùng làm feature cho KNN ở bước 5)
      5. completion_rate — pass 1: nội suy tuyến tính cho gap bên trong
                           pass 2: KNN per-year (features: log_gdp, Region, IncomeGroup)
      6. Xóa quốc gia vẫn còn thiếu > (1 - min_obs_pct) năm sau impute
      7. Cắt completion_rate tại 150 (domain bound WB)
      8. Thêm flag boolean: completion_rate_imputed, gdp_imputed

    Parameters
    ----------
    filepath      : đường dẫn tới merged.csv
    out_path      : đường dẫn lưu kết quả sạch
    min_obs_pct   : tỉ lệ năm tối thiểu phải có completion_rate thực (sau impute)
    knn_neighbors : số láng giềng K cho KNNImputer (default 5)

    Returns
    -------
    pd.DataFrame sạch, sẵn sàng cho feature engineering và modeling.
    """
    import numpy as np
    from src.preprocessing.imputation import impute_time_series, impute_knn_panel

    logger.info("── Preprocessing merged dataset (KNN) ──────────────────")

    df = pd.read_csv(filepath)
    logger.info("  Loaded: %d rows, %d countries", len(df), df["Country Code"].nunique())

    n_years = df["year"].nunique()

    # ── 1. Xóa quốc gia hoàn toàn không có completion_rate ──────────────────
    has_any_cr = df.groupby("Country Code")["completion_rate"].transform("count") > 0
    n_dropped = (~has_any_cr).sum() // n_years
    df = df[has_any_cr].copy()
    logger.info(
        "  Step 1 — dropped %d countries with 0 CR observations: %d remain",
        n_dropped, df["Country Code"].nunique(),
    )

    # Snapshot missing positions (trước mọi imputation)
    cr_was_missing = df["completion_rate"].isna().copy()
    gdp_was_missing = df["gdp"].isna().copy()

    # ── 2. Vá IncomeGroup thiếu ──────────────────────────────────────────────
    for code, group in _INCOME_GROUP_FIXES.items():
        mask = (df["Country Code"] == code) & df["IncomeGroup"].isna()
        if mask.any():
            df.loc[mask, "IncomeGroup"] = group
            logger.info("  Step 2 — fixed IncomeGroup: %s -> %s", code, group)

    # ── 3. Impute GDP ────────────────────────────────────────────────────────
    # Pass 1: nội suy tuyến tính (GDP có xu hướng thời gian mượt)
    df = impute_time_series(df, value_col="gdp")
    filled_gdp_ts = int((gdp_was_missing & df["gdp"].notna()).sum())
    logger.info("  Step 3a — gdp time-series: filled %d cells", filled_gdp_ts)

    # Pass 2: KNN per-year cho các ô còn lại
    still_miss_gdp = df["gdp"].isna()
    if still_miss_gdp.any():
        df = impute_knn_panel(
            df,
            value_col="gdp",
            aux_cat_cols=["Region", "IncomeGroup"],
            n_neighbors=knn_neighbors,
        )
        filled_gdp_knn = int((still_miss_gdp & df["gdp"].notna()).sum())
        logger.info("  Step 3b — gdp KNN: filled %d cells", filled_gdp_knn)
    logger.info(
        "  Step 3 — gdp done | still missing: %d", int(df["gdp"].isna().sum())
    )

    # ── 4. Thêm log_gdp (dùng làm feature cho KNN completion_rate) ──────────
    df["log_gdp"] = np.log10(df["gdp"].clip(lower=1))
    logger.info("  Step 4 — log_gdp added")

    # ── 5. Impute completion_rate ────────────────────────────────────────────
    # Pass 1: nội suy tuyến tính cho gap bên trong (anchor từ chính quốc gia)
    df = impute_time_series(df, value_col="completion_rate")
    filled_cr_ts = int((cr_was_missing & df["completion_rate"].notna()).sum())
    logger.info("  Step 5a — completion_rate time-series: filled %d cells", filled_cr_ts)

    # Pass 2: KNN per-year (features: log_gdp, Region, IncomeGroup)
    still_miss_cr = df["completion_rate"].isna()
    if still_miss_cr.any():
        df = impute_knn_panel(
            df,
            value_col="completion_rate",
            aux_num_cols=["log_gdp"],
            aux_cat_cols=["Region", "IncomeGroup"],
            n_neighbors=knn_neighbors,
        )
        filled_cr_knn = int((still_miss_cr & df["completion_rate"].notna()).sum())
        logger.info("  Step 5b — completion_rate KNN: filled %d cells", filled_cr_knn)

    total_filled_cr = int((cr_was_missing & df["completion_rate"].notna()).sum())
    logger.info(
        "  Step 5 — completion_rate done | total imputed: %d | still missing: %d",
        total_filled_cr, int(df["completion_rate"].isna().sum()),
    )

    # ── 6. Xóa quốc gia vẫn còn quá thưa sau impute ─────────────────────────
    obs_frac = df.groupby("Country Code")["completion_rate"].transform(
        lambda s: s.notna().mean()
    )
    enough = obs_frac >= min_obs_pct
    n_sparse = int((~enough).sum()) // n_years
    df = df[enough].copy()
    logger.info(
        "  Step 6 — dropped %d sparse countries (<%d%% obs): %d remain",
        n_sparse, int(min_obs_pct * 100), df["Country Code"].nunique(),
    )

    # ── 7. Cắt completion_rate tại 150 ───────────────────────────────────────
    n_capped = int((df["completion_rate"] > _CR_CAP).sum())
    df["completion_rate"] = df["completion_rate"].clip(upper=_CR_CAP)
    logger.info("  Step 7 — capped %d values above %.0f%%", n_capped, _CR_CAP)

    # ── 8. Flag imputed ──────────────────────────────────────────────────────
    df["completion_rate_imputed"] = (
        cr_was_missing.reindex(df.index).fillna(False) & df["completion_rate"].notna()
    )
    df["gdp_imputed"] = (
        gdp_was_missing.reindex(df.index).fillna(False) & df["gdp"].notna()
    )

    df = df.sort_values(["Country Code", "year"]).reset_index(drop=True)

    # Lưu kết quả
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("  Saved: %s", out_path)

    # In tóm tắt
    sep = "-" * 55
    print(f"\n{sep}")
    print("MERGED DATASET PREPROCESSING SUMMARY")
    print(sep)
    print(f"  Rows                 : {len(df):,}")
    print(f"  Countries            : {df['Country Code'].nunique()}")
    print(f"  Year range           : {df['year'].min()}-{df['year'].max()}")
    print(f"  completion_rate miss : {df['completion_rate'].isna().mean():.1%}")
    print(f"  gdp missing          : {df['gdp'].isna().mean():.1%}")
    print(f"  CR imputed cells     : {int(df['completion_rate_imputed'].sum()):,}")
    print(f"  GDP imputed cells    : {int(df['gdp_imputed'].sum()):,}")
    print(f"  CR capped at 150     : {n_capped} values")
    print(f"  log_gdp range        : [{df['log_gdp'].min():.2f}, {df['log_gdp'].max():.2f}]")
    print(f"  KNN neighbors        : {knn_neighbors}")
    print(sep)
    print(f"  Output -> {out_path}")
    print(sep)

    return df


if __name__ == "__main__":
    run()
    preprocess_merged()
