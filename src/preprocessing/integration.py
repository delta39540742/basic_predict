"""
Merge education completion rate + GDP datasets into a single analysis-ready panel.

Output schema
-------------
Country Name, Country Code, Indicator Name, Indicator Code,
year (int), completion_rate (float), gdp_per_capita (float),
Region (str), IncomeGroup (str)

Note on gdp_per_capita
----------------------
The GDP dataset available is NY.GDP.MKTP.CD (total nominal GDP in current USD),
not true per-capita GDP. The merged column is named 'gdp_per_capita' so that EDA
modules (correlation_analysis, feature_relationship_analysis) pick it up
automatically. Replace the dataset with NY.GDP.PCAP.CD for accurate per-capita
figures.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.preprocessing.transformation import transform
from src.preprocessing.gdp_preprocessing import load_gdp

logger = logging.getLogger(__name__)

# Default paths — relative to project root
_EDU_CSV = (
    "data/raw/API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749/"
    "API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv"
)
_GDP_CSV = (
    "data/raw/API_NY.GDP.MKTP.CD_DS2_en_csv_v2_126992/"
    "API_NY.GDP.MKTP.CD_DS2_en_csv_v2_126992.csv"
)
_EDU_META = (
    "data/raw/API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749/"
    "Metadata_Country_API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv"
)


def _filter_aggregates(df: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Remove World Bank regional/income-group aggregate rows (non-country entities)."""
    true_codes = meta.loc[
        meta["Region"].notna() & (meta["Region"].str.strip() != ""),
        "Country Code",
    ].unique()
    out = df[df["Country Code"].isin(true_codes)].copy()
    logger.info(
        "filter_aggregates: kept %d / %d rows (%d entities)",
        len(out), len(df), out["Country Code"].nunique(),
    )
    return out


def merge_datasets(
    edu_filepath: str | Path = _EDU_CSV,
    gdp_filepath: str | Path = _GDP_CSV,
    meta_filepath: str | Path = _EDU_META,
    filter_aggregates: bool = True,
) -> pd.DataFrame:
    """
    Load, transform, and merge education + GDP datasets.

    Parameters
    ----------
    edu_filepath      : path to education completion rate CSV (WB wide format)
    gdp_filepath      : path to GDP CSV (WB wide format)
    meta_filepath     : path to Metadata_Country CSV for education dataset
    filter_aggregates : if True, remove WB regional/income-group aggregate rows

    Returns
    -------
    pd.DataFrame
        Long-format panel data with columns:
        Country Name, Country Code, Indicator Name, Indicator Code,
        year, completion_rate, gdp_per_capita, Region, IncomeGroup
        Sorted by Country Code, year.
    """
    # Education data
    df_edu = transform(edu_filepath)
    logger.info("Education rows loaded: %d", len(df_edu))

    # GDP data — keep only join keys + value
    df_gdp = load_gdp(gdp_filepath)[["Country Code", "year", "gdp"]].copy()
    df_gdp = df_gdp.rename(columns={"gdp": "gdp_per_capita"})
    logger.info("GDP rows loaded: %d", len(df_gdp))

    # Left-join GDP onto education (education is the primary dataset)
    df = df_edu.merge(df_gdp, on=["Country Code", "year"], how="left")
    gdp_fill_pct = round(df["gdp_per_capita"].notna().mean() * 100, 1)
    logger.info("Merged: %d rows, GDP fill rate: %s%%", len(df), gdp_fill_pct)

    # Country metadata
    meta = pd.read_csv(meta_filepath)

    # Filter WB aggregates before adding metadata
    if filter_aggregates:
        df = _filter_aggregates(df, meta)

    # Add Region and IncomeGroup
    meta_cols = [c for c in ("Region", "IncomeGroup") if c in meta.columns]
    if meta_cols:
        df = df.merge(
            meta[["Country Code"] + meta_cols].drop_duplicates(),
            on="Country Code",
            how="left",
        )
        logger.info("Metadata columns added: %s", meta_cols)

    return df.sort_values(["Country Code", "year"]).reset_index(drop=True)


def load_merged(
    edu_filepath: str | Path = _EDU_CSV,
    gdp_filepath: str | Path = _GDP_CSV,
    meta_filepath: str | Path = _EDU_META,
) -> pd.DataFrame:
    """Convenience alias: merge_datasets() with filter_aggregates=True."""
    return merge_datasets(edu_filepath, gdp_filepath, meta_filepath)


def build_modeling_dataset(
    edu_filepath: str | Path = _EDU_CSV,
    gdp_filepath: str | Path = _GDP_CSV,
    meta_filepath: str | Path = _EDU_META,
    year_min: int = 1990,
    year_max: int = 2023,
    min_obs_pct: float = 0.50,
) -> tuple[pd.DataFrame, dict]:
    """
    Build a model-ready panel dataset from raw World Bank data.

    Pipeline
    --------
    1. merge_datasets()           — join education + GDP, filter WB aggregates,
                                    attach Region / IncomeGroup
    2. Year filter                — keep year_min ≤ year ≤ year_max
    3. Impute completion_rate     — within-country time-series interpolation
                                    (impute_time_series, pass 1 only)
    4. Drop sparse countries      — drop countries where completion_rate is still
                                    NaN in > (1 - min_obs_pct) of their years
    5. Impute gdp_per_capita      — pass 1: within-country time-series;
                                    pass 2: regional median for remaining NaNs
    6. Validation summary         — counts per step returned in `report`

    Parameters
    ----------
    year_min      : first year to keep (inclusive)
    year_max      : last year to keep (inclusive)
    min_obs_pct   : minimum fraction of years that must have a real
                    completion_rate observation after imputation.
                    Countries below this threshold are dropped.
                    Default 0.50 → drop if >50 % of years still NaN.

    Returns
    -------
    df_model : pd.DataFrame
        Model-ready panel.  Columns:
        Country Name, Country Code, Indicator Name, Indicator Code,
        year, completion_rate, gdp_per_capita, Region, IncomeGroup,
        completion_rate_imputed (bool), gdp_imputed (bool)
    report : dict
        Step-by-step statistics (rows, countries, missing rates).
    """
    from src.preprocessing.imputation import impute_time_series, impute_regional_median

    report: dict = {}

    # ── 1. Raw merge ────────────────────────────────────────────────────────
    df = merge_datasets(edu_filepath, gdp_filepath, meta_filepath)
    report["after_merge"] = {
        "rows": len(df),
        "countries": df["Country Code"].nunique(),
        "completion_missing_pct": round(df["completion_rate"].isna().mean() * 100, 2),
        "gdp_missing_pct": round(df["gdp_per_capita"].isna().mean() * 100, 2),
    }
    logger.info("Step 1 — merge: %d rows, %d countries", len(df), df["Country Code"].nunique())

    # ── 2. Year filter ───────────────────────────────────────────────────────
    df = df[(df["year"] >= year_min) & (df["year"] <= year_max)].copy()
    report["after_year_filter"] = {
        "rows": len(df),
        "countries": df["Country Code"].nunique(),
        "year_range": (int(df["year"].min()), int(df["year"].max())),
        "completion_missing_pct": round(df["completion_rate"].isna().mean() * 100, 2),
        "gdp_missing_pct": round(df["gdp_per_capita"].isna().mean() * 100, 2),
    }
    logger.info(
        "Step 2 — year filter %d–%d: %d rows, %d countries",
        year_min, year_max, len(df), df["Country Code"].nunique(),
    )

    # ── 3. Impute completion_rate (pass 1 only: time-series within country) ─
    was_missing_cr = df["completion_rate"].isna()
    df = impute_time_series(df, value_col="completion_rate")
    df["completion_rate_imputed"] = was_missing_cr & df["completion_rate"].notna()
    n_filled = int(df["completion_rate_imputed"].sum())
    logger.info("Step 3 — completion_rate imputation: filled %d cells", n_filled)

    # ── 4. Drop countries still sparse in completion_rate ────────────────────
    total_years = year_max - year_min + 1
    obs_count = df.groupby("Country Code")["completion_rate"].transform(
        lambda s: s.notna().sum()
    )
    enough_data = obs_count >= (min_obs_pct * total_years)
    dropped_countries = df.loc[~enough_data, "Country Code"].nunique()
    df = df[enough_data].copy()
    report["after_sparse_drop"] = {
        "rows": len(df),
        "countries": df["Country Code"].nunique(),
        "countries_dropped": dropped_countries,
        "completion_missing_pct": round(df["completion_rate"].isna().mean() * 100, 2),
    }
    logger.info(
        "Step 4 — dropped %d sparse countries (<%d%% obs): %d countries remain",
        dropped_countries, int(min_obs_pct * 100), df["Country Code"].nunique(),
    )

    # ── 5. Impute gdp_per_capita (pass 1 time-series + pass 2 regional median) ─
    was_missing_gdp = df["gdp_per_capita"].isna()
    df = impute_time_series(df, value_col="gdp_per_capita")

    # pass 2: regional median per (Region, year) — computed directly because
    # Region is already present in df; impute_regional_median would re-merge
    # and create ambiguous Region_x / Region_y columns.
    still_missing = df["gdp_per_capita"].isna()
    if still_missing.any():
        regional_median = df.groupby(["Region", "year"])["gdp_per_capita"].transform("median")
        df.loc[still_missing, "gdp_per_capita"] = regional_median[still_missing]

    df["gdp_imputed"] = was_missing_gdp & df["gdp_per_capita"].notna()

    report["after_gdp_impute"] = {
        "rows": len(df),
        "countries": df["Country Code"].nunique(),
        "completion_missing_pct": round(df["completion_rate"].isna().mean() * 100, 2),
        "gdp_missing_pct": round(df["gdp_per_capita"].isna().mean() * 100, 2),
        "completion_imputed_cells": int(df["completion_rate_imputed"].sum()),
        "gdp_imputed_cells": int(df["gdp_imputed"].sum()),
    }
    logger.info(
        "Step 5 — GDP imputed: completion %.1f%% missing, GDP %.1f%% missing",
        report["after_gdp_impute"]["completion_missing_pct"],
        report["after_gdp_impute"]["gdp_missing_pct"],
    )

    df = df.sort_values(["Country Code", "year"]).reset_index(drop=True)
    return df, report


def print_build_report(report: dict) -> None:
    """Print step-by-step statistics from build_modeling_dataset()."""
    sep = "-" * 58

    print(f"\n{'=' * 58}")
    print("MODELING DATASET BUILD REPORT")
    print("=" * 58)

    labels = {
        "after_merge":       "1. After raw merge",
        "after_year_filter": "2. After year filter",
        "after_sparse_drop": "3. After dropping sparse countries",
        "after_gdp_impute":  "4. After GDP imputation (final)",
    }
    for key, label in labels.items():
        if key not in report:
            continue
        s = report[key]
        print(f"\n{label}")
        print(sep)
        print(f"  Rows            : {s['rows']:,}")
        print(f"  Countries       : {s['countries']}")
        if "year_range" in s:
            print(f"  Year range      : {s['year_range'][0]}–{s['year_range'][1]}")
        if "countries_dropped" in s:
            print(f"  Countries dropped: {s['countries_dropped']}")
        if "completion_missing_pct" in s:
            print(f"  completion_rate missing : {s['completion_missing_pct']}%")
        if "gdp_missing_pct" in s:
            print(f"  gdp_per_capita missing  : {s['gdp_missing_pct']}%")
        if "completion_imputed_cells" in s:
            print(f"  Cells imputed (completion) : {s['completion_imputed_cells']:,}")
            print(f"  Cells imputed (GDP)        : {s['gdp_imputed_cells']:,}")
    print("=" * 58)
