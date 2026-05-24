"""
Chức năng
trend theo năm
rolling average
growth rate
seasonality (nếu có)
Mục tiêu
Education đang tăng hay giảm theo thời gian

"""

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# Allow running this module directly from any working directory
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.preprocessing.transformation import transform

logger = logging.getLogger(__name__)

_RATE_COL = "completion_rate"
_COUNTRY_COL = "Country Code"
_NAME_COL = "Country Name"
_YEAR_COL = "year"
_REGION_COL = "Region"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_long(filepath: str | Path) -> pd.DataFrame:
    return transform(filepath)


def _load_metadata(metadata_path: str | Path) -> pd.DataFrame:
    return pd.read_csv(metadata_path, encoding="utf-8")


def _country_codes(metadata: pd.DataFrame) -> np.ndarray:
    """Return Country Codes that belong to true countries (non-null Region)."""
    return metadata[metadata[_REGION_COL].notna() & (metadata[_REGION_COL] != "")][_COUNTRY_COL].unique()


def _filter_countries(df: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """
    Drop World Bank aggregate rows (e.g. AFE, AFW, WLD).
    WB aggregates have an empty Region field in the metadata file;
    keeping them would double-count values in global / regional averages.
    """
    codes = _country_codes(metadata)
    out = df[df[_COUNTRY_COL].isin(codes)].copy()
    logger.info(
        "filter_countries: kept %d / %d rows (%d entities)",
        len(out), len(df), out[_COUNTRY_COL].nunique(),
    )
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Analysis
# ─────────────────────────────────────────────────────────────────────────────

def global_trend(df: pd.DataFrame, min_countries: int = 10) -> pd.DataFrame:
    """
    Year-by-year summary statistics across all countries.

    Years reported by fewer than *min_countries* are excluded; early WB data is
    very sparse (< 10 countries before ~1970) and a mean over 3 countries is
    not representative of global trends.

    Returns DataFrame indexed by year with columns:
        mean, median, std, count, q25, q75
    """
    agg = (
        df.groupby(_YEAR_COL)[_RATE_COL]
        .agg(
            mean="mean",
            median="median",
            std="std",
            count="count",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )
    agg = agg[agg["count"] >= min_countries].set_index(_YEAR_COL)
    logger.info("global_trend: %d years (min_countries=%d)", len(agg), min_countries)
    return agg


def regional_trend(df: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """
    Mean completion rate per World Bank region per year.

    Returns DataFrame with columns [Region, year, mean, count].
    """
    region_map = metadata[[_COUNTRY_COL, _REGION_COL]].dropna(subset=[_REGION_COL])
    merged = df.merge(region_map, on=_COUNTRY_COL, how="inner")
    agg = (
        merged.groupby([_REGION_COL, _YEAR_COL])[_RATE_COL]
        .agg(mean="mean", count="count")
        .reset_index()
    )
    logger.info("regional_trend: %d (region × year) combinations", len(agg))
    return agg


def rolling_average(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Append a *rolling_mean* column computed per country.

    Window is centered (no phase lag); min_periods=1 keeps boundary years.
    Operates on completion_rate including NaN — pandas rolling skips NaN by default.
    """
    df = df.sort_values([_COUNTRY_COL, _YEAR_COL]).copy()
    df["rolling_mean"] = (
        df.groupby(_COUNTRY_COL)[_RATE_COL]
        .transform(lambda s: s.rolling(window, min_periods=1, center=True).mean())
    )
    return df


def growth_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append *yoy_growth* (year-over-year % change) computed per country.

    The first year for each country will be NaN; years following a NaN gap
    will also be NaN (pct_change skips NaN but produces NaN on the step after one).
    """
    df = df.sort_values([_COUNTRY_COL, _YEAR_COL]).copy()
    df["yoy_growth"] = (
        df.groupby(_COUNTRY_COL)[_RATE_COL]
        .transform(lambda s: s.pct_change() * 100)
    )
    return df


def cagr_by_country(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compound Annual Growth Rate from a country's first to last valid observation.

    Countries with start_value ≤ 0 or only one data point are skipped
    (CAGR requires a positive base and at least two observations).

    Returns DataFrame sorted descending by cagr_pct with columns:
        Country Name, Country Code, start_year, end_year,
        start_value, end_value, n_years, cagr_pct
    """
    records = []
    for (code, name), grp in df.groupby([_COUNTRY_COL, _NAME_COL]):
        valid = grp.dropna(subset=[_RATE_COL]).sort_values(_YEAR_COL)
        if len(valid) < 2:
            continue
        first, last = valid.iloc[0], valid.iloc[-1]
        n = int(last[_YEAR_COL]) - int(first[_YEAR_COL])
        if n == 0 or first[_RATE_COL] <= 0:
            continue
        cagr = ((last[_RATE_COL] / first[_RATE_COL]) ** (1 / n) - 1) * 100
        records.append({
            _NAME_COL: name,
            _COUNTRY_COL: code,
            "start_year": int(first[_YEAR_COL]),
            "end_year": int(last[_YEAR_COL]),
            "start_value": round(float(first[_RATE_COL]), 2),
            "end_value": round(float(last[_RATE_COL]), 2),
            "n_years": n,
            "cagr_pct": round(cagr, 3),
        })
    result = pd.DataFrame(records).sort_values("cagr_pct", ascending=False).reset_index(drop=True)
    logger.info("cagr_by_country: %d countries computed", len(result))
    return result


def seasonality_note() -> str:
    """
    Annual data (one observation per country per year) has no intra-year seasonal
    component to detect.  STL / X-13 decomposition requires sub-annual frequency.
    Placeholder retained in case higher-frequency data is added in a future iteration.
    """
    return (
        "Seasonality analysis is not applicable: the dataset contains one observation "
        "per country per calendar year. Intra-year patterns cannot be detected from "
        "annual data. If monthly or quarterly data becomes available, use "
        "statsmodels.tsa.seasonal_decompose or statsmodels.tsa.statespace.SARIMAX."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Visualisations
# ─────────────────────────────────────────────────────────────────────────────

def visualize_global_trend(trend: pd.DataFrame) -> plt.Figure:
    """
    4-panel overview of the global completion-rate time series.

    Panels:
      [0,0] Mean ± 95 % CI band
      [0,1] Median with IQR ribbon
      [1,0] Country count per year (data coverage)
      [1,1] Year-over-year change in global mean (positive=blue, negative=red)
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Global Primary Completion Rate — Time Series", fontsize=14, fontweight="bold")

    years = trend.index

    # [0,0] mean + 95% CI
    ax = axes[0, 0]
    se = trend["std"] / np.sqrt(trend["count"])
    ax.plot(years, trend["mean"], color="steelblue", linewidth=2, label="Global mean")
    ax.fill_between(
        years, trend["mean"] - 1.96 * se, trend["mean"] + 1.96 * se,
        alpha=0.25, color="steelblue", label="95% CI",
    )
    ax.set_title("Mean Completion Rate (±95% CI)")
    ax.set_ylabel("Completion Rate (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # [0,1] median + IQR
    ax = axes[0, 1]
    ax.plot(years, trend["median"], color="darkorange", linewidth=2, label="Median")
    ax.fill_between(years, trend["q25"], trend["q75"], alpha=0.3, color="darkorange", label="IQR (25–75%)")
    ax.set_title("Median Completion Rate with IQR")
    ax.set_ylabel("Completion Rate (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # [1,0] country count
    ax = axes[1, 0]
    ax.bar(years, trend["count"], color="seagreen", alpha=0.75)
    ax.set_title("Reporting Countries per Year")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3, axis="y")

    # [1,1] YoY change
    ax = axes[1, 1]
    yoy = trend["mean"].diff()
    colors = ["steelblue" if v >= 0 else "tomato" for v in yoy]
    ax.bar(years, yoy, color=colors, alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Year-over-Year Change in Global Mean")
    ax.set_ylabel("Δ Completion Rate (pp)")
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    return fig


def visualize_regional_trend(regional: pd.DataFrame) -> plt.Figure:
    """One line per World Bank region showing mean completion rate over time."""
    fig, ax = plt.subplots(figsize=(12, 6))
    for region, grp in regional.groupby(_REGION_COL):
        grp = grp.sort_values(_YEAR_COL)
        ax.plot(grp[_YEAR_COL], grp["mean"], linewidth=1.8, marker="o", markersize=2, label=region)
    ax.set_title("Primary Completion Rate by World Bank Region", fontsize=13, fontweight="bold")
    ax.set_ylabel("Mean Completion Rate (%)")
    ax.set_xlabel("Year")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def visualize_rolling(
    df: pd.DataFrame,
    countries: list[str] | None = None,
    window: int = 5,
) -> plt.Figure:
    """
    Raw completion rate vs. rolling mean for selected countries.

    *countries* is a list of Country Codes. When None, the 5 countries with the
    most non-null observations are chosen automatically.
    """
    if "rolling_mean" not in df.columns:
        df = rolling_average(df, window=window)

    if countries is None:
        counts = df.dropna(subset=[_RATE_COL]).groupby(_COUNTRY_COL)[_YEAR_COL].count()
        countries = counts.nlargest(5).index.tolist()

    subset = df[df[_COUNTRY_COL].isin(countries)]
    n = len(countries)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, code in zip(axes, countries):
        grp = subset[subset[_COUNTRY_COL] == code].sort_values(_YEAR_COL)
        name = grp[_NAME_COL].iloc[0] if _NAME_COL in grp.columns else code
        ax.plot(grp[_YEAR_COL], grp[_RATE_COL], color="gray", linewidth=1, alpha=0.55, label="Raw")
        ax.plot(grp[_YEAR_COL], grp["rolling_mean"], color="steelblue", linewidth=2,
                label=f"{window}-yr rolling")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Year")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)

    axes[0].set_ylabel("Completion Rate (%)")
    fig.suptitle(f"Raw vs. {window}-Year Rolling Average", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def visualize_cagr(cagr_df: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    """
    Horizontal bar chart: top-(top_n/2) fastest-growing and top-(top_n/2) slowest/declining.
    """
    half = top_n // 2
    combined = pd.concat([cagr_df.head(half), cagr_df.tail(half)]).sort_values("cagr_pct")
    colors = ["seagreen" if v >= 0 else "tomato" for v in combined["cagr_pct"]]

    fig, ax = plt.subplots(figsize=(10, max(6, len(combined) * 0.38)))
    ax.barh(combined[_NAME_COL], combined["cagr_pct"], color=colors, alpha=0.85)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("CAGR (%)")
    ax.set_title("Fastest & Slowest Countries by CAGR", fontweight="bold")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def analyze(
    filepath: str | Path,
    metadata_path: str | Path,
    rolling_window: int = 5,
    min_countries_per_year: int = 10,
) -> dict:
    """
    Full time-series analysis pipeline.

    Parameters
    ----------
    filepath              : path to the raw World Bank CSV
    metadata_path         : path to the Metadata_Country CSV
    rolling_window        : year span for the rolling average
    min_countries_per_year: years reported by fewer countries than this are
                            excluded from the global trend

    Returns
    -------
    dict with keys:
        global_trend     : DataFrame (year × stats)
        regional_trend   : DataFrame [Region, year, mean, count]
        df_rolling       : long DataFrame augmented with rolling_mean
        df_growth        : long DataFrame augmented with yoy_growth
        cagr             : DataFrame with CAGR per country
        seasonality_note : str
        figs             : dict[str, plt.Figure]
    """
    logger.info("analyze: loading %s", filepath)
    df_all = _load_long(filepath)
    metadata = _load_metadata(metadata_path)
    df = _filter_countries(df_all, metadata)

    gt = global_trend(df, min_countries=min_countries_per_year)
    rt = regional_trend(df, metadata)
    df_rolling = rolling_average(df, window=rolling_window)
    df_growth = growth_rate(df_rolling)
    cagr_df = cagr_by_country(df)

    figs = {
        "global_trend": visualize_global_trend(gt),
        "regional_trend": visualize_regional_trend(rt),
        "rolling": visualize_rolling(df_rolling, window=rolling_window),
        "cagr": visualize_cagr(cagr_df),
    }

    return {
        "global_trend": gt,
        "regional_trend": rt,
        "df_rolling": df_rolling,
        "df_growth": df_growth,
        "cagr": cagr_df,
        "seasonality_note": seasonality_note(),
        "figs": figs,
    }


def print_report(results: dict) -> None:
    """Print a human-readable summary of the time-series analysis."""
    gt = results["global_trend"]
    cagr = results["cagr"]

    print("=" * 62)
    print("TIME-SERIES ANALYSIS — Primary Completion Rate (Female)")
    print("=" * 62)

    first_year, last_year = gt.index.min(), gt.index.max()
    first_mean = gt.loc[first_year, "mean"]
    last_mean = gt.loc[last_year, "mean"]
    direction = "increased" if last_mean > first_mean else "decreased"
    peak_year = gt["mean"].idxmax()

    print(f"\n[GLOBAL TREND]")
    print(f"  Period  : {first_year}–{last_year}")
    print(f"  Trend   : {direction}  {first_mean:.1f}% -> {last_mean:.1f}%")
    print(f"  Peak    : {peak_year} ({gt.loc[peak_year, 'mean']:.1f}%)")

    print(f"\n[GROWTH LEADERS — top 5 CAGR]")
    for _, row in cagr.head(5).iterrows():
        print(f"  {row[_NAME_COL]:<35s}  CAGR {row['cagr_pct']:+.2f}%")

    print(f"\n[DECLINING COUNTRIES — bottom 5 CAGR]")
    for _, row in cagr.tail(5).iterrows():
        print(f"  {row[_NAME_COL]:<35s}  CAGR {row['cagr_pct']:+.2f}%")

    print(f"\n[SEASONALITY]")
    print(f"  {results['seasonality_note']}")
    print("=" * 62)
