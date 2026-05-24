"""
Country-level analysis for primary school completion rates.

Chức năng
---------
top_countries          — top N countries by completion rate
bottom_countries       — bottom N countries by completion rate
rank_all_countries     — full ranking table
compare_countries      — side-by-side time series for selected countries
country_profile        — per-country summary statistics
regional_summary       — per-region aggregates (mean, median, std, …)
regional_rankings      — top/bottom countries within each World Bank region

Visualisations
--------------
visualize_top_bottom          — horizontal bar: top-N (blue) + bottom-N (red)
visualize_country_comparison  — multi-line time series for selected countries
visualize_regional_summary    — box plots per World Bank region
visualize_regional_rankings   — faceted bars: top-3 and bottom-3 per region

Entry point
-----------
analyze       — full pipeline → result dict
print_report  — human-readable console summary

Ví dụ
-----
Vietnam vs Thailand vs Indonesia
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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
_INCOME_COL = "IncomeGroup"

_STYLE = "whitegrid"


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_long(filepath: str | Path) -> pd.DataFrame:
    return transform(filepath)


def _load_metadata(metadata_path: str | Path) -> pd.DataFrame:
    return pd.read_csv(metadata_path, encoding="utf-8")


def _country_codes(metadata: pd.DataFrame) -> np.ndarray:
    """Country Codes with non-empty Region (= true countries, not WB aggregates)."""
    return metadata[
        metadata[_REGION_COL].notna() & (metadata[_REGION_COL] != "")
    ][_COUNTRY_COL].unique()


def _filter_countries(df: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Remove World Bank aggregate rows (AFE, AFW, WLD, …)."""
    codes = _country_codes(metadata)
    out = df[df[_COUNTRY_COL].isin(codes)].copy()
    logger.info(
        "filter_countries: kept %d / %d rows (%d entities)",
        len(out), len(df), out[_COUNTRY_COL].nunique(),
    )
    return out


def _add_metadata(df: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Left-join Region and IncomeGroup from metadata into df (if not already present)."""
    extras = [c for c in (_REGION_COL, _INCOME_COL) if c in metadata.columns and c not in df.columns]
    if not extras:
        return df
    return df.merge(metadata[[_COUNTRY_COL] + extras], on=_COUNTRY_COL, how="left")


def _name_map(df: pd.DataFrame) -> dict[str, str]:
    """Return {Country Code → Country Name} dict."""
    return (
        df[[_COUNTRY_COL, _NAME_COL]]
        .drop_duplicates()
        .set_index(_COUNTRY_COL)[_NAME_COL]
        .to_dict()
    )


def _resolve_codes(df: pd.DataFrame, codes_or_names: list[str]) -> list[str]:
    """
    Accept a mix of 3-letter ISO codes ("VNM") and partial Country Names
    ("Vietnam").  Name matching is case-insensitive substring; first match wins.
    Unmatched entries are warned and skipped.
    """
    all_codes: set[str] = set(df[_COUNTRY_COL].unique())
    lower_name_map: dict[str, str] = {
        name.lower(): code for code, name in _name_map(df).items()
    }
    resolved: list[str] = []
    for entry in codes_or_names:
        if entry in all_codes:
            resolved.append(entry)
            continue
        matches = [code for name, code in lower_name_map.items() if entry.lower() in name]
        if matches:
            logger.debug("_resolve_codes: '%s' → '%s'", entry, matches[0])
            resolved.append(matches[0])
        else:
            logger.warning("Country not found: '%s' — skipped.", entry)
    return resolved


def _per_country_metric(df: pd.DataFrame, metric: str | int) -> pd.Series:
    """
    Compute one completion_rate scalar per country.

    metric values
    -------------
    "latest"  — each country's most recent non-NaN observation
    "mean"    — mean over all available years
    "recent"  — mean over the 5 most-recent non-NaN observations
    <int>     — value for that specific calendar year (NaN if absent)

    Returns
    -------
    pd.Series  named "completion_rate", indexed by Country Code.
    """
    valid = df.dropna(subset=[_RATE_COL])

    if metric == "latest":
        idx = valid.groupby(_COUNTRY_COL)[_YEAR_COL].idxmax()
        return valid.loc[idx].set_index(_COUNTRY_COL)[_RATE_COL]

    if metric == "mean":
        return valid.groupby(_COUNTRY_COL)[_RATE_COL].mean()

    if metric == "recent":
        # Mean over each country's 5 most-recent observations
        sorted_v = valid.sort_values([_COUNTRY_COL, _YEAR_COL], ascending=[True, False])
        return sorted_v.groupby(_COUNTRY_COL).head(5).groupby(_COUNTRY_COL)[_RATE_COL].mean()

    if isinstance(metric, int):
        year_df = df[df[_YEAR_COL] == metric].dropna(subset=[_RATE_COL])
        return year_df.set_index(_COUNTRY_COL)[_RATE_COL]

    raise ValueError(
        f"Unknown metric: {metric!r}. Use 'latest', 'mean', 'recent', or an int year."
    )


def _series_to_df(series: pd.Series) -> pd.DataFrame:
    """Convert _per_country_metric output to a two-column DataFrame unambiguously."""
    return pd.DataFrame({_COUNTRY_COL: series.index, _RATE_COL: series.values})


# ─────────────────────────────────────────────────────────────────────────────
# Rankings
# ─────────────────────────────────────────────────────────────────────────────

def rank_all_countries(
    df: pd.DataFrame,
    metric: str | int = "mean",
) -> pd.DataFrame:
    """
    Rank all countries by completion rate.

    Parameters
    ----------
    df     : long-format DataFrame (Country Code, year, completion_rate)
    metric : "latest", "mean", "recent", or an int year

    Returns
    -------
    DataFrame sorted descending with columns:
        rank, Country Code, Country Name, completion_rate[, year]

    Notes
    -----
    When metric="latest" each country is evaluated at its own most-recent year,
    so rankings are not from a single shared year.  The "year" column makes the
    reference year explicit for every row.
    """
    nm = _name_map(df)
    rates = _series_to_df(_per_country_metric(df, metric))
    rates[_NAME_COL] = rates[_COUNTRY_COL].map(nm)
    rates[_RATE_COL] = rates[_RATE_COL].round(2)

    result = (
        rates.dropna(subset=[_RATE_COL])
        .sort_values(_RATE_COL, ascending=False)
        .reset_index(drop=True)
    )
    result.insert(0, "rank", result.index + 1)

    # Attach reference year for "latest" and int metrics
    if metric == "latest":
        valid = df.dropna(subset=[_RATE_COL])
        year_ref = (
            valid.loc[valid.groupby(_COUNTRY_COL)[_YEAR_COL].idxmax()]
            .set_index(_COUNTRY_COL)[_YEAR_COL]
        )
        result["year"] = result[_COUNTRY_COL].map(year_ref).astype("Int64")
    elif isinstance(metric, int):
        result["year"] = metric

    cols = ["rank", _COUNTRY_COL, _NAME_COL, _RATE_COL]
    if "year" in result.columns:
        cols.append("year")

    logger.info("rank_all_countries: %d countries (metric=%s)", len(result), metric)
    return result[cols]


def top_countries(
    df: pd.DataFrame,
    n: int = 10,
    metric: str | int = "latest",
) -> pd.DataFrame:
    """Top *n* countries by completion rate (default metric: most recent year)."""
    return rank_all_countries(df, metric=metric).head(n)


def bottom_countries(
    df: pd.DataFrame,
    n: int = 10,
    metric: str | int = "latest",
) -> pd.DataFrame:
    """Bottom *n* countries by completion rate."""
    ranked = rank_all_countries(df, metric=metric)
    return ranked.tail(n).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Country comparison & profile
# ─────────────────────────────────────────────────────────────────────────────

def compare_countries(
    df: pd.DataFrame,
    country_codes: list[str],
) -> pd.DataFrame:
    """
    Long-format DataFrame filtered to the given countries.

    *country_codes* may contain 3-letter ISO codes ("VNM") or partial Country
    Names ("Vietnam") — see _resolve_codes for matching behaviour.
    """
    codes = _resolve_codes(df, country_codes)
    if not codes:
        raise ValueError(f"No valid countries matched from: {country_codes}")
    result = df[df[_COUNTRY_COL].isin(codes)].sort_values([_COUNTRY_COL, _YEAR_COL]).copy()
    logger.info("compare_countries: %d countries, %d rows", len(codes), len(result))
    return result


def country_profile(df: pd.DataFrame, country_code: str) -> dict:
    """
    Summary statistics for a single country.

    Returns
    -------
    dict with keys:
        code, name, n_obs, first_year, last_year,
        mean, std, latest_value, latest_year, direction
    direction is "improving" / "stable" / "declining" from a linear OLS slope.
    """
    grp = (
        df[df[_COUNTRY_COL] == country_code]
        .dropna(subset=[_RATE_COL])
        .sort_values(_YEAR_COL)
    )
    if grp.empty:
        logger.warning("country_profile: no data for '%s'", country_code)
        return {"code": country_code, "name": None, "n_obs": 0}

    first, last = grp.iloc[0], grp.iloc[-1]
    name = grp[_NAME_COL].iloc[0] if _NAME_COL in grp.columns else country_code

    direction = "insufficient data"
    if len(grp) >= 3:
        slope = float(np.polyfit(grp[_YEAR_COL].values, grp[_RATE_COL].values, 1)[0])
        if slope > 0.2:
            direction = "improving"
        elif slope < -0.2:
            direction = "declining"
        else:
            direction = "stable"

    return {
        "code": country_code,
        "name": name,
        "n_obs": int(len(grp)),
        "first_year": int(first[_YEAR_COL]),
        "last_year": int(last[_YEAR_COL]),
        "mean": round(float(grp[_RATE_COL].mean()), 2),
        "std": round(float(grp[_RATE_COL].std()), 2),
        "latest_value": round(float(last[_RATE_COL]), 2),
        "latest_year": int(last[_YEAR_COL]),
        "direction": direction,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Regional analysis
# ─────────────────────────────────────────────────────────────────────────────

def regional_summary(df: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """
    Summary statistics per World Bank region, pooled over all years.

    Returns
    -------
    DataFrame sorted by mean descending with columns:
        Region, n_countries, n_obs, mean, median, std, min, max

    Notes
    -----
    Aggregates all available country-year observations within each region —
    not just the latest year.  This gives a wider distribution view but
    mixes different time periods.
    """
    merged = _add_metadata(df, metadata).dropna(subset=[_REGION_COL, _RATE_COL])
    agg = (
        merged.groupby(_REGION_COL)
        .agg(
            n_countries=(_COUNTRY_COL, "nunique"),
            n_obs=(_RATE_COL, "count"),
            mean=(_RATE_COL, "mean"),
            median=(_RATE_COL, "median"),
            std=(_RATE_COL, "std"),
            min=(_RATE_COL, "min"),
            max=(_RATE_COL, "max"),
        )
        .round(2)
        .sort_values("mean", ascending=False)
        .reset_index()
    )
    logger.info("regional_summary: %d regions", len(agg))
    return agg


def regional_rankings(
    df: pd.DataFrame,
    metadata: pd.DataFrame,
    n: int = 3,
    metric: str | int = "mean",
) -> pd.DataFrame:
    """
    Top-n and bottom-n countries by completion rate within each region.

    Parameters
    ----------
    n      : leaders and laggards to return per region
    metric : passed to _per_country_metric (default "mean" for stability)

    Returns
    -------
    DataFrame with columns:
        group ("top" | "bottom"), rank_in_region, Region,
        Country Code, Country Name, completion_rate

    Notes
    -----
    For regions with fewer than 2n countries, actual_n is halved to avoid
    the same country appearing in both the top and bottom groups.
    """
    merged = _add_metadata(df, metadata).dropna(subset=[_REGION_COL])
    nm = _name_map(df)
    records: list[pd.DataFrame] = []

    for region, grp in merged.groupby(_REGION_COL):
        rates = _series_to_df(_per_country_metric(grp, metric))
        rates[_NAME_COL] = rates[_COUNTRY_COL].map(nm)
        rates[_RATE_COL] = rates[_RATE_COL].round(2)
        rates = (
            rates.dropna(subset=[_RATE_COL])
            .sort_values(_RATE_COL, ascending=False)
            .reset_index(drop=True)
        )
        actual_n = min(n, max(1, len(rates) // 2))

        top_df = rates.head(actual_n).copy()
        top_df.insert(0, "group", "top")
        top_df.insert(1, "rank_in_region", range(1, actual_n + 1))
        top_df.insert(2, _REGION_COL, region)

        bot_df = rates.tail(actual_n).copy()
        bot_df.insert(0, "group", "bottom")
        bot_df.insert(1, "rank_in_region", range(1, actual_n + 1))
        bot_df.insert(2, _REGION_COL, region)

        records.extend([top_df, bot_df])

    result = pd.concat(records, ignore_index=True)
    logger.info(
        "regional_rankings: %d regions, %d rows (n=%d, metric=%s)",
        merged[_REGION_COL].nunique(), len(result), n, metric,
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Visualisations
# ─────────────────────────────────────────────────────────────────────────────

def visualize_top_bottom(
    df: pd.DataFrame,
    n: int = 10,
    metric: str | int = "latest",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """
    Two-panel horizontal bar chart: top-n countries (blue) and bottom-n (red).

    The 100% reference line is drawn on both panels — it is the natural
    threshold for this indicator (gross intake ratio).
    """
    ranking = rank_all_countries(df, metric=metric)
    top = ranking.head(n).sort_values(_RATE_COL, ascending=True)
    bot = ranking.tail(n).sort_values(_RATE_COL, ascending=True)

    if figsize is None:
        figsize = (14, max(5, n * 0.5))

    metric_label = str(metric) if isinstance(metric, int) else metric

    with sns.axes_style(_STYLE):
        fig, (ax_top, ax_bot) = plt.subplots(1, 2, figsize=figsize)
        fig.suptitle(
            f"Primary Completion Rate — Top & Bottom {n} Countries  [{metric_label}]",
            fontsize=13, fontweight="bold",
        )

        for ax, data, color, title in (
            (ax_top, top, "steelblue", f"Top {n}"),
            (ax_bot, bot, "tomato",    f"Bottom {n}"),
        ):
            ax.barh(data[_NAME_COL], data[_RATE_COL], color=color, alpha=0.85)
            ax.axvline(100, color="gray", linestyle="--", linewidth=0.9, alpha=0.6)
            ax.set_xlabel("Completion Rate (%)")
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.3, axis="x")
            # Per-bar value labels
            for rect, val in zip(ax.patches, data[_RATE_COL].values):
                ax.text(
                    rect.get_width() + 0.5,
                    rect.get_y() + rect.get_height() / 2,
                    f"{val:.1f}",
                    va="center", fontsize=7.5,
                )

    fig.tight_layout()
    return fig


def visualize_country_comparison(
    df: pd.DataFrame,
    country_codes: list[str],
    figsize: tuple[float, float] = (12, 6),
) -> plt.Figure:
    """
    Multi-line time series for selected countries.

    *country_codes* may contain Country Codes or partial Country Names.
    A dashed line marks the 100% threshold.
    """
    filtered = compare_countries(df, country_codes)
    codes = filtered[_COUNTRY_COL].unique()
    nm = _name_map(filtered)
    palette = sns.color_palette("tab10", n_colors=len(codes))

    with sns.axes_style(_STYLE):
        fig, ax = plt.subplots(figsize=figsize)
        for code, color in zip(codes, palette):
            grp = filtered[filtered[_COUNTRY_COL] == code].sort_values(_YEAR_COL)
            ax.plot(
                grp[_YEAR_COL], grp[_RATE_COL],
                linewidth=2, marker="o", markersize=3,
                color=color, label=nm.get(code, code),
            )

        ax.axhline(
            100, color="gray", linestyle="--", linewidth=1.2, alpha=0.7,
            label="100% threshold",
        )
        ax.set_xlabel("Year")
        ax.set_ylabel("Completion Rate (%)")
        display_names = [nm.get(c, c) for c in _resolve_codes(df, country_codes)]
        ax.set_title(
            "Primary Completion Rate: " + " vs ".join(display_names),
            fontsize=12, fontweight="bold",
        )
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    return fig


def visualize_regional_summary(
    df: pd.DataFrame,
    metadata: pd.DataFrame,
    figsize: tuple[float, float] = (12, 7),
) -> plt.Figure:
    """
    Horizontal box plots of completion rate per World Bank region, sorted by median.
    """
    merged = _add_metadata(df, metadata).dropna(subset=[_REGION_COL, _RATE_COL])
    region_order = (
        merged.groupby(_REGION_COL)[_RATE_COL]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    with sns.axes_style(_STYLE):
        fig, ax = plt.subplots(figsize=figsize)
        sns.boxplot(
            data=merged,
            y=_REGION_COL,
            x=_RATE_COL,
            order=region_order,
            hue=_REGION_COL,
            palette="Set2",
            legend=False,
            ax=ax,
        )
        ax.axvline(100, color="gray", linestyle="--", linewidth=1.2, alpha=0.7)
        ax.set_xlabel("Completion Rate (%)")
        ax.set_ylabel("")
        ax.set_title(
            "Primary Completion Rate Distribution by World Bank Region",
            fontsize=12, fontweight="bold",
        )
        ax.grid(alpha=0.3, axis="x")

    fig.tight_layout()
    return fig


def visualize_regional_rankings(
    df: pd.DataFrame,
    metadata: pd.DataFrame,
    n: int = 3,
    metric: str | int = "mean",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """
    Faceted horizontal bars: top-n (blue) and bottom-n (red) per region.

    Regions are displayed in a 2-column grid sorted by their overall mean
    completion rate (highest region first).
    """
    rr = regional_rankings(df, metadata, n=n, metric=metric)

    # Sort regions by mean so the layout goes highest → lowest
    reg_means = (
        regional_summary(df, metadata)
        .set_index(_REGION_COL)["mean"]
    )
    regions = [r for r in reg_means.index if r in rr[_REGION_COL].unique()]
    n_regions = len(regions)

    n_cols = 2
    n_rows = math.ceil(n_regions / n_cols)
    if figsize is None:
        figsize = (14, n_rows * 4)

    with sns.axes_style(_STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes_flat = axes.flatten() if n_regions > 1 else [axes]
        fig.suptitle(
            f"Primary Completion Rate — Top & Bottom {n} per Region  [{metric}]",
            fontsize=13, fontweight="bold",
        )

        for ax, region in zip(axes_flat, regions):
            region_df = rr[rr[_REGION_COL] == region].copy()
            top_df = region_df[region_df["group"] == "top"].sort_values(_RATE_COL)
            bot_df = region_df[region_df["group"] == "bottom"].sort_values(_RATE_COL)
            combined = pd.concat([bot_df, top_df])
            colors = ["tomato" if g == "bottom" else "steelblue" for g in combined["group"]]

            ax.barh(combined[_NAME_COL], combined[_RATE_COL], color=colors, alpha=0.85)
            ax.axvline(100, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
            ax.set_title(region, fontsize=9, fontweight="bold")
            ax.set_xlabel("Completion Rate (%)")
            ax.grid(alpha=0.3, axis="x")

        for ax in axes_flat[n_regions:]:
            ax.set_visible(False)

    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def analyze(
    filepath: str | Path,
    metadata_path: str | Path,
    compare_codes: list[str] | None = None,
    n_top: int = 10,
    metric: str | int = "latest",
) -> dict:
    """
    Full country analysis pipeline.

    Parameters
    ----------
    filepath      : path to the raw World Bank CSV
    metadata_path : path to the Metadata_Country CSV
    compare_codes : Country Codes or Names to compare; defaults to
                    ["VNM", "THA", "IDN"] (Vietnam, Thailand, Indonesia)
    n_top         : number of countries in top/bottom rankings
    metric        : ranking metric — "latest", "mean", "recent", or int year

    Returns
    -------
    dict with keys:
        ranking           : DataFrame — full country ranking
        top_n             : DataFrame — top n_top countries
        bottom_n          : DataFrame — bottom n_top countries
        regional_summary  : DataFrame — per-region aggregates
        regional_rankings : DataFrame — top-3 / bottom-3 per region
        comparison_df     : long DataFrame — filtered to compare_codes
        figs              : dict[str, plt.Figure]
    """
    logger.info("analyze: loading %s", filepath)
    df_all = _load_long(filepath)
    metadata = _load_metadata(metadata_path)
    df = _filter_countries(df_all, metadata)

    ranking = rank_all_countries(df, metric=metric)
    top_n = ranking.head(n_top)
    bottom_n = ranking.tail(n_top).reset_index(drop=True)

    reg_summary = regional_summary(df, metadata)
    reg_rankings = regional_rankings(df, metadata, n=3)

    codes_to_compare = compare_codes if compare_codes is not None else ["VNM", "THA", "IDN"]
    comparison_df = compare_countries(df, codes_to_compare)

    figs = {
        "top_bottom": visualize_top_bottom(df, n=n_top, metric=metric),
        "comparison": visualize_country_comparison(df, codes_to_compare),
        "regional_summary": visualize_regional_summary(df, metadata),
        "regional_rankings": visualize_regional_rankings(df, metadata),
    }

    return {
        "ranking": ranking,
        "top_n": top_n,
        "bottom_n": bottom_n,
        "regional_summary": reg_summary,
        "regional_rankings": reg_rankings,
        "comparison_df": comparison_df,
        "figs": figs,
    }


def print_report(results: dict) -> None:
    """Print a human-readable summary of the country analysis."""
    ranking = results["ranking"]
    reg = results["regional_summary"]

    print("=" * 64)
    print("COUNTRY ANALYSIS — Primary Completion Rate (Female)")
    print("=" * 64)

    print(f"\n[OVERVIEW]")
    print(f"  Countries analysed : {len(ranking)}")
    print(f"  Global mean        : {ranking[_RATE_COL].mean():.1f}%")

    print(f"\n[TOP {len(results['top_n'])} COUNTRIES]")
    for _, row in results["top_n"].iterrows():
        yr = f"  (yr {int(row['year'])})" if "year" in row.index and pd.notna(row["year"]) else ""
        print(f"  #{int(row['rank']):<3d} {row[_NAME_COL]:<38s}  {row[_RATE_COL]:5.1f}%{yr}")

    print(f"\n[BOTTOM {len(results['bottom_n'])} COUNTRIES]")
    for _, row in results["bottom_n"].iterrows():
        yr = f"  (yr {int(row['year'])})" if "year" in row.index and pd.notna(row["year"]) else ""
        print(f"  #{int(row['rank']):<3d} {row[_NAME_COL]:<38s}  {row[_RATE_COL]:5.1f}%{yr}")

    print(f"\n[REGIONAL AVERAGES]")
    for _, row in reg.iterrows():
        print(
            f"  {row[_REGION_COL]:<42s}  "
            f"mean={row['mean']:5.1f}%  median={row['median']:5.1f}%  "
            f"n_countries={row['n_countries']}"
        )

    print(f"\n[COUNTRY COMPARISON]")
    cdf = results["comparison_df"]
    for code in cdf[_COUNTRY_COL].unique():
        p = country_profile(cdf, code)
        if p["n_obs"] == 0:
            continue
        print(
            f"  {p['name']:<38s}  "
            f"latest={p['latest_value']:5.1f}% ({p['latest_year']})  "
            f"trend={p['direction']}"
        )

    print("=" * 64)
