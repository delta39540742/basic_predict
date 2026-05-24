import logging

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

_RATE_COL = "completion_rate"
_COUNTRY_COL = "Country Code"
_YEAR_COL = "year"


def count_missing(df: pd.DataFrame, col: str = _RATE_COL) -> dict:
    """Return overall missing value summary for *col*."""
    total = len(df)
    n_missing = int(df[col].isna().sum())
    pct = round(100 * n_missing / total, 2) if total else 0.0
    summary = {
        "total_rows": total,
        "missing": n_missing,
        "present": total - n_missing,
        "missing_pct": pct,
    }
    logger.info("Missing values: %d / %d rows (%.2f%%)", n_missing, total, pct)
    return summary


def missing_by_country(
    df: pd.DataFrame,
    col: str = _RATE_COL,
    country_col: str = _COUNTRY_COL,
) -> pd.DataFrame:
    """Missing counts and rates grouped by country, sorted by missing_pct descending."""
    result = df.groupby(country_col).agg(
        total=(col, "size"),
        missing=(col, lambda s: s.isna().sum()),
    )
    result["present"] = result["total"] - result["missing"]
    result["missing_pct"] = (result["missing"] / result["total"] * 100).round(2)
    result = result.sort_values("missing_pct", ascending=False)

    n_complete = int((result["missing"] == 0).sum())
    n_all_missing = int((result["missing"] == result["total"]).sum())
    logger.info(
        "Countries: %d total, %d fully present, %d fully missing",
        len(result), n_complete, n_all_missing,
    )
    return result


def missing_by_year(
    df: pd.DataFrame,
    col: str = _RATE_COL,
    year_col: str = _YEAR_COL,
) -> pd.DataFrame:
    """Missing counts and rates grouped by year, sorted by year ascending."""
    result = df.groupby(year_col).agg(
        total=(col, "size"),
        missing=(col, lambda s: s.isna().sum()),
    )
    result["present"] = result["total"] - result["missing"]
    result["missing_pct"] = (result["missing"] / result["total"] * 100).round(2)
    result = result.sort_index()

    worst = result["missing_pct"].idxmax()
    best = result["missing_pct"].idxmin()
    logger.info(
        "Year coverage: worst=%s (%.1f%% missing), best=%s (%.1f%% missing)",
        worst, result.loc[worst, "missing_pct"],
        best, result.loc[best, "missing_pct"],
    )
    return result


def visualize_missing(
    df: pd.DataFrame,
    col: str = _RATE_COL,
    country_col: str = _COUNTRY_COL,
    year_col: str = _YEAR_COL,
    max_countries: int = 50,
    figsize: tuple = (18, 12),
) -> plt.Figure:
    """
    3-panel figure:
      - Top:          heatmap country × year (top-N by missing rate; grey=present, red=missing)
      - Bottom-left:  missing % by year
      - Bottom-right: top-20 countries by missing %

    Returns the Figure; caller calls fig.savefig() or plt.show().
    """
    by_country = missing_by_country(df, col, country_col)
    by_year = missing_by_year(df, col, year_col)

    top_countries = by_country.head(max_countries).index
    subset = df[df[country_col].isin(top_countries)].copy()
    subset["_missing"] = subset[col].isna().astype(int)
    pivot = subset.pivot_table(
        index=country_col, columns=year_col, values="_missing", aggfunc="max"
    ).reindex(top_countries)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1], hspace=0.5, wspace=0.35)
    ax_heat = fig.add_subplot(gs[0, :])
    ax_year = fig.add_subplot(gs[1, 0])
    ax_ctry = fig.add_subplot(gs[1, 1])

    sns.heatmap(
        pivot,
        ax=ax_heat,
        cmap=["#e8e8e8", "#c0392b"],
        cbar_kws={"label": "Missing", "shrink": 0.5, "ticks": [0, 1]},
        linewidths=0,
        xticklabels=10,
        yticklabels=True,
    )
    ax_heat.set_title(
        f"Missing pattern — top {len(top_countries)} countries by missing rate",
        fontsize=11,
    )
    ax_heat.set_xlabel("Year")
    ax_heat.set_ylabel("Country Code")
    ax_heat.tick_params(axis="x", rotation=45, labelsize=7)
    ax_heat.tick_params(axis="y", labelsize=7)

    ax_year.bar(by_year.index, by_year["missing_pct"], color="#2980b9", width=0.8)
    ax_year.set_title("Missing % by year", fontsize=10)
    ax_year.set_xlabel("Year")
    ax_year.set_ylabel("Missing %")
    ax_year.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax_year.tick_params(axis="x", rotation=45, labelsize=7)

    top20 = by_country.head(20)
    ax_ctry.barh(top20.index[::-1], top20["missing_pct"][::-1], color="#e74c3c")
    ax_ctry.set_title("Top-20 countries by missing %", fontsize=10)
    ax_ctry.set_xlabel("Missing %")
    ax_ctry.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax_ctry.tick_params(axis="y", labelsize=7)

    fig.suptitle(
        "Missing Value Analysis — Primary Completion Rate",
        fontsize=13,
        y=1.02,
    )
    return fig
