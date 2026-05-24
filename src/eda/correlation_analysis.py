"""
Chức năng
Pearson correlation
Spearman correlation
heatmap
Mục tiêu
GDP liên quan education mạnh cỡ nào

"""
from __future__ import annotations

import logging
import warnings
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

logger = logging.getLogger(__name__)

_RATE_COL = "completion_rate"
_COUNTRY_COL = "Country Code"
_YEAR_COL = "year"
_GDP_COL = "gdp_per_capita"

# All economic/social features expected after integration.py merges external datasets.
# If a column is absent from df, it is silently skipped.
_NUMERIC_COLS = [
    _RATE_COL,
    _GDP_COL,
    "unemployment_rate",
    "poverty_rate",
    "inflation_rate",
    "government_spending_pct_gdp",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _select_cols(df: pd.DataFrame, candidates: list) -> list:
    """Return candidates that exist in df and are numeric. Log absent ones at DEBUG."""
    present = [c for c in candidates if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    absent = [c for c in candidates if c not in df.columns]
    if absent:
        logger.debug("Columns absent (skipped): %s", absent)
    return present


def _pairwise_corr_fn(method: str):
    """Return scipy correlation function for the given method name."""
    return stats.pearsonr if method == "pearson" else stats.spearmanr


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_correlation(
    df: pd.DataFrame,
    cols: Optional[list] = None,
    method: str = "pearson",
    min_periods: int = 30,
) -> pd.DataFrame:
    """
    Pairwise correlation matrix.

    Parameters
    ----------
    df          : panel DataFrame (country-year rows)
    cols        : columns to include; defaults to _NUMERIC_COLS present in df
    method      : "pearson" or "spearman"
    min_periods : minimum non-NaN pairs required per cell (NaN otherwise)

    Returns
    -------
    Symmetric correlation matrix; empty DataFrame if fewer than 2 usable columns.
    """
    cols = _select_cols(df, _NUMERIC_COLS if cols is None else cols)
    if len(cols) < 2:
        logger.warning("Need ≥2 numeric columns; found %s", cols)
        return pd.DataFrame()

    corr: pd.DataFrame = df[cols].corr(method=method, min_periods=min_periods, numeric_only=False)  # type: ignore[call-overload]
    logger.info(
        "%s correlation (%dx%d) on %d rows",
        method.capitalize(), len(cols), len(cols), len(df),
    )
    return corr


def pearson_correlation(
    df: pd.DataFrame,
    cols: Optional[list] = None,
    min_periods: int = 30,
) -> pd.DataFrame:
    """
    Pearson (linear) correlation matrix.

    Assumes roughly normal margins. Sensitive to outliers and skewed distributions
    (GDP is log-normal — consider log-transforming before calling this).
    """
    return compute_correlation(df, cols, method="pearson", min_periods=min_periods)


def spearman_correlation(
    df: pd.DataFrame,
    cols: Optional[list] = None,
    min_periods: int = 30,
) -> pd.DataFrame:
    """
    Spearman (rank) correlation matrix.

    Robust to outliers and captures monotone non-linear relationships.
    Preferred for GDP and other heavily skewed economic indicators.
    """
    return compute_correlation(df, cols, method="spearman", min_periods=min_periods)


def cross_section_correlation(
    df: pd.DataFrame,
    cols: Optional[list] = None,
    country_col: str = _COUNTRY_COL,
    method: str = "pearson",
    min_periods: int = 10,
) -> pd.DataFrame:
    """
    Correlate country-level *means* (one point per country, all years averaged).

    Answers: "Do structurally richer countries tend to have higher completion rates?"
    Removes temporal variation; captures between-country structural differences.
    """
    cols = _select_cols(df, _NUMERIC_COLS if cols is None else cols)
    country_means: pd.DataFrame = df.groupby(country_col)[cols].mean()  # type: ignore[assignment]
    logger.info("Cross-sectional correlation on %d countries", len(country_means))
    return compute_correlation(country_means, cols, method=method, min_periods=min_periods)


def compute_pvalue_matrix(
    df: pd.DataFrame,
    cols: Optional[list] = None,
    method: str = "pearson",
) -> pd.DataFrame:
    """
    Compute pairwise p-values (scipy pairwise-complete, so sample size varies per cell).

    The diagonal is 0.0 by convention (perfect self-correlation, not a test).
    """
    cols = _select_cols(df, _NUMERIC_COLS if cols is None else cols)
    corr_fn = _pairwise_corr_fn(method)
    pval = pd.DataFrame(np.nan, index=cols, columns=cols)

    for i, c1 in enumerate(cols):
        pval.loc[c1, c1] = 0.0
        for j, c2 in enumerate(cols):
            if j <= i:
                continue
            valid = df[[c1, c2]].dropna()
            if len(valid) < 3:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, p = corr_fn(valid[c1], valid[c2])
            pval.loc[c1, c2] = p
            pval.loc[c2, c1] = p

    return pval


def correlation_with_target(
    df: pd.DataFrame,
    target_col: str = _RATE_COL,
    feature_cols: Optional[list] = None,
    method: str = "spearman",
) -> pd.Series:
    """
    Correlation of each feature with *target_col*, sorted by absolute value descending.

    Quick ranking: which economic indicator is most associated with completion rate?
    """
    all_cols = _select_cols(df, _NUMERIC_COLS if feature_cols is None else feature_cols)
    features = [c for c in all_cols if c != target_col]

    if not features or target_col not in df.columns:
        logger.warning(
            "Cannot compute target correlations: target=%s features=%s", target_col, features
        )
        return pd.Series(dtype=float)

    corr_matrix = compute_correlation(df, [target_col] + features, method=method)
    if corr_matrix.empty or target_col not in corr_matrix.index:
        return pd.Series(dtype=float)

    target_row: pd.Series = corr_matrix.loc[target_col]  # type: ignore[assignment]
    result: pd.Series = target_row.drop(labels=target_col, errors="ignore").dropna()
    result = result.reindex(result.abs().sort_values(ascending=False).index)  # type: ignore[arg-type]
    for feat, val in result.items():
        logger.info("  %-35s %+.3f (%s)", f"{feat} vs {target_col}:", val, method)
    return result


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "Correlation Matrix",
    pvalue_matrix: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
    figsize: tuple = (10, 8),
) -> Figure:
    """
    Diverging heatmap of a correlation matrix.

    If *pvalue_matrix* is provided, cells where p ≥ alpha receive a '×' annotation
    to flag non-significance.

    Returns the Figure; caller calls fig.savefig() or plt.show().
    """
    if corr_matrix.empty:
        logger.warning("Correlation matrix is empty; returning blank figure.")
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return fig

    # Build annotation array
    annot = corr_matrix.copy().astype(object)
    for r in corr_matrix.index:
        for c in corr_matrix.columns:
            val = f"{corr_matrix.loc[r, c]:.2f}"
            if (
                pvalue_matrix is not None
                and r != c
                and r in pvalue_matrix.index
                and c in pvalue_matrix.columns
            ):
                p = pvalue_matrix.loc[r, c]
                if pd.notna(p) and isinstance(p, (int, float)) and p >= alpha:
                    val += "\n×"
            annot.loc[r, c] = val

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr_matrix,
        ax=ax,
        annot=annot,
        fmt="",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Correlation", "shrink": 0.8},
        square=True,
    )
    ax.set_title(title, fontsize=12, pad=12)
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)

    if pvalue_matrix is not None:
        ax.text(
            1.02, -0.02,
            f"× = p ≥ {alpha} (not significant)",
            transform=ax.transAxes,
            fontsize=7,
            va="top",
        )

    fig.tight_layout()
    return fig


def plot_gdp_vs_completion(
    df: pd.DataFrame,
    rate_col: str = _RATE_COL,
    gdp_col: str = _GDP_COL,
    hue_col: Optional[str] = "Region",
    log_gdp: bool = True,
    figsize: tuple = (10, 6),
) -> Optional[Figure]:
    """
    Scatter plot of GDP per capita vs completion rate with an OLS regression line.

    Uses log₁₀(GDP) by default — standard in development economics; linearises
    the concave relationship between income and educational outcomes.

    Returns None if required columns are absent (graceful degradation before
    integration.py merges GDP data).
    """
    required = [rate_col, gdp_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.warning("plot_gdp_vs_completion: missing columns %s — skipping.", missing)
        return None

    hue_available = hue_col and hue_col in df.columns
    keep_cols = required + ([hue_col] if hue_available else [])
    plot_df = df[keep_cols].dropna(subset=required).copy()

    if log_gdp:
        plot_df[gdp_col] = np.log10(plot_df[gdp_col].clip(lower=1))
        xlabel = "GDP per capita (log₁₀ USD)"
    else:
        xlabel = "GDP per capita (USD)"

    fig, ax = plt.subplots(figsize=figsize)

    if hue_available:
        regions = sorted(plot_df[hue_col].dropna().unique())
        palette = sns.color_palette("tab10", n_colors=len(regions))
        for region, color in zip(regions, palette):
            sub = plot_df[plot_df[hue_col] == region]
            ax.scatter(
                sub[gdp_col], sub[rate_col],
                alpha=0.3, s=8, color=color, label=region, rasterized=True,
            )
        ax.legend(title=hue_col, fontsize=7, markerscale=2, loc="lower right")
    else:
        ax.scatter(
            plot_df[gdp_col], plot_df[rate_col],
            alpha=0.3, s=8, color="#2980b9", rasterized=True,
        )

    valid = plot_df[[gdp_col, rate_col]].dropna()
    if len(valid) >= 3:
        slope, intercept, r_value, p_value, _ = stats.linregress(valid[gdp_col], valid[rate_col])
        x_line = np.linspace(valid[gdp_col].min(), valid[gdp_col].max(), 200)
        ax.plot(
            x_line, slope * x_line + intercept,
            color="#e74c3c", linewidth=1.8, zorder=5,
            label=f"OLS  r = {r_value:.2f},  p = {p_value:.2e}",
        )
        ax.legend(fontsize=8)
        logger.info(
            "GDP vs completion: r=%.3f, p=%.4f, slope=%.4f (n=%d)",
            r_value, p_value, slope, len(valid),
        )

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Primary Completion Rate — Female (%)", fontsize=10)
    ax.set_title("GDP per Capita vs Primary Completion Rate", fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------

def summarize_correlations(
    df: pd.DataFrame,
    cols: Optional[list] = None,
    country_col: str = _COUNTRY_COL,
    target_col: str = _RATE_COL,
) -> dict:
    """
    Run all correlation analyses and return results as a dict.

    Keys
    ----
    pearson_level            Pearson on raw pooled rows
    spearman_level           Spearman on raw pooled rows
    pearson_cross_section    Pearson on per-country means
    spearman_cross_section   Spearman on per-country means
    pearson_target           Series: Pearson of each feature with target_col
    spearman_target          Series: Spearman of each feature with target_col
    """
    out: dict = {}

    out["pearson_level"] = pearson_correlation(df, cols)
    out["spearman_level"] = spearman_correlation(df, cols)

    try:
        out["pearson_cross_section"] = cross_section_correlation(
            df, cols, country_col, method="pearson"
        )
        out["spearman_cross_section"] = cross_section_correlation(
            df, cols, country_col, method="spearman"
        )
    except Exception as exc:
        logger.warning("Cross-sectional correlation failed: %s", exc)
        out["pearson_cross_section"] = pd.DataFrame()
        out["spearman_cross_section"] = pd.DataFrame()

    out["pearson_target"] = correlation_with_target(
        df, target_col, feature_cols=cols, method="pearson"
    )
    out["spearman_target"] = correlation_with_target(
        df, target_col, feature_cols=cols, method="spearman"
    )

    return out
