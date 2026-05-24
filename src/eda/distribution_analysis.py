"""
Distribution analysis for completion rate and related numeric columns.

Provides:
  summary_stats   — mean, median, std, skewness, quantiles
  plot_histogram  — histogram with KDE overlay and mean/median markers
  plot_boxplot    — boxplot (optionally grouped by a categorical column)
  analyze         — combined DistributionReport: stats + figures + interpretation
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import matplotlib.figure
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

_DEFAULT_COL = "completion_rate"
_STYLE = "whitegrid"


@dataclass
class DistributionReport:
    """Combined result of a distribution analysis run."""

    col: str
    stats: pd.DataFrame                    # one-row table: count, mean, median, std, …
    skewness: float
    interpretation: str                    # plain-language skewness description
    fig_histogram: matplotlib.figure.Figure
    fig_boxplot: matplotlib.figure.Figure


def summary_stats(df: pd.DataFrame, col: str = _DEFAULT_COL) -> pd.DataFrame:
    """
    Compute descriptive statistics for a numeric column.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format DataFrame containing the column.
    col : str
        Name of the numeric column to analyse.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with: count, mean, median, std, min, p25, p75,
        max, skewness.
    """
    s = df[col].dropna()

    return pd.DataFrame([{
        "count":    int(len(s)),
        "mean":     round(s.mean(), 4),
        "median":   round(s.median(), 4),
        "std":      round(s.std(), 4),
        "min":      round(s.min(), 4),
        "p25":      round(s.quantile(0.25), 4),
        "p75":      round(s.quantile(0.75), 4),
        "max":      round(s.max(), 4),
        "skewness": round(float(s.skew()), 4),
    }])


def _interpret_skewness(skew: float) -> str:
    if abs(skew) < 0.5:
        return (
            f"Phân bố gần đối xứng (skewness = {skew:.3f})."
        )
    elif skew > 0:
        return (
            f"Phân bố lệch phải (skewness = {skew:.3f}): "
            "đuôi dài về phía giá trị cao, phần lớn giá trị tập trung ở bên trái."
        )
    else:
        return (
            f"Phân bố lệch trái (skewness = {skew:.3f}): "
            "đuôi dài về phía giá trị thấp, phần lớn giá trị tập trung ở bên phải."
        )


def plot_histogram(
    df: pd.DataFrame,
    col: str = _DEFAULT_COL,
    bins: int | str = "auto",
    title: str | None = None,
    figsize: tuple[float, float] = (10, 5),
) -> matplotlib.figure.Figure:
    """
    Histogram with KDE overlay, mean line (red dashed) and median line (orange).

    Parameters
    ----------
    df : pd.DataFrame
        Long-format DataFrame.
    col : str
        Numeric column to plot.
    bins : int | str
        Bin count or strategy passed to seaborn histplot. "auto" uses the
        Freedman-Diaconis rule and adapts to data range.
    title : str | None
        Custom figure title. Defaults to "{col} — Distribution".
    figsize : tuple[float, float]
        Width × height in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Caller is responsible for show() / savefig() / close().
    """
    s = df[col].dropna()
    skew = float(s.skew())

    with sns.axes_style(_STYLE):
        fig, ax = plt.subplots(figsize=figsize)

        sns.histplot(s, bins=bins, kde=True, ax=ax, color="steelblue", alpha=0.7)

        ax.axvline(
            s.mean(), color="red", linestyle="--", linewidth=1.5,
            label=f"Mean: {s.mean():.2f}",
        )
        ax.axvline(
            s.median(), color="orange", linestyle="-", linewidth=1.5,
            label=f"Median: {s.median():.2f}",
        )

        col_label = col.replace("_", " ").title()
        ax.set_xlabel(col_label)
        ax.set_ylabel("Số lượng")
        ax.set_title(
            title or f"{col_label} — Phân bố (skewness: {skew:.3f})"
        )
        ax.legend()
        fig.tight_layout()

    logger.info(
        "Histogram '%s': mean=%.2f, median=%.2f, skew=%.3f, n=%d",
        col, s.mean(), s.median(), skew, len(s),
    )
    return fig


def plot_boxplot(
    df: pd.DataFrame,
    col: str = _DEFAULT_COL,
    group_by: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (10, 5),
    max_groups: int = 15,
) -> matplotlib.figure.Figure:
    """
    Boxplot for a numeric column, optionally grouped by a categorical column.

    When group_by is set the groups are sorted by median (descending) for
    readability, and truncated to `max_groups` — passing group_by="Country Code"
    (200+ entries) would otherwise produce an unreadable chart.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format DataFrame.
    col : str
        Numeric column to plot.
    group_by : str | None
        Categorical column to split on (e.g. "Region", "IncomeGroup").
        If None, a single global boxplot is drawn.
    title : str | None
        Custom figure title.
    figsize : tuple[float, float]
        Width × height in inches.
    max_groups : int
        Maximum number of groups shown when group_by is set.

    Returns
    -------
    matplotlib.figure.Figure
    """
    col_label = col.replace("_", " ").title()

    with sns.axes_style(_STYLE):
        fig, ax = plt.subplots(figsize=figsize)

        if group_by is None:
            sns.boxplot(x=df[col].dropna(), ax=ax, color="steelblue")
            ax.set_xlabel(col_label)
            ax.set_title(title or f"{col_label} — Boxplot")

        else:
            plot_df = df[[col, group_by]].dropna(subset=[col])

            group_medians = (
                plot_df.groupby(group_by)[col]
                .median()
                .sort_values(ascending=False)
            )
            top_groups = group_medians.index[:max_groups].tolist()
            order = group_medians.loc[top_groups].index.tolist()

            sns.boxplot(
                data=plot_df[plot_df[group_by].isin(top_groups)],
                x=group_by,
                y=col,
                order=order,
                ax=ax,
                palette="Set2",
            )
            group_label = group_by.replace("_", " ").title()
            ax.set_xlabel(group_label)
            ax.set_ylabel(col_label)
            ax.set_title(
                title or f"{col_label} theo {group_label}"
                + (f" (top {max_groups})" if len(group_medians) > max_groups else "")
            )
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

        fig.tight_layout()

    logger.info("Boxplot '%s' (group_by=%s).", col, group_by)
    return fig


def analyze(
    df: pd.DataFrame,
    col: str = _DEFAULT_COL,
    group_by: str | None = None,
    histogram_bins: int | str = "auto",
    boxplot_figsize: tuple[float, float] = (10, 5),
) -> DistributionReport:
    """
    Run full distribution analysis and return a combined DistributionReport.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format DataFrame containing the column to analyse.
        To use group_by (e.g. "Region"), merge the country metadata into df first.
    col : str
        Numeric column to analyse.
    group_by : str | None
        Categorical column for the grouped boxplot.
    histogram_bins : int | str
        Bin specification forwarded to plot_histogram.
    boxplot_figsize : tuple[float, float]
        Figure size for the boxplot (may need to be wider when group_by is set).

    Returns
    -------
    DistributionReport

    Example
    -------
    >>> from src.preprocessing.transformation import transform
    >>> import pandas as pd
    >>> df = transform("data/raw/API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv")
    >>> meta = pd.read_csv(
    ...     "data/raw/Metadata_Country_API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv"
    ... )
    >>> df_with_meta = df.merge(
    ...     meta[["Country Code", "Region", "IncomeGroup"]],
    ...     on="Country Code", how="left",
    ... )
    >>> report = analyze(df_with_meta, col="completion_rate", group_by="Region")
    >>> print(report.interpretation)
    >>> report.fig_histogram.savefig("outputs/histogram_completion_rate.png")
    >>> report.fig_boxplot.savefig("outputs/boxplot_completion_rate_by_region.png")
    """
    stats_df = summary_stats(df, col)
    skew = float(stats_df["skewness"].iloc[0])
    interpretation = _interpret_skewness(skew)

    fig_hist = plot_histogram(df, col=col, bins=histogram_bins)
    fig_box = plot_boxplot(df, col=col, group_by=group_by, figsize=boxplot_figsize)

    logger.info("Phân tích phân bố '%s' hoàn thành. %s", col, interpretation)

    return DistributionReport(
        col=col,
        stats=stats_df,
        skewness=skew,
        interpretation=interpretation,
        fig_histogram=fig_hist,
        fig_boxplot=fig_box,
    )
