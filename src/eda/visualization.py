"""
Plotting helpers, chart templates, and map visualization for the
elementary school completion rate project.

Functional groups
-----------------
1. Style helpers   – apply_default_style, make_figure, add_source_note, save_figure
2. Chart templates – reusable figure factories consumed by other EDA modules
3. Map visualization – world choropleth maps (requires geopandas)
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# ── Column constants (shared with other EDA modules) ──────────────────────────

_RATE_COL         = "completion_rate"
_COUNTRY_COL      = "Country Code"
_COUNTRY_NAME_COL = "Country Name"
_YEAR_COL         = "year"
_REGION_COL       = "Region"
_INCOME_COL       = "IncomeGroup"

# ── Colour palettes ────────────────────────────────────────────────────────────

#: World Bank region → hex colour
REGION_COLORS: dict[str, str] = {
    "East Asia & Pacific":        "#1f77b4",
    "Europe & Central Asia":      "#ff7f0e",
    "Latin America & Caribbean":  "#2ca02c",
    "Middle East & North Africa": "#d62728",
    "North America":              "#9467bd",
    "South Asia":                 "#8c564b",
    "Sub-Saharan Africa":         "#e377c2",
}

#: World Bank income group → hex colour (traffic-light: red=low … blue=high)
INCOME_COLORS: dict[str, str] = {
    "Low income":          "#d62728",
    "Lower middle income": "#ff7f0e",
    "Upper middle income": "#2ca02c",
    "High income":         "#1f77b4",
}

DIVERGING_PALETTE  = "RdYlGn"   # red=low, green=high – completion rates
SEQUENTIAL_PALETTE = "YlOrRd"   # yellow→red – counts / density


# ══════════════════════════════════════════════════════════════════════════════
# 1. Style helpers
# ══════════════════════════════════════════════════════════════════════════════

def apply_default_style() -> None:
    """Apply a consistent matplotlib/seaborn theme across all project figures."""
    sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
    plt.rcParams.update({
        "figure.dpi":        120,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "grid.alpha":        0.4,
        "lines.linewidth":   1.8,
    })


def make_figure(
    nrows: int = 1,
    ncols: int = 1,
    width: float = 10.0,
    height: float = 6.0,
    tight: bool = True,
) -> tuple[plt.Figure, plt.Axes | np.ndarray]:
    """
    Create a pre-styled figure.

    Total size is (width*ncols) × (height*nrows) inches.
    Returns (fig, axes) where axes is a single Axes for 1×1 grids,
    otherwise an ndarray shaped (nrows, ncols).
    """
    apply_default_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows))
    if tight:
        fig.tight_layout(pad=2.5)
    return fig, axes


def add_source_note(fig: plt.Figure, source: str = "World Bank Open Data") -> None:
    """Stamp a small italic data-source line at the bottom-right of *fig*."""
    fig.text(
        0.99, 0.01, f"Source: {source}",
        ha="right", va="bottom", fontsize=7, color="gray", style="italic",
    )


def save_figure(
    fig: plt.Figure,
    filename: str,
    output_dir: str | Path = "outputs/reports",
) -> Path:
    """
    Save *fig* as a PNG inside *output_dir* (created if absent).
    Returns the resolved absolute path of the written file.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (filename if filename.endswith(".png") else f"{filename}.png")
    fig.savefig(dest, bbox_inches="tight", dpi=150)
    logger.info("Saved figure → %s", dest.resolve())
    return dest


# ══════════════════════════════════════════════════════════════════════════════
# 2. Chart templates
# ══════════════════════════════════════════════════════════════════════════════

def plot_time_series(
    df: pd.DataFrame,
    x_col: str = _YEAR_COL,
    y_col: str = _RATE_COL,
    group_col: Optional[str] = None,
    title: str = "Completion Rate Over Time",
    ylabel: str = "Completion Rate (%)",
    color_map: Optional[dict[str, str]] = None,
    confidence: bool = False,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Line chart template for time-series data.

    Parameters
    ----------
    group_col  : column used to split into separate lines (e.g. Region)
    color_map  : {group_label: hex_color} — falls back to seaborn palette
    confidence : when *group_col* is None, shade a 95 % CI band around the mean
    ax         : draw into an existing Axes; creates a new figure if None
    """
    if ax is None:
        fig, ax = make_figure(width=12, height=5)
    else:
        fig = ax.get_figure()

    if group_col and group_col in df.columns:
        cmap = color_map or {}
        for g in sorted(df[group_col].dropna().unique()):
            sub  = df[df[group_col] == g].groupby(x_col)[y_col].mean()
            ax.plot(sub.index, sub.values, label=str(g),
                    color=cmap.get(str(g)), linewidth=1.8)
        ax.legend(fontsize=8, loc="best", framealpha=0.7)
    else:
        grp  = df.groupby(x_col)[y_col]
        mean = grp.mean()
        ax.plot(mean.index, mean.values, linewidth=2, color="#1f77b4")
        if confidence:
            n, std = grp.count(), grp.std()
            se = std / np.sqrt(n)
            ax.fill_between(
                mean.index, mean - 1.96 * se, mean + 1.96 * se,
                alpha=0.18, color="#1f77b4", label="95 % CI",
            )
            ax.legend(fontsize=9)

    ax.set_title(title, fontsize=13, pad=8)
    ax.set_xlabel(x_col.capitalize(), fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    add_source_note(fig)
    return fig


def plot_ranked_bar(
    series: pd.Series,
    title: str = "Country Rankings",
    xlabel: str = "Completion Rate (%)",
    top_n: int = 15,
    color: str = "#4878d0",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Horizontal ranked bar chart (largest value shown at the top).

    Pass a Series already sorted in the desired order; the first *top_n*
    entries are displayed.

    Example
    -------
    >>> ranked = df.groupby("Country Name")[_RATE_COL].mean().sort_values(ascending=False)
    >>> fig = plot_ranked_bar(ranked, title="Top 15 countries")
    """
    data = series.head(top_n)
    if ax is None:
        fig, ax = make_figure(width=9, height=max(4.0, top_n * 0.45))
    else:
        fig = ax.get_figure()

    bars = ax.barh(
        data.index[::-1], data.values[::-1],
        color=color, edgecolor="white", height=0.65,
    )
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=8)
    ax.set_title(title, fontsize=13, pad=8)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.margins(x=0.14)
    add_source_note(fig)
    return fig


def plot_distribution(
    values: pd.Series,
    title: str = "Completion Rate Distribution",
    xlabel: str = "Completion Rate (%)",
    bins: int = 30,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Histogram + KDE with mean and median reference lines."""
    if ax is None:
        fig, ax = make_figure(width=9, height=5)
    else:
        fig = ax.get_figure()

    clean = values.dropna()
    ax.hist(
        clean, bins=bins, density=True, alpha=0.55,
        color="#4878d0", edgecolor="white", label="Histogram",
    )
    clean.plot.kde(ax=ax, color="#1a3f8a", linewidth=2, label="KDE")
    ax.axvline(
        clean.mean(), color="#e41a1c", linestyle="--", linewidth=1.5,
        label=f"Mean {clean.mean():.1f}%",
    )
    ax.axvline(
        clean.median(), color="#ff7f00", linestyle=":", linewidth=1.5,
        label=f"Median {clean.median():.1f}%",
    )
    ax.set_title(title, fontsize=13, pad=8)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.legend(fontsize=9)
    add_source_note(fig)
    return fig


def plot_grouped_boxplot(
    df: pd.DataFrame,
    group_col: str,
    value_col: str = _RATE_COL,
    title: str = "Distribution by Group",
    ylabel: str = "Completion Rate (%)",
    palette: Optional[dict[str, str]] = None,
    order: Optional[Sequence[str]] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Boxplot split by a categorical grouping (e.g. Region or IncomeGroup)."""
    if ax is None:
        n = df[group_col].nunique()
        fig, ax = make_figure(width=max(8.0, n * 1.5), height=5)
    else:
        fig = ax.get_figure()

    sns.boxplot(
        data=df, x=group_col, y=value_col, ax=ax,
        palette=palette, order=order, width=0.55,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
    )
    ax.set_title(title, fontsize=13, pad=8)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.tick_params(axis="x", rotation=20)
    add_source_note(fig)
    return fig


def plot_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str = _RATE_COL,
    hue_col: Optional[str] = None,
    title: str = "Scatter Plot",
    xlabel: Optional[str] = None,
    ylabel: str = "Completion Rate (%)",
    log_x: bool = False,
    reg_line: bool = True,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Scatter plot with an optional OLS regression line.

    Set *log_x=True* for GDP-style predictors that span several orders of
    magnitude; values ≤ 0 are dropped before the log transform.
    """
    if ax is None:
        fig, ax = make_figure(width=9, height=6)
    else:
        fig = ax.get_figure()

    cols = [x_col, y_col] + ([hue_col] if hue_col else [])
    plot_df = df[cols].dropna().copy()
    x_label = xlabel or x_col

    if log_x:
        plot_df = plot_df[plot_df[x_col] > 0]
        plot_df[x_col] = np.log10(plot_df[x_col])
        x_label = f"log₁₀({xlabel or x_col})"

    sns.scatterplot(
        data=plot_df, x=x_col, y=y_col, hue=hue_col,
        ax=ax, alpha=0.5, s=28, edgecolor="none",
    )
    if reg_line:
        sns.regplot(
            data=plot_df, x=x_col, y=y_col, ax=ax,
            scatter=False, color="#e41a1c",
            line_kws={"linewidth": 1.8},
        )

    ax.set_title(title, fontsize=13, pad=8)
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    add_source_note(fig)
    return fig


def plot_heatmap(
    matrix: pd.DataFrame,
    title: str = "Heatmap",
    fmt: str = ".2f",
    cmap: str = "coolwarm",
    center: float = 0.0,
    annot: bool = True,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Annotated square heatmap for correlation matrices, confusion matrices, etc.

    Figure size is computed automatically from the number of rows/columns.
    """
    n = len(matrix)
    if ax is None:
        size = max(6.0, n * 0.75)
        fig, ax = make_figure(width=size, height=size * 0.9)
    else:
        fig = ax.get_figure()

    sns.heatmap(
        matrix, ax=ax, annot=annot, fmt=fmt,
        cmap=cmap, center=center,
        linewidths=0.5, linecolor="white",
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(title, fontsize=13, pad=8)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    add_source_note(fig)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 3. Map visualization
# ══════════════════════════════════════════════════════════════════════════════

def _load_world_geodf():  # -> gpd.GeoDataFrame
    """
    Load Natural Earth 110 m country polygons as a GeoDataFrame.

    Two strategies are attempted in order so the function works across
    different geopandas versions:

    A. geopandas < 1.0  : bundled ``naturalearth_lowres`` dataset
       (geopandas 1.0 raises a DeprecationWarning but the call still works)
    B. geopandas >= 1.0 : bundled dataset removed; delegates to cartopy
       which manages the shapefile download and caching locally.
       Requires:  pip install cartopy

    The returned GeoDataFrame always has an ``iso_a3`` column for merging
    with World Bank country codes.
    """
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError(
            "geopandas is required for map visualizations.\n"
            "Install with:  pip install geopandas"
        ) from exc

    # Strategy A – bundled dataset (geopandas < 1.0, deprecated in 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            return gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
        except AttributeError:
            pass  # gpd.datasets removed in geopandas >= 1.0

    # Strategy B – cartopy-managed Natural Earth (geopandas >= 1.0)
    try:
        import cartopy.io.shapereader as shpreader
        shp = shpreader.natural_earth(
            resolution="110m", category="cultural", name="admin_0_countries"
        )
        world = gpd.read_file(shp)
        # Full admin_0 dataset uses ISO_A3 (uppercase); normalise to iso_a3
        iso_col = next(
            (c for c in world.columns if c.upper() == "ISO_A3"), None
        )
        if iso_col and iso_col != "iso_a3":
            world = world.rename(columns={iso_col: "iso_a3"})
        return world
    except ImportError:
        pass

    raise RuntimeError(
        "Cannot load world map boundaries for geopandas >= 1.0.\n"
        "Fix with one of:\n"
        "  pip install cartopy            # recommended\n"
        "  pip install 'geopandas<1.0'   # downgrade geopandas\n"
    )


def plot_world_choropleth(
    df: pd.DataFrame,
    value_col: str = _RATE_COL,
    country_col: str = _COUNTRY_COL,
    title: str = "Primary Completion Rate, Female (%)",
    cmap: str = DIVERGING_PALETTE,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    year: Optional[int] = None,
    agg_fn: str = "mean",
) -> plt.Figure:
    """
    World choropleth map coloured by *value_col* per ISO-3 country code.

    Parameters
    ----------
    df         : long-format DataFrame (one row per country-year)
    country_col: ISO-3 country code column; must match Natural Earth ``iso_a3``
    year       : restrict *df* to this year before aggregating; None → all years
    agg_fn     : aggregation applied when *year* is None ("mean", "median", …)
    vmin/vmax  : colour scale bounds; defaults to 2nd/98th percentile of data
    cmap       : matplotlib colourmap — "RdYlGn" encodes low=red, high=green

    Requirements
    ------------
    geopandas  : pip install geopandas
    geopandas >= 1.0 also needs cartopy: pip install cartopy

    Notes
    -----
    Some ISO-3 codes in Natural Earth differ from World Bank codes (Kosovo
    "XKX", French overseas territories, etc.) and will appear grey ("No data").
    """
    world = _load_world_geodf()

    src = df[df[_YEAR_COL] == year] if year is not None else df
    agg = getattr(src.groupby(country_col)[value_col], agg_fn)().reset_index()
    agg.columns = ["iso_a3", "value"]
    merged = world.merge(agg, on="iso_a3", how="left")

    _vmin = vmin if vmin is not None else agg["value"].quantile(0.02)
    _vmax = vmax if vmax is not None else agg["value"].quantile(0.98)
    suffix = f" ({year})" if year is not None else f" ({agg_fn} across all years)"

    apply_default_style()
    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    merged.plot(
        column="value", cmap=cmap, ax=ax,
        missing_kwds={"color": "#d9d9d9", "label": "No data"},
        vmin=_vmin, vmax=_vmax,
        edgecolor="white", linewidth=0.3,
        legend=True,
        legend_kwds={
            "label":       "Completion Rate (%)",
            "orientation": "horizontal",
            "shrink":      0.55,
            "pad":         0.02,
        },
    )
    ax.set_title(title + suffix, fontsize=14, pad=10)
    ax.set_axis_off()
    add_source_note(fig)
    fig.tight_layout()
    logger.info("Choropleth rendered: year=%s, agg=%s", year, agg_fn)
    return fig


def plot_choropleth_panel(
    df: pd.DataFrame,
    years: Sequence[int],
    value_col: str = _RATE_COL,
    country_col: str = _COUNTRY_COL,
    title: str = "Completion Rate — Geographic Snapshots",
    cmap: str = DIVERGING_PALETTE,
) -> plt.Figure:
    """
    Side-by-side choropleth panels, one per year in *years*.

    All panels share the same colour scale so temporal change is directly
    comparable.  Recommended: pass 2–4 snapshot years (e.g. 1990, 2000,
    2010, 2020).  More than 4 panels render but may become hard to read.

    Requirements
    ------------
    Same as plot_world_choropleth (geopandas + optional cartopy).
    """
    world = _load_world_geodf()

    n     = len(years)
    ncols = min(n, 2)
    nrows = (n + 1) // 2

    # Shared colour scale across all selected years for visual comparability
    mask  = df[_YEAR_COL].isin(years)
    _vmin = df.loc[mask, value_col].quantile(0.02)
    _vmax = df.loc[mask, value_col].quantile(0.98)

    apply_default_style()
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(11 * ncols, 5.5 * nrows),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    for i, yr in enumerate(years):
        ax  = axes_flat[i]
        agg = (
            df[df[_YEAR_COL] == yr]
            .groupby(country_col)[value_col]
            .mean()
            .reset_index()
        )
        agg.columns = ["iso_a3", "value"]
        merged = world.merge(agg, on="iso_a3", how="left")
        merged.plot(
            column="value", cmap=cmap, ax=ax,
            missing_kwds={"color": "#d9d9d9"},
            vmin=_vmin, vmax=_vmax,
            edgecolor="white", linewidth=0.3,
            legend=(i == 0),
            legend_kwds={
                "label":       "Completion Rate (%)",
                "orientation": "vertical",
                "shrink":      0.6,
            },
        )
        ax.set_title(str(yr), fontsize=12, pad=4)
        ax.set_axis_off()

    # Hide unused subplot cells when n is odd and layout has an empty slot
    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(title, fontsize=15, y=1.02)
    add_source_note(fig)
    fig.tight_layout()
    return fig
