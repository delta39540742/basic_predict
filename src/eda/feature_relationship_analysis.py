"""
Phân tích mối quan hệ giữa các feature và tỷ lệ hoàn thành tiểu học nữ.

Cung cấp:
  plot_scatter_feature      — scatter + OLS + LOWESS cho một cặp cột
  plot_scatter_grid         — lưới scatter cho tất cả feature vs target trong một Figure
  plot_pairplot             — pairplot seaborn của các cột số
  detect_nonlinearity       — so sánh R² tuyến tính vs bậc 2 để phát hiện phi tuyến
  nonlinearity_summary      — bảng tổng hợp phi tuyến cho tất cả feature
  analyze                   — runner tổng hợp → FeatureRelationshipReport

Ví dụ:
  GDP vs education   (log-linear: r thường > 0.6, LOWESS tiết lộ saturation ở thu nhập cao)
  inflation vs completion (quan hệ yếu và phi tuyến: lạm phát cực cao phá vỡ xu hướng)
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

try:
    from statsmodels.nonparametric.smoothers_lowess import lowess as _sm_lowess
    _HAS_STATSMODELS = True
except ImportError:
    _HAS_STATSMODELS = False

logger = logging.getLogger(__name__)

_RATE_COL = "completion_rate"
_COUNTRY_COL = "Country Code"
_YEAR_COL = "year"
_GDP_COL = "gdp_per_capita"
_STYLE = "whitegrid"

_NUMERIC_COLS = [
    _RATE_COL,
    _GDP_COL,
    "unemployment_rate",
    "poverty_rate",
    "inflation_rate",
    "government_spending_pct_gdp",
]

_FEATURE_LABELS: dict[str, str] = {
    "completion_rate": "Primary Completion Rate — Female (%)",
    "gdp_per_capita": "GDP per Capita (USD)",
    "unemployment_rate": "Unemployment Rate (%)",
    "poverty_rate": "Poverty Rate (%)",
    "inflation_rate": "Inflation Rate (%)",
    "government_spending_pct_gdp": "Govt. Education Spending (% GDP)",
}

# GDP là log-normal; dùng log₁₀ để tuyến tính hoá quan hệ với completion_rate
_LOG_FEATURES: frozenset[str] = frozenset({"gdp_per_capita"})

# Ngưỡng để đánh dấu "phi tuyến đáng kể"
_NONLIN_R2_GAIN: float = 0.03   # bậc 2 giải thích thêm ≥ 3% phương sai
_NONLIN_CORR_GAP: float = 0.10  # |Spearman| - |Pearson| ≥ 0.10 → đơn điệu phi tuyến


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class NonlinearityResult:
    """Kết quả kiểm tra phi tuyến cho một feature vs target."""

    feature: str
    n: int
    r2_linear: float
    r2_quadratic: float
    r2_gain: float          # r2_quadratic - r2_linear
    pearson: float
    spearman: float
    corr_gap: float         # |spearman| - |pearson|
    is_nonlinear: bool
    note: str               # diễn giải tiếng Việt


@dataclass
class FeatureRelationshipReport:
    """Kết quả tổng hợp từ analyze()."""

    figs_scatter: dict[str, Figure] = field(default_factory=dict)
    fig_scatter_grid: Optional[Figure] = None
    fig_pairplot: Optional[Figure] = None
    nonlinearity_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    nonlinearity_results: dict[str, NonlinearityResult] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _select_cols(df: pd.DataFrame, candidates: list[str]) -> list[str]:
    """Return candidates that exist in df and are numeric. Log absent ones at DEBUG."""
    present = [c for c in candidates if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    absent = [c for c in candidates if c not in df.columns]
    if absent:
        logger.debug("Columns absent (skipped): %s", absent)
    return present


def _prepare_xy(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    log_x: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Trích x, y từ df, loại NaN, tuỳ chọn log₁₀-transform x.

    Trả về mảng rỗng nếu ít hơn 3 cặp hợp lệ.
    """
    sub = df[[x_col, y_col]].dropna()
    if len(sub) < 3:
        return np.array([]), np.array([])
    x = sub[x_col].to_numpy(dtype=float)
    y = sub[y_col].to_numpy(dtype=float)
    if log_x:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x = np.log10(np.where(x > 0, x, np.nan))
        mask = np.isfinite(x)
        x, y = x[mask], y[mask]
    return x, y


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R²."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 0.0 if ss_tot == 0 else float(1.0 - ss_res / ss_tot)


def _fit_poly(x: np.ndarray, y: np.ndarray, degree: int) -> tuple[np.ndarray, float]:
    """
    Hồi quy đa thức bậc degree bằng numpy polyfit.

    Trả về (y_predicted, r2).  Trả về (nan, nan) nếu không đủ điểm.
    """
    if len(x) < degree + 1:
        return np.full_like(y, np.nan), float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.RankWarning)
        coef = np.polyfit(x, y, degree)
    y_pred = np.polyval(coef, x)
    return y_pred, _r2(y, y_pred)


def _lowess_curve(
    x: np.ndarray,
    y: np.ndarray,
    frac: float = 0.35,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    LOWESS smoother.  Cần statsmodels; trả về (None, None) nếu không có.

    Trả về (x_sorted, y_smooth).
    """
    if not _HAS_STATSMODELS or len(x) < 10:
        return None, None
    smoothed = _sm_lowess(y, x, frac=frac, return_sorted=True)
    return smoothed[:, 0], smoothed[:, 1]


# ---------------------------------------------------------------------------
# Scatter plot — single feature
# ---------------------------------------------------------------------------

def plot_scatter_feature(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str = _RATE_COL,
    hue_col: Optional[str] = "Region",
    log_feature: Optional[bool] = None,
    show_lowess: bool = True,
    figsize: tuple[float, float] = (9, 5),
    title: Optional[str] = None,
) -> Optional[Figure]:
    """
    Scatter plot của một feature vs target_col.

    Vẽ:
    - Scatter points, màu theo hue_col nếu có
    - Đường hồi quy OLS tuyến tính (đỏ) với r và p-value
    - Đường LOWESS (cam nét đứt) nếu statsmodels có sẵn — tiết lộ phi tuyến

    Parameters
    ----------
    df          : panel DataFrame (country-year rows)
    feature_col : cột feature (trục X)
    target_col  : cột target (trục Y)
    hue_col     : cột phân nhóm màu; bỏ qua nếu không có trong df
    log_feature : True = dùng log₁₀(X); None = tự động (True với gdp_per_capita)
    show_lowess : có vẽ đường LOWESS không
    figsize     : kích thước figure (w, h) inch
    title       : tiêu đề tuỳ chỉnh

    Returns
    -------
    Figure hoặc None nếu cột cần thiết thiếu.
    """
    required = [feature_col, target_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.warning("plot_scatter_feature: thiếu cột %s — bỏ qua.", missing)
        return None

    use_log = feature_col in _LOG_FEATURES if log_feature is None else log_feature
    hue_available = bool(hue_col and hue_col in df.columns)

    keep_cols = required + ([hue_col] if hue_available else [])
    plot_df = df[keep_cols].dropna(subset=required).copy()

    if use_log:
        plot_df = plot_df[plot_df[feature_col] > 0].copy()
        plot_df[feature_col] = np.log10(plot_df[feature_col])
        x_label = f"{_FEATURE_LABELS.get(feature_col, feature_col)} (log₁₀)"
    else:
        x_label = _FEATURE_LABELS.get(feature_col, feature_col)

    y_label = _FEATURE_LABELS.get(target_col, target_col)
    x_arr = plot_df[feature_col].to_numpy(dtype=float)
    y_arr = plot_df[target_col].to_numpy(dtype=float)

    with sns.axes_style(_STYLE):
        fig, ax = plt.subplots(figsize=figsize)

        if hue_available:
            groups = sorted(plot_df[hue_col].dropna().unique())
            palette = sns.color_palette("tab10", n_colors=len(groups))
            for grp, color in zip(groups, palette):
                sub = plot_df[plot_df[hue_col] == grp]
                ax.scatter(
                    sub[feature_col], sub[target_col],
                    alpha=0.3, s=8, color=color, label=grp, rasterized=True,
                )
            ax.legend(title=hue_col, fontsize=7, markerscale=2, loc="best")
        else:
            ax.scatter(x_arr, y_arr, alpha=0.3, s=8, color="#2980b9", rasterized=True)

        if len(x_arr) >= 3:
            slope, intercept, r_val, p_val, _ = stats.linregress(x_arr, y_arr)
            x_line = np.linspace(x_arr.min(), x_arr.max(), 200)
            ax.plot(
                x_line, slope * x_line + intercept,
                color="#e74c3c", linewidth=1.8, zorder=5,
                label=f"OLS  r = {r_val:.2f},  p = {p_val:.2e}  (n = {len(x_arr):,})",
            )
            logger.info(
                "%s vs %s: r=%.3f, p=%.4f, slope=%.4f (n=%d)",
                feature_col, target_col, r_val, p_val, slope, len(x_arr),
            )

        if show_lowess:
            xs, ys = _lowess_curve(x_arr, y_arr)
            if xs is not None:
                ax.plot(
                    xs, ys, color="#e67e22", linewidth=2, linestyle="--",
                    zorder=6, label="LOWESS",
                )

        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.set_title(
            title or (
                f"{_FEATURE_LABELS.get(feature_col, feature_col)}"
                f" vs {_FEATURE_LABELS.get(target_col, target_col)}"
            ),
            fontsize=11,
        )
        ax.grid(True, alpha=0.3)
        if len(x_arr) >= 3 or (show_lowess and _HAS_STATSMODELS):
            handles, labels = ax.get_legend_handles_labels()
            ols_handles = [(h, l) for h, l in zip(handles, labels) if l.startswith("OLS") or l == "LOWESS"]
            if ols_handles:
                ols_h, ols_l = zip(*ols_handles)
                ax.legend(ols_h, ols_l, fontsize=8, loc="lower right")
        fig.tight_layout()

    return fig


# ---------------------------------------------------------------------------
# Scatter grid — all features vs target in one Figure
# ---------------------------------------------------------------------------

def plot_scatter_grid(
    df: pd.DataFrame,
    target_col: str = _RATE_COL,
    feature_cols: Optional[list[str]] = None,
    ncols: int = 2,
    subplot_size: tuple[float, float] = (7, 4),
) -> Optional[Figure]:
    """
    Lưới scatter plots cho tất cả feature vs target_col trong một Figure duy nhất.

    Mỗi subplot vẽ scatter + OLS + LOWESS (nếu có statsmodels).
    GDP được log₁₀-transform tự động.

    Parameters
    ----------
    df           : panel DataFrame
    target_col   : cột mục tiêu
    feature_cols : danh sách feature; mặc định là _NUMERIC_COLS có trong df
    ncols        : số cột trong grid
    subplot_size : kích thước mỗi subplot (w, h) inch

    Returns
    -------
    Figure hoặc None nếu không có feature khả dụng.
    """
    cols = _select_cols(df, _NUMERIC_COLS if feature_cols is None else feature_cols)
    features = [c for c in cols if c != target_col]

    if not features or target_col not in df.columns:
        logger.warning("plot_scatter_grid: không có feature khả dụng.")
        return None

    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(subplot_size[0] * ncols, subplot_size[1] * nrows),
        squeeze=False,
    )

    for idx, feat in enumerate(features):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        use_log = feat in _LOG_FEATURES
        sub = df[[feat, target_col]].dropna().copy()
        if use_log:
            sub = sub[sub[feat] > 0].copy()
            sub[feat] = np.log10(sub[feat])
            x_label = f"{feat.replace('_', ' ').title()} (log₁₀)"
        else:
            x_label = feat.replace("_", " ").title()

        x_arr = sub[feat].to_numpy(dtype=float)
        y_arr = sub[target_col].to_numpy(dtype=float)

        ax.scatter(x_arr, y_arr, alpha=0.2, s=5, color="#2980b9", rasterized=True)

        if len(x_arr) >= 3:
            slope, intercept, r_val, p_val, _ = stats.linregress(x_arr, y_arr)
            x_line = np.linspace(x_arr.min(), x_arr.max(), 200)
            ax.plot(
                x_line, slope * x_line + intercept,
                color="#e74c3c", linewidth=1.5, zorder=5,
                label=f"r = {r_val:.2f}",
            )

        xs, ys = _lowess_curve(x_arr, y_arr)
        if xs is not None:
            ax.plot(xs, ys, color="#e67e22", linewidth=1.8, linestyle="--",
                    zorder=6, label="LOWESS")

        ax.set_xlabel(x_label, fontsize=8)
        ax.set_ylabel(_FEATURE_LABELS.get(target_col, target_col), fontsize=8)
        ax.set_title(
            f"{feat.replace('_', ' ').title()} vs {target_col.replace('_', ' ').title()}",
            fontsize=9,
        )
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)

    for idx in range(len(features), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.suptitle(
        f"Feature Relationships vs {target_col.replace('_', ' ').title()}",
        fontsize=12, y=1.01,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Pair plot
# ---------------------------------------------------------------------------

def plot_pairplot(
    df: pd.DataFrame,
    cols: Optional[list[str]] = None,
    hue_col: Optional[str] = "Region",
    aggregate_by_country: bool = True,
    country_col: str = _COUNTRY_COL,
    max_scatter_points: int = 2000,
    diag_kind: str = "kde",
    figsize_per_var: float = 2.5,
) -> Optional[Figure]:
    """
    Pairplot (scatter matrix) của các cột số.

    aggregate_by_country=True (mặc định) gộp theo trung bình quốc gia trước khi vẽ.
    Điều này giúp:
    - Giảm overplotting từ ~12,000 country-year xuống ~200 quốc gia
    - Tiết lộ cấu trúc giữa các quốc gia (between-country) thay vì variation theo năm
    Khi False, lấy mẫu ngẫu nhiên max_scatter_points hàng từ dữ liệu gốc.

    Parameters
    ----------
    df                   : panel DataFrame
    cols                 : cột cần vẽ; mặc định _NUMERIC_COLS có trong df
    hue_col              : cột phân nhóm màu (e.g. "Region")
    aggregate_by_country : gộp theo trung bình quốc gia trước khi vẽ
    country_col          : cột mã quốc gia
    max_scatter_points   : số điểm tối đa khi không aggregate
    diag_kind            : "kde" hoặc "hist" (đường chéo của pairplot)
    figsize_per_var      : inch mỗi biến (quyết định kích thước tổng)

    Returns
    -------
    Figure hoặc None nếu ít hơn 2 cột khả dụng.
    """
    numeric_cols = _select_cols(df, _NUMERIC_COLS if cols is None else cols)
    if len(numeric_cols) < 2:
        logger.warning("plot_pairplot: cần ≥2 cột số; tìm thấy %s", numeric_cols)
        return None

    hue_available = bool(hue_col and hue_col in df.columns)

    if aggregate_by_country and country_col in df.columns:
        grp_cols = [country_col] + ([hue_col] if hue_available else [])
        plot_df = (
            df[grp_cols + numeric_cols]
            .dropna(subset=[country_col])
            .groupby(grp_cols, as_index=False)[numeric_cols]
            .mean()
        )
        desc = f"quốc gia (n = {len(plot_df)})"
    else:
        all_cols = numeric_cols + ([hue_col] if hue_available else [])
        plot_df = df[all_cols].dropna(subset=numeric_cols).copy()
        if len(plot_df) > max_scatter_points:
            plot_df = plot_df.sample(max_scatter_points, random_state=42)
        desc = f"điểm dữ liệu (n = {len(plot_df):,})"

    with sns.axes_style(_STYLE):
        g = sns.pairplot(
            plot_df,
            vars=numeric_cols,
            hue=hue_col if hue_available else None,
            diag_kind=diag_kind,
            plot_kws={"alpha": 0.5, "s": 18, "rasterized": True},
            diag_kws={"fill": True, "alpha": 0.4},
            height=figsize_per_var,
        )
        g.figure.suptitle(f"Pairplot — {desc}", y=1.01, fontsize=11)
        if hue_available:
            sns.move_legend(g, "upper right", bbox_to_anchor=(1, 1), fontsize=7)
        g.figure.tight_layout()

    logger.info("Pairplot: %d biến, %s.", len(numeric_cols), desc)
    return g.figure


# ---------------------------------------------------------------------------
# Nonlinearity detection
# ---------------------------------------------------------------------------

def detect_nonlinearity(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str = _RATE_COL,
    log_feature: Optional[bool] = None,
    r2_gain_threshold: float = _NONLIN_R2_GAIN,
    corr_gap_threshold: float = _NONLIN_CORR_GAP,
) -> Optional[NonlinearityResult]:
    """
    Kiểm tra phi tuyến cho một feature vs target bằng hai proxy:

    1. R²\_bậc2 − R²\_tuyến tính ≥ r2_gain_threshold
       → mô hình bậc 2 (U-shape, saturation) giải thích tốt hơn đáng kể
    2. |Spearman| − |Pearson| ≥ corr_gap_threshold
       → quan hệ đơn điệu nhưng phi tuyến (e.g. log-linear)

    Parameters
    ----------
    df               : panel DataFrame
    feature_col      : cột feature
    target_col       : cột target
    log_feature      : True = log₁₀(X) trước; None = tự động theo _LOG_FEATURES
    r2_gain_threshold: ngưỡng chênh lệch R² để đánh dấu phi tuyến bậc 2
    corr_gap_threshold: ngưỡng |Spearman| - |Pearson| để đánh dấu đơn điệu phi tuyến

    Returns
    -------
    NonlinearityResult hoặc None nếu < 10 cặp hợp lệ.
    """
    use_log = feature_col in _LOG_FEATURES if log_feature is None else log_feature
    x, y = _prepare_xy(df, feature_col, target_col, log_x=use_log)

    if len(x) < 10:
        logger.debug("detect_nonlinearity: ít hơn 10 cặp cho %s — bỏ qua.", feature_col)
        return None

    _, r2_lin = _fit_poly(x, y, degree=1)
    _, r2_quad = _fit_poly(x, y, degree=2)

    r2_lin_safe = r2_lin if not np.isnan(r2_lin) else 0.0
    r2_quad_safe = r2_quad if not np.isnan(r2_quad) else 0.0
    r2_gain = max(r2_quad_safe - r2_lin_safe, 0.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pearson, _ = stats.pearsonr(x, y)
        spearman, _ = stats.spearmanr(x, y)

    corr_gap = abs(float(spearman)) - abs(float(pearson))
    is_nonlinear = (r2_gain >= r2_gain_threshold) or (corr_gap >= corr_gap_threshold)

    if is_nonlinear:
        reasons: list[str] = []
        if r2_gain >= r2_gain_threshold:
            reasons.append(
                f"mô hình bậc 2 giải thích thêm {r2_gain:.1%} phương sai so với tuyến tính"
            )
        if corr_gap >= corr_gap_threshold:
            reasons.append(
                f"|Spearman| vượt |Pearson| {corr_gap:.2f} — quan hệ đơn điệu phi tuyến"
            )
        note = "Có thể phi tuyến: " + "; ".join(reasons) + "."
    else:
        note = "Quan hệ gần tuyến tính (không đủ bằng chứng phi tuyến đáng kể)."

    logger.info(
        "Phi tuyến %s: r2_lin=%.3f, r2_quad=%.3f, gain=%.3f, corr_gap=%.3f → %s",
        feature_col, r2_lin_safe, r2_quad_safe, r2_gain, corr_gap,
        "PHI TUYẾN" if is_nonlinear else "tuyến tính",
    )

    return NonlinearityResult(
        feature=feature_col,
        n=int(len(x)),
        r2_linear=round(float(r2_lin_safe), 4),
        r2_quadratic=round(float(r2_quad_safe), 4),
        r2_gain=round(float(r2_gain), 4),
        pearson=round(float(pearson), 4),
        spearman=round(float(spearman), 4),
        corr_gap=round(float(corr_gap), 4),
        is_nonlinear=is_nonlinear,
        note=note,
    )


def nonlinearity_summary(
    df: pd.DataFrame,
    target_col: str = _RATE_COL,
    feature_cols: Optional[list[str]] = None,
    r2_gain_threshold: float = _NONLIN_R2_GAIN,
    corr_gap_threshold: float = _NONLIN_CORR_GAP,
) -> tuple[pd.DataFrame, dict[str, NonlinearityResult]]:
    """
    Chạy detect_nonlinearity cho tất cả feature và trả về bảng tổng hợp.

    Parameters
    ----------
    df               : panel DataFrame
    target_col       : cột target
    feature_cols     : danh sách feature; mặc định _NUMERIC_COLS có trong df
    r2_gain_threshold: chuyển tiếp đến detect_nonlinearity
    corr_gap_threshold: chuyển tiếp đến detect_nonlinearity

    Returns
    -------
    (table, results_dict)
    table        : DataFrame indexed by feature, sorted by r2_gain desc
    results_dict : dict feature_name → NonlinearityResult
    """
    cols = _select_cols(df, _NUMERIC_COLS if feature_cols is None else feature_cols)
    features = [c for c in cols if c != target_col]

    results: dict[str, NonlinearityResult] = {}
    for feat in features:
        r = detect_nonlinearity(
            df, feat, target_col,
            r2_gain_threshold=r2_gain_threshold,
            corr_gap_threshold=corr_gap_threshold,
        )
        if r is not None:
            results[feat] = r

    if not results:
        return pd.DataFrame(), {}

    rows = [
        {
            "feature": r.feature,
            "n": r.n,
            "r2_linear": r.r2_linear,
            "r2_quadratic": r.r2_quadratic,
            "r2_gain": r.r2_gain,
            "pearson": r.pearson,
            "spearman": r.spearman,
            "corr_gap": r.corr_gap,
            "is_nonlinear": r.is_nonlinear,
            "note": r.note,
        }
        for r in results.values()
    ]
    table = (
        pd.DataFrame(rows)
        .set_index("feature")
        .sort_values("r2_gain", ascending=False)
    )
    return table, results


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------

def analyze(
    df: pd.DataFrame,
    target_col: str = _RATE_COL,
    feature_cols: Optional[list[str]] = None,
    hue_col: Optional[str] = "Region",
    aggregate_pairplot: bool = True,
) -> FeatureRelationshipReport:
    """
    Runner tổng hợp: chạy tất cả phân tích quan hệ feature.

    Parameters
    ----------
    df                : panel DataFrame (country-year rows)
    target_col        : cột target, mặc định completion_rate
    feature_cols      : danh sách feature; mặc định _NUMERIC_COLS có trong df
    hue_col           : cột phân nhóm màu cho scatter và pairplot
    aggregate_pairplot: gộp theo trung bình quốc gia cho pairplot

    Returns
    -------
    FeatureRelationshipReport với:
    - figs_scatter         : dict feature → Figure (scatter + OLS + LOWESS)
    - fig_scatter_grid     : Figure lưới tất cả scatter trong một ảnh
    - fig_pairplot         : Figure pairplot
    - nonlinearity_table   : DataFrame tổng hợp phi tuyến
    - nonlinearity_results : dict feature → NonlinearityResult

    Example
    -------
    >>> from src.preprocessing.transformation import transform
    >>> import pandas as pd
    >>> df = transform("data/raw/API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv")
    >>> meta = pd.read_csv(
    ...     "data/raw/Metadata_Country_API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv"
    ... )
    >>> df = df.merge(meta[["Country Code", "Region"]], on="Country Code", how="left")
    >>> report = analyze(df)
    >>> print(report.nonlinearity_table)
    >>> report.fig_scatter_grid.savefig("outputs/feature_relationships.png")
    >>> report.fig_pairplot.savefig("outputs/pairplot.png", bbox_inches="tight")
    """
    cols = _select_cols(df, _NUMERIC_COLS if feature_cols is None else feature_cols)
    features = [c for c in cols if c != target_col]

    report = FeatureRelationshipReport()

    for feat in features:
        fig = plot_scatter_feature(df, feat, target_col, hue_col=hue_col)
        if fig is not None:
            report.figs_scatter[feat] = fig

    report.fig_scatter_grid = plot_scatter_grid(df, target_col, feature_cols=features)

    report.fig_pairplot = plot_pairplot(
        df,
        cols=cols,
        hue_col=hue_col,
        aggregate_by_country=aggregate_pairplot,
    )

    table, results = nonlinearity_summary(df, target_col, feature_cols=features)
    report.nonlinearity_table = table
    report.nonlinearity_results = results

    n_nonlinear = sum(1 for r in results.values() if r.is_nonlinear)
    logger.info(
        "Phân tích quan hệ feature hoàn thành: %d feature, %d có dấu hiệu phi tuyến.",
        len(features), n_nonlinear,
    )

    return report
