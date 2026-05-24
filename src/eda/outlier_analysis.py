"""
outlier_analysis.py
===================
Phát hiện và trực quan hóa outlier cho dữ liệu completion rate.

Chức năng
---------
- detect_outliers_iqr     – IQR (global hoặc per-country)
- detect_outliers_zscore  – Z-score global
- outlier_summary         – thống kê tóm tắt (count, %, domain violations)
- outliers_by_country     – số outlier theo từng quốc gia
- outliers_by_year        – số outlier theo từng năm
- visualize_outliers      – 4-panel figure: histogram, scatter, country bar, year bar
- visualize_country_series – chuỗi thời gian per-country với outlier highlight
- print_report            – in kết quả outlier_summary() ra stdout

Ví dụ điển hình trong dataset này
----------------------------------
- completion_rate > 120%: tồn tại do overage/underage students trong tính toán
  gross intake ratio của WB. Không phải lỗi, nhưng đáng để gắn cờ riêng.
  (Giới hạn domain cứng là 150% — đã xác lập trong validation.py.)
- Một số quốc gia châu Phi có rate < 10% hoặc = 0%: có thể là thực tế
  hoặc lỗi báo cáo — outlier_analysis giúp xác định pattern theo thời gian.

Quyết định thiết kế
--------------------
1. Tái dùng detect_domain_outliers từ preprocessing.validation
   Domain bounds (0–150% cho completion_rate) đã được định nghĩa và kiểm thử
   ở validation.py. EDA module không định nghĩa lại mà import trực tiếp.
   Hệ quả: phải có src.preprocessing trong PYTHONPATH.

2. Trả về full DataFrame với flag columns (khác validation.py trả về flagged rows)
   EDA cần so sánh outlier vs non-outlier trên cùng biểu đồ → cần toàn bộ dữ
   liệu với nhãn. Validation.py trả về chỉ flagged rows vì mục đích là pipeline
   filter, không phải visualization.

3. IQR global mặc định, per_country tuỳ chọn
   IQR global (default): phát hiện anomaly xuyên quốc gia — một nước có rate
   cực cao/thấp so với toàn thế giới. Nhất quán với validation.py.
   IQR per_country: phát hiện anomaly nội bộ một nước — một năm bất thường
   trong lịch sử của chính nước đó. Yêu cầu ≥4 điểm dữ liệu/quốc gia.

4. Z-score global, không per-country
   Z-score per-country sẽ bỏ sót anomaly ở cấp độ tuyệt đối (ví dụ: một nước
   luôn có rate 150% trong suốt lịch sử — z-score nội bộ sẽ không bắt được).
   Z-score global chuẩn hoá trên toàn bộ panel data.

5. Soft threshold = 120%
   Giá trị 100–150% là hợp lệ về mặt domain, nhưng > 120% ít phổ biến và
   thường do vấn đề báo cáo hơn là overage students thực sự. Gắn cờ riêng
   trong summary để analyst quyết định cần xem xét không.

6. visualize_country_series giới hạn 9 quốc gia
   Nhiều hơn 9 subplot sẽ quá nhỏ để đọc trên màn hình tiêu chuẩn.
   Gọi nhiều lần với slice khác nhau nếu cần xem hơn 9 nước.

Cách dùng
---------
>>> from src.preprocessing.transformation import load_raw, wide_to_long
>>> df = wide_to_long(load_raw("data/raw/API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv"))
>>> from src.eda.outlier_analysis import (
...     detect_outliers_iqr, detect_outliers_zscore,
...     outlier_summary, visualize_outliers, print_report,
... )
>>> df_iqr = detect_outliers_iqr(df)
>>> df_z   = detect_outliers_zscore(df)
>>> summary = outlier_summary(df_iqr, df_z)
>>> print_report(summary)
>>> fig = visualize_outliers(df_iqr, df_z)
>>> fig.savefig("outputs/reports/outliers.png", dpi=150, bbox_inches="tight")
"""

from __future__ import annotations

import logging
import math

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing.validation import detect_domain_outliers

logger = logging.getLogger(__name__)

_RATE_COL = "completion_rate"
_COUNTRY_COL = "Country Code"
_YEAR_COL = "year"

# Giá trị > 120% hợp lệ về domain nhưng hiếm gặp — gắn cờ riêng để analyst xem xét.
# Giới hạn cứng (domain violation) là 150%, xác lập ở validation.py.
_SOFT_HIGH = 120.0

# IQR per-country yêu cầu ít nhất số điểm này để thống kê đáng tin cậy.
_MIN_PTS_PER_COUNTRY = 4


# ---------------------------------------------------------------------------
# Detection — trả về full DataFrame với flag columns
# ---------------------------------------------------------------------------

def detect_outliers_iqr(
    df: pd.DataFrame,
    col: str = _RATE_COL,
    multiplier: float = 1.5,
    per_country: bool = False,
    country_col: str = _COUNTRY_COL,
) -> pd.DataFrame:
    """
    Gắn cờ IQR outlier trong *col*, trả về df với 3 cột thêm:
      is_iqr_outlier (bool), iqr_lo (float), iqr_hi (float).

    Parameters
    ----------
    multiplier  : Hệ số Tukey (1.5 = outlier tiêu chuẩn, 3.0 = extreme outlier).
    per_country : Nếu True, tính IQR riêng cho từng quốc gia (phát hiện anomaly
                  nội bộ). Yêu cầu ≥4 điểm không-NaN/quốc gia; quốc gia thiếu
                  dữ liệu sẽ không bị gắn cờ (is_iqr_outlier=False).
                  Nếu False (default), dùng IQR global trên toàn bộ dữ liệu.
    """
    result = df.copy()

    if per_country:
        result = _iqr_per_country(result, col, multiplier, country_col)
    else:
        result = _iqr_global(result, col, multiplier)

    n_outliers = int(result["is_iqr_outlier"].sum())
    logger.info(
        "IQR outliers (multiplier=%.1f, per_country=%s): %d / %d rows (%.1f%%)",
        multiplier, per_country, n_outliers, len(result),
        100 * n_outliers / len(result) if len(result) else 0,
    )
    return result


def _iqr_global(df: pd.DataFrame, col: str, multiplier: float) -> pd.DataFrame:
    series = df[col].dropna()
    if series.empty:
        df["iqr_lo"] = np.nan
        df["iqr_hi"] = np.nan
        df["is_iqr_outlier"] = False
        return df

    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1

    if iqr == 0:
        df["iqr_lo"] = np.nan
        df["iqr_hi"] = np.nan
        df["is_iqr_outlier"] = False
        return df

    lo = q1 - multiplier * iqr
    hi = q3 + multiplier * iqr
    df["iqr_lo"] = lo
    df["iqr_hi"] = hi
    df["is_iqr_outlier"] = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
    return df


def _iqr_per_country(
    df: pd.DataFrame, col: str, multiplier: float, country_col: str
) -> pd.DataFrame:
    def _apply(group: pd.DataFrame) -> pd.DataFrame:
        s = group[col].dropna()
        if len(s) < _MIN_PTS_PER_COUNTRY:
            group = group.copy()
            group["iqr_lo"] = np.nan
            group["iqr_hi"] = np.nan
            group["is_iqr_outlier"] = False
            return group

        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        group = group.copy()
        if iqr == 0:
            group["iqr_lo"] = np.nan
            group["iqr_hi"] = np.nan
            group["is_iqr_outlier"] = False
            return group

        lo = q1 - multiplier * iqr
        hi = q3 + multiplier * iqr
        group["iqr_lo"] = lo
        group["iqr_hi"] = hi
        group["is_iqr_outlier"] = group[col].notna() & ((group[col] < lo) | (group[col] > hi))
        return group

    result = df.groupby(country_col, group_keys=False).apply(_apply)
    result["is_iqr_outlier"] = result["is_iqr_outlier"].fillna(False).astype(bool)
    return result.reset_index(drop=True)


def detect_outliers_zscore(
    df: pd.DataFrame,
    col: str = _RATE_COL,
    threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Gắn cờ z-score outlier trong *col*, trả về df với 2 cột thêm:
      is_zscore_outlier (bool), z_score (float, làm tròn 4 chữ số).

    Z-score tính global trên toàn bộ giá trị không-NaN.
    Hàng có giá trị NaN trong *col* sẽ có z_score=NaN và is_zscore_outlier=False.

    Parameters
    ----------
    threshold : Giá trị tuyệt đối z-score để gắn cờ (tiêu chuẩn = 3.0).
    """
    result = df.copy()
    series = result[col]
    mean = float(series.mean())
    std = float(series.std())

    if pd.isna(std) or std == 0:
        result["z_score"] = np.nan
        result["is_zscore_outlier"] = False
    else:
        result["z_score"] = ((series - mean) / std).round(4)
        result["is_zscore_outlier"] = result[col].notna() & (result["z_score"].abs() > threshold)

    n_outliers = int(result["is_zscore_outlier"].sum())
    logger.info(
        "Z-score outliers (threshold=%.1f): %d / %d rows (%.1f%%)",
        threshold, n_outliers, len(result),
        100 * n_outliers / len(result) if len(result) else 0,
    )
    return result


# ---------------------------------------------------------------------------
# Summary — thống kê tóm tắt
# ---------------------------------------------------------------------------

def outlier_summary(
    df_iqr: pd.DataFrame,
    df_zscore: pd.DataFrame | None = None,
    col: str = _RATE_COL,
) -> dict:
    """
    Thống kê tổng hợp outlier.

    Parameters
    ----------
    df_iqr   : Output của detect_outliers_iqr() — cần cột 'is_iqr_outlier'.
    df_zscore: Output của detect_outliers_zscore() — cần cột 'is_zscore_outlier'.
               Nếu None: bỏ qua z-score stats.

    Returns
    -------
    dict với keys:
      total_rows, iqr_outliers, iqr_outlier_pct,
      domain_violations, soft_high_violations,
      zscore_outliers*, zscore_outlier_pct*, agreement*
      (*chỉ có khi df_zscore không None)
    """
    total = len(df_iqr)
    n_iqr = int(df_iqr["is_iqr_outlier"].sum())

    domain_df = detect_domain_outliers(df_iqr)
    n_domain = len(domain_df)

    n_soft = int((df_iqr[col].notna() & (df_iqr[col] > _SOFT_HIGH)).sum())

    summary: dict = {
        "total_rows": total,
        "iqr_outliers": n_iqr,
        "iqr_outlier_pct": round(100 * n_iqr / total, 2) if total else 0.0,
        "domain_violations": n_domain,
        "soft_high_violations": n_soft,
    }

    if df_zscore is not None:
        n_zscore = int(df_zscore["is_zscore_outlier"].sum())
        summary["zscore_outliers"] = n_zscore
        summary["zscore_outlier_pct"] = round(100 * n_zscore / total, 2) if total else 0.0
        both = df_iqr["is_iqr_outlier"] & df_zscore["is_zscore_outlier"]
        summary["agreement"] = int(both.sum())

    logger.info(
        "Outlier summary: IQR=%d (%.1f%%), z-score=%s, domain=%d, soft_high=%d",
        n_iqr, summary["iqr_outlier_pct"],
        summary.get("zscore_outliers", "n/a"),
        n_domain, n_soft,
    )
    return summary


def outliers_by_country(
    df_iqr: pd.DataFrame,
    col: str = _RATE_COL,
    country_col: str = _COUNTRY_COL,
) -> pd.DataFrame:
    """
    Số lượng và tỷ lệ IQR outlier theo từng quốc gia, sort giảm dần theo count.

    Returns
    -------
    pd.DataFrame (index = country_col) với cột: total, outliers, outlier_pct.
    """
    result = df_iqr.groupby(country_col).agg(
        total=(col, "size"),
        outliers=("is_iqr_outlier", "sum"),
    )
    result["outlier_pct"] = (result["outliers"] / result["total"] * 100).round(2)
    return result.sort_values("outliers", ascending=False)


def outliers_by_year(
    df_iqr: pd.DataFrame,
    col: str = _RATE_COL,
    year_col: str = _YEAR_COL,
) -> pd.DataFrame:
    """
    Số lượng và tỷ lệ IQR outlier theo từng năm, sort tăng dần theo năm.

    Returns
    -------
    pd.DataFrame (index = year_col) với cột: total, outliers, outlier_pct.
    """
    result = df_iqr.groupby(year_col).agg(
        total=(col, "size"),
        outliers=("is_iqr_outlier", "sum"),
    )
    result["outlier_pct"] = (result["outliers"] / result["total"] * 100).round(2)
    return result.sort_index()


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def visualize_outliers(
    df_iqr: pd.DataFrame,
    df_zscore: pd.DataFrame | None = None,
    col: str = _RATE_COL,
    year_col: str = _YEAR_COL,
    country_col: str = _COUNTRY_COL,
    top_n_countries: int = 20,
    figsize: tuple = (16, 12),
) -> plt.Figure:
    """
    4-panel summary figure về outlier:
      (0,0) Histogram + KDE với đường giới hạn IQR và domain
      (0,1) Scatter (year vs completion_rate) — outlier highlight theo màu
      (1,0) Top-N countries by IQR outlier count (horizontal bar)
      (1,1) IQR outlier count theo năm (bar)

    Parameters
    ----------
    df_iqr   : Output của detect_outliers_iqr().
    df_zscore: Output của detect_outliers_zscore() — dùng để tô màu riêng
               z-score outlier trong scatter plot. Không ảnh hưởng histogram/bar.

    Returns
    -------
    plt.Figure — caller gọi fig.savefig() hoặc plt.show().
    """
    by_country = outliers_by_country(df_iqr, col, country_col)
    by_year = outliers_by_year(df_iqr, col, year_col)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35)
    ax_hist = fig.add_subplot(gs[0, 0])
    ax_scat = fig.add_subplot(gs[0, 1])
    ax_ctry = fig.add_subplot(gs[1, 0])
    ax_year = fig.add_subplot(gs[1, 1])

    _plot_histogram(ax_hist, df_iqr, col)
    _plot_scatter(ax_scat, df_iqr, df_zscore, col, year_col)
    _plot_country_bar(ax_ctry, by_country, top_n_countries)
    _plot_year_bar(ax_year, by_year)

    fig.suptitle(
        "Outlier Analysis — Primary Completion Rate",
        fontsize=13, y=1.01,
    )
    return fig


def _plot_histogram(ax: plt.Axes, df_iqr: pd.DataFrame, col: str) -> None:
    values = df_iqr[col].dropna()
    outlier_mask = df_iqr.loc[df_iqr[col].notna(), "is_iqr_outlier"]

    iqr_lo = df_iqr["iqr_lo"].iloc[0] if "iqr_lo" in df_iqr.columns else None
    iqr_hi = df_iqr["iqr_hi"].iloc[0] if "iqr_hi" in df_iqr.columns else None

    sns.histplot(values, bins=40, kde=True, color="#95a5a6", alpha=0.6, ax=ax, label="All values")

    if outlier_mask.any():
        outlier_vals = df_iqr.loc[df_iqr[col].notna() & df_iqr["is_iqr_outlier"], col]
        sns.histplot(outlier_vals, bins=40, color="#e74c3c", alpha=0.7, ax=ax, label="IQR outlier")

    vlines = {}
    if iqr_lo is not None and not pd.isna(iqr_lo):
        vlines[f"IQR lo ({iqr_lo:.1f}%)"] = (iqr_lo, "#3498db", "--")
    if iqr_hi is not None and not pd.isna(iqr_hi):
        vlines[f"IQR hi ({iqr_hi:.1f}%)"] = (iqr_hi, "#3498db", "--")
    vlines[f"Soft threshold ({_SOFT_HIGH:.0f}%)"] = (_SOFT_HIGH, "#f39c12", ":")
    vlines["Domain max (150%)"] = (150.0, "#8e44ad", "-.")

    for label, (x, color, ls) in vlines.items():
        ax.axvline(x, color=color, linestyle=ls, linewidth=1.2, label=label)

    ax.set_title("Distribution with outlier bounds", fontsize=10)
    ax.set_xlabel("Completion rate (%)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=7, loc="upper left")


def _plot_scatter(
    ax: plt.Axes,
    df_iqr: pd.DataFrame,
    df_zscore: pd.DataFrame | None,
    col: str,
    year_col: str,
) -> None:
    has_val = df_iqr[col].notna()
    normal = has_val & ~df_iqr["is_iqr_outlier"]
    iqr_flag = has_val & df_iqr["is_iqr_outlier"]

    ax.scatter(
        df_iqr.loc[normal, year_col], df_iqr.loc[normal, col],
        s=4, alpha=0.25, color="#95a5a6", label="Normal",
    )
    ax.scatter(
        df_iqr.loc[iqr_flag, year_col], df_iqr.loc[iqr_flag, col],
        s=15, alpha=0.7, color="#e74c3c", label="IQR outlier",
    )

    if df_zscore is not None:
        z_flag = df_zscore[col].notna() & df_zscore["is_zscore_outlier"] & ~df_iqr["is_iqr_outlier"]
        ax.scatter(
            df_zscore.loc[z_flag, year_col], df_zscore.loc[z_flag, col],
            s=15, alpha=0.7, color="#e67e22", marker="^", label="Z-score only",
        )

    iqr_lo = df_iqr["iqr_lo"].iloc[0] if "iqr_lo" in df_iqr.columns else None
    iqr_hi = df_iqr["iqr_hi"].iloc[0] if "iqr_hi" in df_iqr.columns else None
    if iqr_lo is not None and not pd.isna(iqr_lo):
        ax.axhline(iqr_lo, color="#3498db", linestyle="--", linewidth=0.8, alpha=0.7)
    if iqr_hi is not None and not pd.isna(iqr_hi):
        ax.axhline(iqr_hi, color="#3498db", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axhline(_SOFT_HIGH, color="#f39c12", linestyle=":", linewidth=0.8, alpha=0.7)

    ax.set_title("Completion rate over time", fontsize=10)
    ax.set_xlabel("Year")
    ax.set_ylabel("Completion rate (%)")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.legend(fontsize=7, markerscale=2)


def _plot_country_bar(
    ax: plt.Axes, by_country: pd.DataFrame, top_n: int
) -> None:
    top = by_country[by_country["outliers"] > 0].head(top_n)
    if top.empty:
        ax.text(0.5, 0.5, "No outliers", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"Top-{top_n} countries by outlier count", fontsize=10)
        return

    ax.barh(top.index[::-1], top["outliers"][::-1], color="#e74c3c", alpha=0.8)
    ax.set_title(f"Top-{top_n} countries by IQR outlier count", fontsize=10)
    ax.set_xlabel("Outlier count")
    ax.tick_params(axis="y", labelsize=7)


def _plot_year_bar(ax: plt.Axes, by_year: pd.DataFrame) -> None:
    ax.bar(by_year.index, by_year["outliers"], color="#2980b9", width=0.8, alpha=0.85)
    ax.set_title("IQR outlier count by year", fontsize=10)
    ax.set_xlabel("Year")
    ax.set_ylabel("Outlier count")
    ax.tick_params(axis="x", rotation=45, labelsize=7)


def visualize_country_series(
    df: pd.DataFrame,
    country_codes: list[str],
    df_iqr: pd.DataFrame | None = None,
    col: str = _RATE_COL,
    year_col: str = _YEAR_COL,
    country_col: str = _COUNTRY_COL,
    figsize: tuple | None = None,
) -> plt.Figure:
    """
    Chuỗi thời gian completion_rate theo từng quốc gia, outlier IQR tô đỏ.

    Mỗi quốc gia một subplot, tối đa 9 quốc gia mỗi lần gọi (xem ghi chú
    thiết kế #6). Gọi nhiều lần với slice khác nhau nếu cần xem nhiều hơn.

    Parameters
    ----------
    country_codes : Danh sách ISO-3 code (ví dụ: ["VNM", "THA", "KHM"]).
    df_iqr        : Output của detect_outliers_iqr(). Nếu None: chỉ vẽ
                    đường bình thường không highlight outlier.

    Returns
    -------
    plt.Figure — caller gọi fig.savefig() hoặc plt.show().
    """
    _MAX_COUNTRIES = 9
    if len(country_codes) > _MAX_COUNTRIES:
        logger.warning(
            "visualize_country_series: chỉ vẽ %d quốc gia đầu tiên (max=%d).",
            _MAX_COUNTRIES, _MAX_COUNTRIES,
        )
        country_codes = country_codes[:_MAX_COUNTRIES]

    n = len(country_codes)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)

    if figsize is None:
        figsize = (6 * ncols, 4 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    fig.suptitle("Country time series — Primary Completion Rate", fontsize=12)

    for idx, code in enumerate(country_codes):
        row, col_idx = divmod(idx, ncols)
        ax = axes[row][col_idx]

        country_data = df[df[country_col] == code].sort_values(year_col)
        if country_data.empty:
            ax.set_title(f"{code} — no data", fontsize=9)
            ax.axis("off")
            continue

        ax.plot(
            country_data[year_col], country_data[col],
            color="#2980b9", linewidth=1.2, alpha=0.85,
        )

        if df_iqr is not None:
            outlier_data = df_iqr[
                (df_iqr[country_col] == code) & df_iqr["is_iqr_outlier"]
            ]
            if not outlier_data.empty:
                ax.scatter(
                    outlier_data[year_col], outlier_data[col],
                    color="#e74c3c", s=30, zorder=5, label="IQR outlier",
                )
                ax.legend(fontsize=7)

        ax.axhline(_SOFT_HIGH, color="#f39c12", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.set_title(code, fontsize=9)
        ax.set_xlabel("Year", fontsize=8)
        ax.set_ylabel("Rate (%)", fontsize=8)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)

    # Ẩn các subplot thừa
    for idx in range(n, nrows * ncols):
        row, col_idx = divmod(idx, ncols)
        axes[row][col_idx].axis("off")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------

def print_report(
    summary: dict,
    by_country: pd.DataFrame | None = None,
    by_year: pd.DataFrame | None = None,
    top_n: int = 10,
) -> None:
    """
    In kết quả outlier_summary() (và tuỳ chọn by_country/by_year) ra stdout.

    Parameters
    ----------
    summary    : Output của outlier_summary().
    by_country : Output của outliers_by_country(). Nếu cung cấp: in top-N.
    by_year    : Output của outliers_by_year(). Nếu cung cấp: in top-N năm
                 có nhiều outlier nhất.
    top_n      : Số dòng in tối đa cho by_country / by_year.
    """
    sep = "-" * 60

    print(f"\n{'=' * 60}")
    print("OUTLIER ANALYSIS -- Primary Completion Rate")
    print("=" * 60)

    print(f"\n[1] Overview")
    print(sep)
    print(f"  Total rows                : {summary['total_rows']:,}")
    print(f"  IQR outliers              : {summary['iqr_outliers']:,}  ({summary['iqr_outlier_pct']}%)")
    if "zscore_outliers" in summary:
        print(f"  Z-score outliers          : {summary['zscore_outliers']:,}  ({summary['zscore_outlier_pct']}%)")
        print(f"  Both methods              : {summary['agreement']:,}")
    print(f"  Domain violations         : {summary['domain_violations']:,}  (outside [0, 150%])")
    print(f"  Soft-high (> {_SOFT_HIGH:.0f}%)        : {summary['soft_high_violations']:,}")

    if by_country is not None:
        print(f"\n[2] Top-{top_n} countries by IQR outlier count")
        print(sep)
        top = by_country[by_country["outliers"] > 0].head(top_n)
        if top.empty:
            print("  (no countries with outliers)")
        else:
            print(f"  {'Code':<10} {'Total':>7} {'Outliers':>10} {'%':>8}")
            for code, r in top.iterrows():
                print(f"  {code:<10} {r['total']:>7,} {r['outliers']:>10,} {r['outlier_pct']:>7.1f}%")

    if by_year is not None:
        print(f"\n[3] Top-{top_n} years by IQR outlier count")
        print(sep)
        top_years = by_year[by_year["outliers"] > 0].sort_values("outliers", ascending=False).head(top_n)
        if top_years.empty:
            print("  (no years with outliers)")
        else:
            print(f"  {'Year':<8} {'Total':>7} {'Outliers':>10} {'%':>8}")
            for year, r in top_years.iterrows():
                print(f"  {year:<8} {r['total']:>7,} {r['outliers']:>10,} {r['outlier_pct']:>7.1f}%")

    print()
