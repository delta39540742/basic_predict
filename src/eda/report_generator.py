"""
report_generator.py
===================
Tổng hợp kết quả EDA và xuất báo cáo.

Chức năng
---------
- generate_summary_report  — in tóm tắt toàn bộ pipeline EDA ra stdout
- export_figures           — lưu tất cả Figure từ kết quả EDA thành file ảnh
- export_statistics        — xuất DataFrame/dict thống kê thành CSV hoặc Excel
- generate_report          — entry point tổng hợp: gọi cả 3 trên

Quyết định thiết kế
-------------------
1. Nhận kết quả đã tính trước, không chạy lại EDA
   report_generator không khởi động lại analysis — nó nhận dict kết quả từ các
   module (overview_result, missing_result, v.v.) và xuất ra. Lý do: EDA pipeline
   tốn thời gian và RAM; người dùng có thể chạy một phần EDA, kiểm tra kết quả,
   rồi mới export — không nên ép chạy lại toàn bộ.

2. Xử lý heterogeneous types
   Mỗi EDA module trả về kiểu khác nhau: dataset_overview trả dict, distribution_
   analysis và feature_relationship_analysis trả dataclass, correlation_with_target
   trả pd.Series. Module này kiểm tra kiểu trước khi truy cập thuộc tính.

3. Định dạng missing_result linh hoạt
   missing_analysis.py không có hàm analyze() tổng hợp. Người dùng có thể truyền
   dict trực tiếp từ count_missing() hoặc dict gộp {"summary": ..., "by_country":
   ..., "by_year": ...}. Module nhận biết cả hai dựa trên key pattern.

4. outlier_result dùng key "iqr_outliers", không phải "total_outliers"
   outlier_summary() trả về {"iqr_outliers": n, "iqr_outlier_pct": ...,
   "domain_violations": ..., "soft_high_violations": ...}. Dùng đúng tên key.

5. correlation_with_target() trả pd.Series, không phải DataFrame
   Người dùng truyền {"target_corr": Series, "pearson": DataFrame, ...}.
   Module xử lý cả Series và DataFrame khi in correlation summary.

6. Output dir tự tạo
   export_* sẽ mkdir(exist_ok=True) — không ném lỗi nếu dir chưa có.

7. CSV mặc định, Excel tuỳ chọn
   export_statistics mặc định CSV (không cần thư viện ngoài, dễ diff trong git).
   to_excel=True cho .xlsx — yêu cầu openpyxl, ImportError được log rõ ràng.

Cách dùng
---------
>>> from src.eda.report_generator import generate_report
>>> results = {
...     "overview": overview(raw_filepath, meta_filepath),
...     "missing": {"summary": count_missing(df), "by_country": missing_by_country(df)},
...     "distribution": distribution_analyze(df),
...     "outlier": outlier_summary(df_iqr, df_z),
...     "correlation": {"pearson": pearson_df, "target_corr": target_series},
...     "timeseries": timeseries_analyze(filepath, meta_filepath),
...     "feature_relationship": feature_analyze(df),
... }
>>> generate_report(results, output_dir="reports")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)

_SEP  = "=" * 62
_SEP2 = "-" * 62


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _save_fig(fig: plt.Figure, path: Path, dpi: int = 150) -> bool:
    """Save figure and close it. Returns True on success."""
    try:
        fig.savefig(path, bbox_inches="tight", dpi=dpi)
        plt.close(fig)
        logger.info("Saved figure: %s", path)
        return True
    except Exception as exc:
        logger.warning("Could not save figure %s: %s", path, exc)
        return False


def _save_df(df: pd.DataFrame, path: Path, to_excel: bool = False) -> bool:
    """Save DataFrame to CSV or Excel. Returns True on success."""
    try:
        if to_excel:
            df.to_excel(path, index=True)
        else:
            df.to_csv(path, index=True)
        logger.info("Saved statistics: %s", path)
        return True
    except ImportError:
        logger.warning(
            "openpyxl required for Excel export. Install with: pip install openpyxl"
        )
        return False
    except Exception as exc:
        logger.warning("Could not save %s: %s", path, exc)
        return False


# ---------------------------------------------------------------------------
# Section printers — mỗi hàm nhận kết quả từ một module EDA
# ---------------------------------------------------------------------------

def _print_overview(result: dict) -> None:
    if not result:
        return

    print(f"\n[1] DATASET OVERVIEW")
    print(_SEP2)

    rs = result.get("raw_shape", {})
    if rs:
        yr = rs.get("year_range", (None, None))
        print(
            f"  File shape   : {rs.get('raw_rows')} entities"
            f" × {rs.get('year_cols')} year cols  ({yr[0]}–{yr[1]})"
        )

    ei = result.get("entity_info", {})
    if ei:
        line = f"  Entities     : {ei.get('total_entities')} total"
        if ei.get("classified"):
            line += (
                f"  ({ei.get('true_countries')} countries,"
                f" {ei.get('wb_aggregates')} WB aggregates)"
            )
        print(line)

    yc = result.get("year_coverage", {})
    if yc:
        print(
            f"  Year range   : {yc.get('year_min')}–{yc.get('year_max')}"
            f"  ({yc.get('years_with_data')} years have data)"
        )
        print(f"  Median 1st obs. year : {yc.get('median_first_obs_year')}")

    dd = result.get("data_density", {})
    if dd:
        print(
            f"  Density      : {dd.get('density_pct')}%"
            f"  ({dd.get('filled_cells'):,} / {dd.get('total_cells'):,} cells)"
        )
        print(f"  All-missing entities : {dd.get('entities_all_missing')}")

    ts = result.get("target_stats", {})
    if ts:
        print(
            f"  Target stats : mean={ts.get('mean')}, median={ts.get('p50')},"
            f" std={ts.get('std')}, range=[{ts.get('min')}, {ts.get('max')}]"
        )
        print(
            f"  Values > 100%: {ts.get('over_100_pct')}%"
            f" of observations (valid: gross intake ratio)"
        )


def _print_missing(result: dict) -> None:
    """
    Chấp nhận hai format:
    - dict trực tiếp từ count_missing(): có keys "total_rows", "missing", "missing_pct"
    - dict gộp: {"summary": count_missing_dict, "by_country": DataFrame, "by_year": DataFrame}
    """
    if not result:
        return

    print(f"\n[2] MISSING VALUE ANALYSIS")
    print(_SEP2)

    # Phân biệt format: dict trực tiếp vs dict gộp
    if "total_rows" in result:
        summary = result
    else:
        summary = result.get("summary", {})

    if summary:
        print(
            f"  Overall missing : {summary.get('missing')}"
            f" / {summary.get('total_rows')} rows"
            f" ({summary.get('missing_pct')}%)"
        )

    by_year = result.get("by_year")
    if isinstance(by_year, pd.DataFrame) and not by_year.empty and "missing_pct" in by_year.columns:
        worst = by_year["missing_pct"].idxmax()
        best  = by_year["missing_pct"].idxmin()
        print(f"  Worst year : {worst}  ({by_year.loc[worst, 'missing_pct']:.1f}% missing)")
        print(f"  Best year  : {best}   ({by_year.loc[best, 'missing_pct']:.1f}% missing)")

    by_country = result.get("by_country")
    if isinstance(by_country, pd.DataFrame) and not by_country.empty and "missing_pct" in by_country.columns:
        top5 = by_country.head(5)
        print("  Top-5 countries with most missing:")
        for code, row in top5.iterrows():
            print(f"    {str(code):<6}  {row['missing_pct']:.1f}%")


def _print_distribution(result: Any) -> None:
    """Chấp nhận DistributionReport dataclass hoặc dict tương đương."""
    if result is None:
        return

    print(f"\n[3] DISTRIBUTION ANALYSIS")
    print(_SEP2)

    # Trích xuất fields, hỗ trợ cả dataclass và dict
    if hasattr(result, "col"):
        col        = result.col
        skewness   = result.skewness
        interp     = result.interpretation
        stats_df   = result.stats
    elif isinstance(result, dict):
        col        = result.get("col", "completion_rate")
        skewness   = result.get("skewness")
        interp     = result.get("interpretation", "")
        stats_df   = result.get("stats")
    else:
        logger.warning("_print_distribution: unrecognised type %s", type(result))
        return

    print(f"  Column   : {col}")
    if skewness is not None:
        print(f"  Skewness : {skewness:.3f}  — {interp}")

    if isinstance(stats_df, pd.DataFrame) and not stats_df.empty:
        row = stats_df.iloc[0]
        for key in ("count", "mean", "median", "std", "min", "max"):
            if key in stats_df.columns:
                print(f"  {key:<10}: {row[key]}")


def _print_outliers(result: dict) -> None:
    """
    Chấp nhận hai format:
    - dict trực tiếp từ outlier_summary(): có key "iqr_outliers"
    - dict gộp: {"summary": outlier_summary_dict, "by_country": DataFrame}
    """
    if not result:
        return

    print(f"\n[4] OUTLIER ANALYSIS")
    print(_SEP2)

    # Phân biệt format
    if "iqr_outliers" in result:
        summary = result
    else:
        summary = result.get("summary", {})

    if summary:
        print(
            f"  IQR outliers          : {summary.get('iqr_outliers')}"
            f" ({summary.get('iqr_outlier_pct')}%)"
        )
        print(f"  Domain violations     : {summary.get('domain_violations')}  (< 0 or > 150%)")
        print(f"  Soft outliers > 120%  : {summary.get('soft_high_violations')}")
        if "zscore_outliers" in summary:
            print(
                f"  Z-score outliers      : {summary.get('zscore_outliers')}"
                f" ({summary.get('zscore_outlier_pct')}%)"
            )
        if "agreement" in summary:
            print(f"  IQR ∩ Z-score         : {summary.get('agreement')}")

    by_country = result.get("by_country")
    if isinstance(by_country, pd.DataFrame) and not by_country.empty and "outliers" in by_country.columns:
        top5 = by_country[by_country["outliers"] > 0].head(5)
        if not top5.empty:
            print("  Top-5 countries by outlier count:")
            for code, row in top5.iterrows():
                print(f"    {str(code):<6}  {int(row['outliers'])} outlier(s)  ({row['outlier_pct']:.1f}%)")


def _print_correlation(result: dict) -> None:
    """
    Chấp nhận dict với các key:
    - "target_corr"  : pd.Series từ correlation_with_target()
    - "pearson"      : pd.DataFrame ma trận tương quan Pearson
    - "spearman"     : pd.DataFrame ma trận tương quan Spearman
    """
    if not result:
        return

    print(f"\n[5] CORRELATION ANALYSIS")
    print(_SEP2)

    target_corr = result.get("target_corr")
    pearson_mat = result.get("pearson")
    spearman_mat = result.get("spearman")

    # Ưu tiên target_corr Series (đã được xếp hạng theo |r|)
    if isinstance(target_corr, pd.Series) and not target_corr.empty:
        method_label = result.get("target_corr_method", "Spearman")
        print(f"  Correlations with completion_rate ({method_label}, top features):")
        for feat, val in target_corr.head(6).items():
            print(f"    {str(feat):<40}  {val:+.3f}")

    elif isinstance(pearson_mat, pd.DataFrame) and not pearson_mat.empty:
        _RATE = "completion_rate"
        if _RATE in pearson_mat.columns:
            col_p = pearson_mat[_RATE].drop(_RATE, errors="ignore").dropna()
            col_p = col_p.reindex(col_p.abs().sort_values(ascending=False).index)
            print("  Pearson correlations with completion_rate (top features):")
            for feat, val in col_p.head(6).items():
                s_val = ""
                if isinstance(spearman_mat, pd.DataFrame) and feat in spearman_mat.columns:
                    s_val = f"  Spearman={spearman_mat.loc[feat, _RATE]:+.3f}"
                print(f"    {str(feat):<40}  Pearson={val:+.3f}{s_val}")

    if not target_corr is not None and pearson_mat is None:
        print("  (No correlation data provided)")


def _print_timeseries(result: dict) -> None:
    """Chấp nhận dict từ time_series_analysis.analyze()."""
    if not result:
        return

    print(f"\n[6] TIME-SERIES ANALYSIS")
    print(_SEP2)

    gt = result.get("global_trend")
    if isinstance(gt, pd.DataFrame) and not gt.empty and "mean" in gt.columns:
        first_year = int(gt.index.min())
        last_year  = int(gt.index.max())
        first_mean = float(gt.loc[first_year, "mean"])
        last_mean  = float(gt.loc[last_year, "mean"])
        direction  = "increased" if last_mean > first_mean else "decreased"
        peak_year  = int(gt["mean"].idxmax())
        print(f"  Period  : {first_year}–{last_year}")
        print(f"  Trend   : {direction}  {first_mean:.1f}% → {last_mean:.1f}%")
        print(f"  Peak    : {peak_year} ({gt.loc[peak_year, 'mean']:.1f}%)")

    cagr = result.get("cagr")
    if isinstance(cagr, pd.DataFrame) and not cagr.empty and "cagr_pct" in cagr.columns:
        name_col = "Country Name" if "Country Name" in cagr.columns else cagr.columns[0]
        top3 = cagr.head(3)
        bot3 = cagr.tail(3)
        print("  Growth leaders (top 3 CAGR):")
        for _, row in top3.iterrows():
            print(f"    {str(row[name_col]):<38}  CAGR {row['cagr_pct']:+.2f}%")
        print("  Declining countries (bottom 3 CAGR):")
        for _, row in bot3.iterrows():
            print(f"    {str(row[name_col]):<38}  CAGR {row['cagr_pct']:+.2f}%")

    note = result.get("seasonality_note")
    if note:
        print(f"  Seasonality: {note}")


def _print_feature_relationships(result: Any) -> None:
    """Chấp nhận FeatureRelationshipReport dataclass hoặc dict tương đương."""
    if result is None:
        return

    print(f"\n[7] FEATURE RELATIONSHIP ANALYSIS")
    print(_SEP2)

    if hasattr(result, "nonlinearity_table"):
        table = result.nonlinearity_table
    elif isinstance(result, dict):
        table = result.get("nonlinearity_table")
    else:
        logger.warning("_print_feature_relationships: unrecognised type %s", type(result))
        return

    if not isinstance(table, pd.DataFrame) or table.empty:
        print("  (No nonlinearity data)")
        return

    if "is_nonlinear" in table.columns:
        nonlinear = table[table["is_nonlinear"]]
        linear    = table[~table["is_nonlinear"]]
    else:
        nonlinear = table
        linear    = pd.DataFrame()

    if not nonlinear.empty:
        print(f"  Features with significant nonlinearity ({len(nonlinear)}):")
        for _, row in nonlinear.iterrows():
            feat = row.get("feature", "")
            r2g  = float(row.get("r2_gain", 0.0))
            gap  = float(row.get("corr_gap", 0.0))
            print(f"    {str(feat):<38}  R²_gain={r2g:.3f}  corr_gap={gap:.3f}")
    else:
        print("  No significant nonlinearity detected.")

    if not linear.empty:
        print(f"  Linear features ({len(linear)}):", end="  ")
        feats = [str(r.get("feature", "?")) for _, r in linear.iterrows()]
        print(", ".join(feats))


# ---------------------------------------------------------------------------
# Figure export
# ---------------------------------------------------------------------------

def export_figures(
    results: dict[str, Any],
    output_dir: str | Path = "reports/figures",
    fmt: str = "png",
    dpi: int = 150,
) -> list[Path]:
    """
    Lưu tất cả Figure từ kết quả EDA thành file ảnh.

    Duyệt qua mọi section trong *results*, phát hiện Figure theo các pattern:
    - dataclass với fig_histogram / fig_boxplot (DistributionReport)
    - dataclass với figs_scatter / fig_scatter_grid / fig_pairplot (FeatureRelationshipReport)
    - dict với key "figs" → dict[str, Figure] hoặc Figure đơn
    - dict với Figure trực tiếp ở top-level values
    - Figure trực tiếp (kết quả từ missing_analysis.visualize_missing, v.v.)

    Parameters
    ----------
    results    : dict với keys là tên section, values là kết quả EDA
    output_dir : thư mục lưu ảnh (tự tạo nếu chưa có)
    fmt        : "png" | "svg" | "pdf"
    dpi        : độ phân giải (chỉ áp dụng cho raster format)

    Returns
    -------
    list[Path] : đường dẫn các file đã lưu
    """
    out = Path(output_dir)
    _ensure_dir(out)
    saved: list[Path] = []

    def _do_save(fig: plt.Figure, stem: str) -> None:
        path = out / f"{stem}.{fmt}"
        if _save_fig(fig, path, dpi=dpi):
            saved.append(path)

    for section, result in results.items():
        if result is None:
            continue

        # Figure trực tiếp (e.g., visualize_missing, visualize_outliers)
        if isinstance(result, plt.Figure):
            _do_save(result, section)
            continue

        # DistributionReport
        if hasattr(result, "fig_histogram"):
            if result.fig_histogram is not None:
                _do_save(result.fig_histogram, f"{section}_histogram")
            if getattr(result, "fig_boxplot", None) is not None:
                _do_save(result.fig_boxplot, f"{section}_boxplot")
            continue

        # FeatureRelationshipReport
        if hasattr(result, "figs_scatter"):
            for feat_name, fig in (result.figs_scatter or {}).items():
                if isinstance(fig, plt.Figure):
                    _do_save(fig, f"{section}_scatter_{feat_name}")
            if getattr(result, "fig_scatter_grid", None) is not None:
                _do_save(result.fig_scatter_grid, f"{section}_scatter_grid")
            if getattr(result, "fig_pairplot", None) is not None:
                _do_save(result.fig_pairplot, f"{section}_pairplot")
            continue

        # Dict — tìm Figure trong key "figs" và top-level values
        if isinstance(result, dict):
            figs_val = result.get("figs")
            if isinstance(figs_val, dict):
                for key, fig in figs_val.items():
                    if isinstance(fig, plt.Figure):
                        _do_save(fig, f"{section}_{key}")
            elif isinstance(figs_val, plt.Figure):
                _do_save(figs_val, section)

            # Top-level Figure values (ngoài key "figs")
            for key, val in result.items():
                if key == "figs":
                    continue
                if isinstance(val, plt.Figure):
                    _do_save(val, f"{section}_{key}")

    logger.info("export_figures: saved %d file(s) to %s", len(saved), out)
    return saved


# ---------------------------------------------------------------------------
# Statistics export
# ---------------------------------------------------------------------------

def export_statistics(
    results: dict[str, Any],
    output_dir: str | Path = "reports/statistics",
    to_excel: bool = False,
) -> list[Path]:
    """
    Xuất DataFrame và dict thống kê từ kết quả EDA thành file CSV (hoặc Excel).

    Duyệt qua mọi section và lưu:
    - DataFrame attrs trên dataclass (stats, nonlinearity_table)
    - DataFrame và flat-dict values trong dict results
    - pd.Series được chuyển thành DataFrame một cột

    Parameters
    ----------
    results    : dict kết quả EDA theo section
    output_dir : thư mục lưu file (tự tạo nếu chưa có)
    to_excel   : True → .xlsx (yêu cầu openpyxl); False → .csv (mặc định)

    Returns
    -------
    list[Path] : đường dẫn các file đã lưu
    """
    out = Path(output_dir)
    _ensure_dir(out)
    saved: list[Path] = []
    ext = ".xlsx" if to_excel else ".csv"

    def _do_save_df(df: pd.DataFrame, stem: str) -> None:
        path = out / f"{stem}{ext}"
        if _save_df(df, path, to_excel=to_excel):
            saved.append(path)

    def _flat_dict_to_df(d: dict) -> pd.DataFrame | None:
        """Chuyển dict scalar thành single-row DataFrame. Trả None nếu dict có nested values."""
        try:
            if any(isinstance(v, (dict, list, pd.DataFrame, pd.Series, plt.Figure)) for v in d.values()):
                return None
            return pd.DataFrame([d])
        except Exception:
            return None

    for section, result in results.items():
        if result is None:
            continue

        # DistributionReport dataclass
        if hasattr(result, "stats") and isinstance(result.stats, pd.DataFrame):
            _do_save_df(result.stats, f"{section}_stats")

        # FeatureRelationshipReport dataclass
        if hasattr(result, "nonlinearity_table") and isinstance(result.nonlinearity_table, pd.DataFrame):
            if not result.nonlinearity_table.empty:
                _do_save_df(result.nonlinearity_table, f"{section}_nonlinearity")

        if not isinstance(result, dict):
            continue

        for key, val in result.items():
            if key == "figs":
                continue

            if isinstance(val, pd.DataFrame) and not val.empty:
                _do_save_df(val, f"{section}_{key}")

            elif isinstance(val, pd.Series) and not val.empty:
                _do_save_df(val.rename("value").to_frame(), f"{section}_{key}")

            elif isinstance(val, dict):
                df = _flat_dict_to_df(val)
                if df is not None:
                    _do_save_df(df, f"{section}_{key}")

    logger.info("export_statistics: saved %d file(s) to %s", len(saved), out)
    return saved


# ---------------------------------------------------------------------------
# Summary report — stdout
# ---------------------------------------------------------------------------

def generate_summary_report(
    overview_result: dict | None = None,
    missing_result: dict | None = None,
    distribution_result: Any = None,
    outlier_result: dict | None = None,
    correlation_result: dict | None = None,
    timeseries_result: dict | None = None,
    feature_result: Any = None,
) -> None:
    """
    In tóm tắt toàn bộ pipeline EDA ra stdout.

    Mỗi tham số là tùy chọn — truyền None để bỏ qua section đó.

    Parameters
    ----------
    overview_result      : dict từ dataset_overview.overview()
    missing_result       : dict từ count_missing() trực tiếp, hoặc dict gộp
                           {"summary": ..., "by_country": ..., "by_year": ...}
    distribution_result  : DistributionReport từ distribution_analysis.analyze()
    outlier_result       : dict từ outlier_analysis.outlier_summary() trực tiếp,
                           hoặc dict gộp {"summary": ..., "by_country": ...}
    correlation_result   : dict với keys "target_corr" (pd.Series), "pearson",
                           "spearman" (pd.DataFrame)
    timeseries_result    : dict từ time_series_analysis.analyze()
    feature_result       : FeatureRelationshipReport từ
                           feature_relationship_analysis.analyze()
    """
    print(_SEP)
    print("EDA SUMMARY — Primary Completion Rate (Female, WB)")
    print(_SEP)

    _print_overview(overview_result or {})
    _print_missing(missing_result or {})
    _print_distribution(distribution_result)
    _print_outliers(outlier_result or {})
    _print_correlation(correlation_result or {})
    _print_timeseries(timeseries_result or {})
    _print_feature_relationships(feature_result)

    print(f"\n{_SEP}")
    print("END OF EDA SUMMARY")
    print(_SEP)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate_report(
    results: dict[str, Any],
    output_dir: str | Path = "reports",
    export_figs: bool = True,
    export_stats: bool = True,
    to_excel: bool = False,
    fig_fmt: str = "png",
    fig_dpi: int = 150,
) -> dict[str, list[Path]]:
    """
    Entry point tổng hợp: in summary, lưu figures, lưu statistics.

    Parameters
    ----------
    results      : dict với các key EDA section được nhận dạng:
                   "overview", "missing", "distribution", "outlier",
                   "correlation", "timeseries", "feature_relationship"
                   Các key khác cũng được xử lý bởi export_figures/export_statistics.
    output_dir   : thư mục gốc; figures → output_dir/figures,
                   statistics → output_dir/statistics
    export_figs  : True → gọi export_figures()
    export_stats : True → gọi export_statistics()
    to_excel     : True → xuất .xlsx (yêu cầu openpyxl)
    fig_fmt      : "png" | "svg" | "pdf"
    fig_dpi      : độ phân giải ảnh

    Returns
    -------
    dict:
      "saved_figures"    : list[Path]  — figures đã lưu
      "saved_statistics" : list[Path]  — statistics files đã lưu
    """
    out = Path(output_dir)

    generate_summary_report(
        overview_result=results.get("overview"),
        missing_result=results.get("missing"),
        distribution_result=results.get("distribution"),
        outlier_result=results.get("outlier"),
        correlation_result=results.get("correlation"),
        timeseries_result=results.get("timeseries"),
        feature_result=results.get("feature_relationship"),
    )

    saved_figs: list[Path] = []
    saved_stats: list[Path] = []

    if export_figs:
        saved_figs = export_figures(
            results,
            output_dir=out / "figures",
            fmt=fig_fmt,
            dpi=fig_dpi,
        )

    if export_stats:
        saved_stats = export_statistics(
            results,
            output_dir=out / "statistics",
            to_excel=to_excel,
        )

    return {
        "saved_figures": saved_figs,
        "saved_statistics": saved_stats,
    }
