"""
dataset_overview.py
===================
Tổng quan nhanh về dataset trước khi đi vào phân tích chi tiết.

Vai trò trong EDA pipeline
--------------------------
Module này là điểm khởi đầu của EDA: chạy đầu tiên để trả lời các câu hỏi
cơ bản — bao nhiêu dòng/cột, bao nhiêu entity, năm nào đến năm nào, bao nhiêu
% dữ liệu bị thiếu, phân phối biến mục tiêu — trước khi các module chuyên biệt
(distribution_analysis, missing_analysis, time_series_analysis, …) đi sâu hơn.

Quyết định thiết kế
-------------------
1. Nhận filepath thay vì DataFrame đã transform
   Các module EDA khác thường nhận long-format DataFrame. Module này nhận
   raw filepath để có thể chạy ngay từ đầu, không yêu cầu pipeline trước.
   overview() tự xử lý load + transform nội bộ.
   Hệ quả được chấp nhận: raw_shape() và overview() đều gọi load_raw()
   — file CSV đọc 2 lần khi gọi cả hai. Không tối ưu I/O nhưng EDA
   không yêu cầu hiệu năng cao.

2. Trả về dict/DataFrame thay vì in trực tiếp
   Mọi hàm phụ trả về dữ liệu có cấu trúc. print_report() là lớp tách
   biệt chỉ chịu trách nhiệm hiển thị. Lý do: report_generator.py (chưa
   implement) sẽ tái sử dụng các dict này mà không cần parse stdout.

3. World Bank aggregates
   Dataset WB chứa cả quốc gia đơn lẻ lẫn nhóm tổng hợp khu vực/thu nhập
   (ví dụ "Africa Eastern and Southern", "High income"). Chúng có Country
   Code nhưng Region rỗng trong file Metadata_Country. entity_info() phân
   loại nếu có metadata, báo cáo tổng nếu không có. Module này không tự
   filter vì đây là EDA (quan sát), không phải preprocessing (chỉnh sửa).
   Aggregate rows cần loại bỏ trước khi train model — đây là trách nhiệm
   của bước sau.

4. completion_rate > 100%
   WB tính gross intake ratio: tử số là tất cả học sinh vào lớp cuối tiểu
   học (mọi độ tuổi), không chỉ độ tuổi chuẩn. Kết quả > 100% là hợp lệ
   (học sinh lưu ban, vào học muộn). target_stats() báo cáo % quan sát
   > 100 để người dùng biết, không đánh dấu là lỗi.

5. Tái dùng transformation.py
   Dùng load_raw() và wide_to_long() từ src.preprocessing.transformation
   thay vì viết lại. Đảm bảo nhất quán: cùng skiprows=4, cùng xử lý
   cột artifact "Unnamed: 70", cùng thứ tự sort (Country Code, year).

Cách dùng
---------
>>> from src.eda.dataset_overview import overview, print_report
>>> report = overview(
...     "data/raw/API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv",
...     meta_filepath="data/raw/Metadata_Country_API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv",
... )
>>> print_report(report)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.preprocessing.transformation import load_raw, wide_to_long

_ID_COLS = ["Country Name", "Country Code", "Indicator Name", "Indicator Code"]


# ---------------------------------------------------------------------------
# Sub-functions — mỗi hàm trả về dict hoặc DataFrame
# ---------------------------------------------------------------------------

def raw_shape(filepath: str | Path) -> dict:
    """
    Kích thước và cấu trúc của file CSV gốc (wide format).

    Returns
    -------
    dict:
      raw_rows    : số dòng (entity) trong file
      year_cols   : số cột là năm
      year_range  : tuple (năm_đầu, năm_cuối)
      artifact_col: True nếu có cột "Unnamed: 70"
                    (artifact của dấu phẩy thừa cuối header trong CSV gốc WB)
    """
    df_raw = load_raw(filepath)

    year_cols = [c for c in df_raw.columns if c not in _ID_COLS and c != "Unnamed: 70"]

    try:
        years = sorted(int(c) for c in year_cols)
        year_range = (years[0], years[-1]) if years else (None, None)
    except ValueError:
        year_range = (None, None)

    return {
        "raw_rows": len(df_raw),
        "year_cols": len(year_cols),
        "year_range": year_range,
        "artifact_col": "Unnamed: 70" in df_raw.columns,
    }


def column_info(df: pd.DataFrame) -> pd.DataFrame:
    """
    Thông tin từng cột của long-format DataFrame.

    Returns
    -------
    pd.DataFrame với index là tên cột và các column:
      dtype, null_count, null_pct, n_unique, sample
    """
    records = []
    for col in df.columns:
        s = df[col]
        null_count = int(s.isna().sum())
        non_null = s.dropna()
        records.append({
            "col": col,
            "dtype": str(s.dtype),
            "null_count": null_count,
            "null_pct": round(null_count / len(df) * 100, 2),
            "n_unique": int(s.nunique()),
            "sample": non_null.iloc[0] if len(non_null) > 0 else None,
        })
    return pd.DataFrame(records).set_index("col")


def entity_info(df: pd.DataFrame, country_meta: pd.DataFrame | None = None) -> dict:
    """
    Thống kê về các entity trong dataset (quốc gia đơn lẻ + aggregate WB).

    World Bank trộn lẫn quốc gia đơn lẻ với các nhóm tổng hợp khu vực và
    nhóm thu nhập (ví dụ "Africa Eastern and Southern", "High income").
    Khi có metadata: entity có Region rỗng được phân loại là aggregate.
    Khi không có metadata: chỉ báo tổng, không phân loại.

    Parameters
    ----------
    df           : long-format DataFrame; cần "Country Code", "Country Name"
    country_meta : Metadata_Country_*.csv; cần "Country Code", "Region"
    """
    entities = df[["Country Code", "Country Name"]].drop_duplicates()
    total = len(entities)

    if country_meta is None:
        return {
            "total_entities": total,
            "true_countries": None,
            "wb_aggregates": None,
            "classified": False,
            "sample_aggregates": [],
        }

    merged = entities.merge(
        country_meta[["Country Code", "Region"]].drop_duplicates(),
        on="Country Code",
        how="left",
    )
    # left join: entity không có trong metadata → Region = NaN → cũng là aggregate
    is_aggregate = merged["Region"].isna() | (merged["Region"].str.strip() == "")
    aggregates = merged.loc[is_aggregate, "Country Name"].tolist()

    return {
        "total_entities": total,
        "true_countries": int((~is_aggregate).sum()),
        "wb_aggregates": int(is_aggregate.sum()),
        "classified": True,
        "sample_aggregates": aggregates[:5],
    }


def year_coverage(df: pd.DataFrame) -> dict:
    """
    Phạm vi năm và mật độ dữ liệu theo thời gian.

    median_first_obs_year / median_last_obs_year: tính theo từng entity,
    lấy trung vị. Cho biết "đại đa số quốc gia bắt đầu/kết thúc có dữ
    liệu từ năm nào" — hữu ích hơn min/max vì tránh bị kéo bởi outlier.

    Returns
    -------
    dict: year_min, year_max, total_years, years_with_data,
          median_first_obs_year, median_last_obs_year
    """
    has_data = df.dropna(subset=["completion_rate"])
    first_obs = has_data.groupby("Country Code")["year"].min()
    last_obs = has_data.groupby("Country Code")["year"].max()

    return {
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
        "total_years": int(df["year"].nunique()),
        "years_with_data": int(has_data["year"].nunique()),
        "median_first_obs_year": int(first_obs.median()) if len(first_obs) > 0 else None,
        "median_last_obs_year": int(last_obs.median()) if len(last_obs) > 0 else None,
    }


def target_stats(df: pd.DataFrame) -> dict:
    """
    Thống kê mô tả cho completion_rate (biến mục tiêu).

    Returns
    -------
    dict: count, mean, std, min, p25, p50, p75, max, over_100_pct
    """
    s = df["completion_rate"].dropna()

    return {
        "count": int(len(s)),
        "mean": round(float(s.mean()), 2),
        "std": round(float(s.std()), 2),
        "min": round(float(s.min()), 2),
        "p25": round(float(s.quantile(0.25)), 2),
        "p50": round(float(s.median()), 2),
        "p75": round(float(s.quantile(0.75)), 2),
        "max": round(float(s.max()), 2),
        "over_100_pct": round(float((s > 100).mean() * 100), 2),
    }


def data_density(df: pd.DataFrame) -> dict:
    """
    Mật độ dữ liệu: tỷ lệ (entity, year) pairs có giá trị không-null.

    entities_all_missing: số entity không có bất kỳ quan sát nào.
    Thường là aggregate WB (không có dữ liệu riêng) hoặc vùng lãnh thổ
    nhỏ chưa từng báo cáo.

    Returns
    -------
    dict: total_cells, filled_cells, density_pct, missing_pct,
          entities_all_missing
    """
    total_cells = len(df)
    filled = int(df["completion_rate"].notna().sum())

    # transform("count") trả về số giá trị không-null trong nhóm cho mỗi dòng
    all_missing_mask = df.groupby("Country Code")["completion_rate"].transform("count") == 0
    entities_all_missing = int(df.loc[all_missing_mask, "Country Code"].nunique())

    return {
        "total_cells": total_cells,
        "filled_cells": filled,
        "density_pct": round(filled / total_cells * 100, 2),
        "missing_pct": round((total_cells - filled) / total_cells * 100, 2),
        "entities_all_missing": entities_all_missing,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def overview(
    raw_filepath: str | Path,
    meta_filepath: str | Path | None = None,
) -> dict:
    """
    Tổng quan đầy đủ về dataset, tổng hợp tất cả sub-functions.

    Parameters
    ----------
    raw_filepath  : đường dẫn CSV gốc wide-format
    meta_filepath : (tùy chọn) Metadata_Country_*.csv — dùng để phân loại
                   entity thành quốc gia đơn lẻ vs aggregate WB

    Returns
    -------
    dict với keys: raw_shape, column_info, entity_info,
                   year_coverage, target_stats, data_density
    """
    df_long = wide_to_long(load_raw(raw_filepath))

    country_meta = pd.read_csv(meta_filepath) if meta_filepath is not None else None

    return {
        "raw_shape": raw_shape(raw_filepath),  # đọc file lần 2 — xem ghi chú module
        "column_info": column_info(df_long),
        "entity_info": entity_info(df_long, country_meta),
        "year_coverage": year_coverage(df_long),
        "target_stats": target_stats(df_long),
        "data_density": data_density(df_long),
    }


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------

def print_report(report: dict) -> None:
    """In kết quả overview() ra stdout theo dạng dễ đọc."""
    sep = "-" * 60

    print(f"\n{'=' * 60}")
    print("DATASET OVERVIEW — Primary Completion Rate (Female, WB)")
    print("=" * 60)

    rs = report["raw_shape"]
    print(f"\n[1] Raw file")
    print(sep)
    print(f"  Entities (rows)      : {rs['raw_rows']}")
    print(f"  Year columns         : {rs['year_cols']}  ({rs['year_range'][0]}–{rs['year_range'][1]})")
    print(f"  Artifact col         : {'Yes (\"Unnamed: 70\" present)' if rs['artifact_col'] else 'No'}")

    ei = report["entity_info"]
    print(f"\n[2] Entities")
    print(sep)
    print(f"  Total                : {ei['total_entities']}")
    if ei["classified"]:
        print(f"  True countries       : {ei['true_countries']}")
        print(f"  WB aggregates        : {ei['wb_aggregates']}")
        if ei["sample_aggregates"]:
            print(f"  Aggregate examples   : {', '.join(str(x) for x in ei['sample_aggregates'])}")
    else:
        print("  (Provide meta_filepath to classify countries vs aggregates)")

    yc = report["year_coverage"]
    print(f"\n[3] Year coverage")
    print(sep)
    print(f"  Range                : {yc['year_min']}–{yc['year_max']}  ({yc['total_years']} years)")
    print(f"  Years with data      : {yc['years_with_data']}")
    print(f"  Median 1st obs. year : {yc['median_first_obs_year']}")
    print(f"  Median last obs. year: {yc['median_last_obs_year']}")

    dd = report["data_density"]
    print(f"\n[4] Data density")
    print(sep)
    print(f"  Total cells          : {dd['total_cells']:,}")
    print(f"  Filled               : {dd['filled_cells']:,}  ({dd['density_pct']}%)")
    print(f"  Missing              : {dd['total_cells'] - dd['filled_cells']:,}  ({dd['missing_pct']}%)")
    print(f"  Entities w/ zero data: {dd['entities_all_missing']}")

    ts = report["target_stats"]
    print(f"\n[5] Target: completion_rate")
    print(sep)
    print(f"  Non-null count       : {ts['count']:,}")
    print(f"  Mean ± Std           : {ts['mean']} ± {ts['std']}")
    print(f"  Min / Median / Max   : {ts['min']} / {ts['p50']} / {ts['max']}")
    print(f"  IQR                  : [{ts['p25']}, {ts['p75']}]")
    print(f"  > 100%               : {ts['over_100_pct']}% of observations")

    print(f"\n[6] Column info (long format)")
    print(sep)
    print(report["column_info"].to_string())
    print()
