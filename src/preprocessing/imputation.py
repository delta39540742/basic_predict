# Xử lí giá trị thiếu (missing values) trong dữ liệu chuỗi thời gian panel

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _fill_single_series(
    group: pd.DataFrame,
    value_col: str,
    time_col: str,
) -> pd.DataFrame:
    """Interpolate + ffill + bfill within a single entity's time series."""
    group = group.sort_values(time_col).copy()
    group[value_col] = (
        group[value_col]
        .interpolate(method="linear")   # fills interior gaps
        .ffill()                         # fills trailing NaNs
        .bfill()                         # fills leading NaNs
    )
    return group


def impute_time_series(
    df: pd.DataFrame,
    *,
    value_col: str = "completion_rate",
    group_col: str = "Country Code",
    time_col: str = "year",
) -> pd.DataFrame:
    """Pass 1: within-group linear interpolation then edge-fill.

    Works for any group with at least one observed data point.
    Groups whose entire series is NaN are unchanged after this step.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format panel data.
    value_col : str
        Tên cột chứa giá trị cần impute (ví dụ ``"completion_rate"``,
        ``"gdp_per_capita"``).
    group_col : str
        Tên cột dùng để nhóm (ví dụ ``"Country Code"``).
    time_col : str
        Tên cột thời gian (ví dụ ``"year"``).
    """
    groups = [
        _fill_single_series(grp, value_col, time_col)
        for _, grp in df.sort_values([group_col, time_col]).groupby(group_col)
    ]
    return pd.concat(groups).reset_index(drop=True)


def impute_regional_median(
    df: pd.DataFrame,
    region_mapping: pd.DataFrame,
    *,
    value_col: str = "completion_rate",
    group_col: str = "Country Code",
    time_col: str = "year",
    region_col: str = "Region",
) -> pd.DataFrame:
    """Pass 2: fill remaining NaNs with the regional median for each (region, time).

    Parameters
    ----------
    df : pd.DataFrame
        Long-format panel data (đã qua pass 1 hoặc chưa).
    region_mapping : pd.DataFrame
        Bảng ánh xạ entity → region.
        Phải chứa ít nhất hai cột ``group_col`` và ``region_col``.
    value_col, group_col, time_col, region_col
        Tên các cột tương ứng.
    """
    df = df.copy()
    mapping = region_mapping[[group_col, region_col]].drop_duplicates()
    df = df.merge(mapping, on=group_col, how="left")

    regional_median = df.groupby([region_col, time_col])[value_col].transform("median")
    df[value_col] = df[value_col].fillna(regional_median)

    return df.drop(columns=[region_col])


def impute(
    df: pd.DataFrame,
    region_mapping: pd.DataFrame | None = None,
    *,
    value_col: str = "completion_rate",
    group_col: str = "Country Code",
    time_col: str = "year",
    region_col: str = "Region",
) -> pd.DataFrame:
    """Full imputation pipeline cho dữ liệu panel time-series.

    Strategy (hai pass, theo thứ tự):

    1. **Within-group time-series fill**
       - Linear interpolation cho gaps bên trong.
       - Forward-fill cho NaN ở cuối (năm gần đây chưa báo cáo).
       - Backward-fill cho NaN ở đầu (trước khi thu thập).

    2. **Regional median** (chỉ khi ``region_mapping`` được cung cấp)
       - Điền cho group không có bất kỳ observed value nào bằng median
         của vùng địa lý tương ứng theo từng ``time_col``.

    Returns
    -------
    pd.DataFrame
        Cùng schema đầu vào + cột boolean ``is_imputed`` đánh dấu
        các hàng mà ``value_col`` ban đầu là NaN.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format panel data.
        Cần có ít nhất: ``group_col``, ``time_col``, ``value_col``.
    region_mapping : pd.DataFrame | None
        Bảng ánh xạ group → region. Nếu ``None`` thì bỏ qua pass 2.
    value_col : str
        Cột giá trị cần impute.
    group_col : str
        Cột nhóm (entity).
    time_col : str
        Cột thời gian.
    region_col : str
        Tên cột region trong ``region_mapping``.

    Example
    -------
    >>> from src.preprocessing.transformation import transform
    >>> import pandas as pd
    >>> df = transform("data/raw/API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv")
    >>> meta = pd.read_csv("data/raw/Metadata_Country_API_SE.PRM.CMPT.FE.ZS_DS2_en_csv_v2_749.csv")
    >>> result = impute(df, region_mapping=meta)
    >>> # Với dataset khác:
    >>> gdp = transform("data/raw/gdp.csv", value_name="gdp_per_capita")
    >>> result_gdp = impute(gdp, value_col="gdp_per_capita")
    """
    # Snapshot missing positions trước khi fill
    was_missing = (
        df[[group_col, time_col]]
        .assign(is_imputed=df[value_col].isna())
    )

    result = impute_time_series(
        df, value_col=value_col, group_col=group_col, time_col=time_col,
    )

    if region_mapping is not None:
        result = impute_regional_median(
            result, region_mapping,
            value_col=value_col, group_col=group_col,
            time_col=time_col, region_col=region_col,
        )

    result = result.merge(was_missing, on=[group_col, time_col], how="left")
    return result


def impute_knn_panel(
    df: pd.DataFrame,
    *,
    value_col: str = "completion_rate",
    aux_num_cols: list[str] | None = None,
    aux_cat_cols: list[str] | None = None,
    group_col: str = "Country Code",
    time_col: str = "year",
    n_neighbors: int = 5,
    weights: str = "distance",
) -> pd.DataFrame:
    """KNN imputation cho panel data (country × year).

    Strategy (2 pass):

    Pass 1 — per-year cross-sectional KNN:
        Với mỗi năm, xây dựng feature matrix gồm ``value_col`` +
        ``aux_num_cols`` (RobustScaled) + ``aux_cat_cols`` (label-encoded).
        Dùng ``KNNImputer`` để điền NaN cho các quốc gia thiếu năm đó.
        Chỉ chạy khi số hàng không-NaN của năm đó >= n_neighbors.

    Pass 2 — wide-format fallback:
        Nếu vẫn còn NaN (quốc gia không có đủ láng giềng ở bất kỳ năm nào),
        pivot sang wide (countries × years) rồi chạy KNNImputer theo
        profile chuỗi thời gian giữa các quốc gia.

    Parameters
    ----------
    value_col     : cột cần impute (ví dụ ``"completion_rate"``, ``"gdp"``).
    aux_num_cols  : cột số bổ sung dùng làm feature (ví dụ ``["log_gdp"]``).
    aux_cat_cols  : cột categorical, tự động label-encode (ví dụ ``["Region"]``).
    n_neighbors   : số láng giềng K (default 5).
    weights       : ``"distance"`` (mặc định) hoặc ``"uniform"``.

    Returns
    -------
    pd.DataFrame với ``value_col`` đã được điền đầy đủ.
    """
    from sklearn.impute import KNNImputer
    from sklearn.preprocessing import RobustScaler

    df = df.copy()
    missing_mask = df[value_col].isna()

    if not missing_mask.any():
        return df

    aux_num = list(aux_num_cols or [])
    aux_cat = list(aux_cat_cols or [])

    # Label-encode categorical columns (tạo cột tạm thời _enc)
    cat_enc_cols: list[str] = []
    for col in aux_cat:
        enc_col = f"_enc_{col}"
        df[enc_col] = df[col].astype("category").cat.codes.where(df[col].notna(), np.nan)
        cat_enc_cols.append(enc_col)

    feature_cols = [value_col] + aux_num + cat_enc_cols

    # ── Pass 1: per-year KNN ─────────────────────────────────────────────────
    for year, grp in df.groupby(time_col):
        year_missing = grp[value_col].isna()
        if not year_missing.any():
            continue

        n_available = int(grp[value_col].notna().sum())
        if n_available < n_neighbors:
            continue  # không đủ láng giềng, để pass 2 xử lý

        X = grp[feature_cols].to_numpy(dtype=float)

        # Scale các cột số (value + aux_num); categorical dùng nguyên
        n_num = 1 + len(aux_num)
        scaler = RobustScaler()
        fit_rows = ~np.isnan(X[:, 0])
        has_enough_for_scale = fit_rows.sum() >= 2

        if has_enough_for_scale:
            X_num_scaled = scaler.fit_transform(X[:, :n_num])
        else:
            X_num_scaled = X[:, :n_num].copy()

        X_to_impute = np.hstack([X_num_scaled, X[:, n_num:]])

        k = min(n_neighbors, n_available)
        imputer = KNNImputer(n_neighbors=k, weights=weights)
        X_filled = imputer.fit_transform(X_to_impute)

        # Inverse-transform để khôi phục đơn vị gốc
        if has_enough_for_scale:
            X_filled_num = scaler.inverse_transform(X_filled[:, :n_num])
        else:
            X_filled_num = X_filled[:, :n_num]

        # Ghi lại chỉ value_col (cột 0, đơn vị gốc)
        df.loc[grp.index, value_col] = X_filled_num[:, 0]

    # ── Pass 2: wide-format fallback ─────────────────────────────────────────
    still_missing = df[value_col].isna()
    if still_missing.any():
        n_remaining = int(still_missing.sum())
        logger.debug(
            "impute_knn_panel: %d NaN remain after per-year pass, using wide fallback",
            n_remaining,
        )
        wide = df.pivot(index=group_col, columns=time_col, values=value_col)
        k_wide = min(n_neighbors, len(wide) - 1)
        imputer_wide = KNNImputer(n_neighbors=k_wide, weights=weights)
        wide_filled = pd.DataFrame(
            imputer_wide.fit_transform(wide),
            index=wide.index,
            columns=wide.columns,
        )
        long_filled = (
            wide_filled.reset_index()
            .melt(id_vars=group_col, var_name=time_col, value_name=value_col)
        )
        long_filled[time_col] = long_filled[time_col].astype(df[time_col].dtype)

        df = df.set_index([group_col, time_col])
        long_filled = long_filled.set_index([group_col, time_col])
        still_missing_idx = df.index[df[value_col].isna()]
        df.loc[still_missing_idx, value_col] = long_filled.loc[
            long_filled.index.isin(still_missing_idx), value_col
        ]
        df = df.reset_index()

        filled_by_fallback = int(still_missing.sum()) - int(df[value_col].isna().sum())
        logger.debug("impute_knn_panel: wide fallback filled %d cells", filled_by_fallback)

    # Dọn cột tạm
    df = df.drop(columns=cat_enc_cols, errors="ignore")

    return df
