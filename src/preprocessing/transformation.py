# Reshape, chuyển kiểu, đồng bộ hóa cấu trúc (Logic dữ liệu)

import pandas as pd
from pathlib import Path


# Giá trị mặc định phù hợp với CSV World Bank gốc,
# nhưng hoàn toàn có thể override khi gọi hàm.
_DEFAULT_ID_COLS = ["Country Name", "Country Code", "Indicator Name", "Indicator Code"]


def load_raw(filepath: str | Path, *, skiprows: int = 4) -> pd.DataFrame:
    """Đọc CSV thô.

    Parameters
    ----------
    filepath : str | Path
        Đường dẫn tới file CSV.
    skiprows : int
        Số dòng metadata phía trên header cần bỏ qua.
        Mặc định 4 cho CSV World Bank (2 metadata + 2 trống).
    """
    return pd.read_csv(filepath, skiprows=skiprows)


def wide_to_long(
    df: pd.DataFrame,
    *,
    id_cols: list[str] | None = None,
    value_name: str = "completion_rate",
    var_name: str = "year",
    drop_cols: list[str] | None = None,
    year_dtype: type | None = int,
    sort_by: list[str] | None = None,
) -> pd.DataFrame:
    """Chuyển DataFrame wide-format sang long-format.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame dạng wide (mỗi cột năm là một cột riêng).
    id_cols : list[str] | None
        Các cột giữ nguyên làm identifier.  Mặc định: 4 cột World Bank.
    value_name : str
        Tên cột giá trị sau khi melt (ví dụ ``"completion_rate"``,
        ``"gdp_per_capita"``).
    var_name : str
        Tên cột chứa nhãn các cột được melt (thường là ``"year"``).
    drop_cols : list[str] | None
        Các cột cần drop trước khi melt (ví dụ ``["Unnamed: 70"]``).
        Mặc định tự drop cột ``"Unnamed: 70"`` nếu tồn tại.
    year_dtype : type | None
        Kiểu dữ liệu để ép cho cột ``var_name``.
        ``int`` (mặc định) phù hợp khi header là năm.
        Đặt ``None`` để giữ nguyên kiểu gốc.
    sort_by : list[str] | None
        Các cột dùng để sắp xếp kết quả.
        Mặc định sắp theo ``["Country Code", <var_name>]`` nếu có cột
        ``"Country Code"``, ngược lại không sắp.
    """
    id_cols = id_cols if id_cols is not None else list(_DEFAULT_ID_COLS)

    # Drop cột thừa
    if drop_cols is None:
        df = df.drop(columns=["Unnamed: 70"], errors="ignore")
    else:
        df = df.drop(columns=drop_cols, errors="ignore")

    year_cols = [c for c in df.columns if c not in id_cols]

    long = df.melt(
        id_vars=id_cols,
        value_vars=year_cols,
        var_name=var_name,
        value_name=value_name,
    )

    if year_dtype is not None:
        long[var_name] = long[var_name].astype(year_dtype)

    # Sắp xếp
    if sort_by is None and "Country Code" in long.columns:
        sort_by = ["Country Code", var_name]
    if sort_by:
        long = long.sort_values(sort_by).reset_index(drop=True)

    return long


def transform(
    filepath: str | Path,
    *,
    skiprows: int = 4,
    id_cols: list[str] | None = None,
    value_name: str = "completion_rate",
    drop_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Tiện ích: load + wide_to_long trong một bước.

    Tất cả tham số được forward xuống ``load_raw`` và ``wide_to_long``.
    """
    return wide_to_long(
        load_raw(filepath, skiprows=skiprows),
        id_cols=id_cols,
        value_name=value_name,
        drop_cols=drop_cols,
    )
