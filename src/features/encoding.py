"""
Encoding cho các cột categorical trong panel dataset.

  - IncomeGroup : ordinal (Low=0 → High=3) vì có thứ tự kinh tế rõ ràng
  - Region      : one-hot (không có thứ tự tự nhiên)
"""

from __future__ import annotations

import pandas as pd

# Thứ tự kinh tế từ thấp đến cao (theo phân loại World Bank)
_INCOME_ORDER = [
    "Low income",
    "Lower middle income",
    "Upper middle income",
    "High income",
]

_INCOME_MAP: dict[str, int] = {g: i for i, g in enumerate(_INCOME_ORDER)}


def encode_income_group(
    df: pd.DataFrame,
    col: str = "IncomeGroup",
    out_col: str = "income_ord",
) -> pd.DataFrame:
    """Ordinal-encode IncomeGroup vào cột ``out_col`` (0–3).

    Giá trị không khớp với 4 nhóm chuẩn sẽ trở thành NaN.
    """
    df = df.copy()
    df[out_col] = df[col].map(_INCOME_MAP)
    return df


def encode_region(
    df: pd.DataFrame,
    col: str = "Region",
    prefix: str = "region",
    drop_first: bool = True,
) -> pd.DataFrame:
    """One-hot encode Region, thêm các cột ``region_*`` vào df.

    Parameters
    ----------
    drop_first : loại bỏ một dummy để tránh multicollinearity (default True).
    """
    df = df.copy()
    dummies = pd.get_dummies(df[col], prefix=prefix, drop_first=drop_first, dtype=float)
    return pd.concat([df, dummies], axis=1)
