import logging
from typing import Any, Literal, cast

import pandas as pd

logger = logging.getLogger(__name__)

# Wide format: mỗi quốc gia là một hàng  →  key là Country Code
# Long format: mỗi (quốc gia, năm) là một hàng  →  key là (Country Code, year)
_WIDE_KEY = ["Country Code"]
_LONG_KEY = ["Country Code", "year"]


def _infer_key(df: pd.DataFrame) -> list[str]:
    """Tự động chọn key dựa trên format của df."""
    return _LONG_KEY if "year" in df.columns else _WIDE_KEY


def check_duplicates(df: pd.DataFrame, subset: list[str] | None = None) -> dict:
    """
    Kiểm tra duplicate trong df mà không thay đổi dữ liệu.

    Trả về dict:
        key             – các cột dùng làm uniqueness key
        total_rows      – tổng số hàng đầu vào
        duplicate_rows  – số hàng sẽ bị xóa nếu keep='first'
        affected_keys   – số giá trị key phân biệt có >= 2 hàng
        examples        – DataFrame chứa tất cả hàng của tối đa 5 key bị trùng
    """
    key: Any = subset if subset is not None else _infer_key(df)

    mask_all = df.duplicated(subset=key, keep=False)
    n_dupes = int(df.duplicated(subset=key, keep="first").sum())
    affected = int(df[mask_all].groupby(key).ngroups) if mask_all.any() else 0

    examples = pd.DataFrame()
    if mask_all.any():
        duped = cast(pd.DataFrame, df[mask_all])
        sample_keys = duped.drop_duplicates(subset=key).head(5)[key]
        examples = df.merge(sample_keys, on=key).sort_values(key)

    report = {
        "key": key,
        "total_rows": len(df),
        "duplicate_rows": n_dupes,
        "affected_keys": affected,
        "examples": examples,
    }

    if n_dupes == 0:
        logger.info("Không tìm thấy duplicate (key=%s).", key)
    else:
        logger.warning(
            "%d hàng trùng lặp trên %d key phân biệt (key=%s).",
            n_dupes,
            affected,
            key,
        )

    return report


def deduplicate(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    keep: Literal["first", "last", False] = "first",
) -> pd.DataFrame:
    """
    Xóa các hàng duplicate và trả về bản sao đã làm sạch.

    keep='first'  – giữ lần xuất hiện đầu tiên (mặc định; tái lập được).
    keep='last'   – giữ lần xuất hiện cuối cùng.
    keep=False    – xóa TẤT CẢ bản sao của key bị trùng (dùng thận trọng).
    """
    key: Any = subset if subset is not None else _infer_key(df)
    before = len(df)
    clean = df.drop_duplicates(subset=key, keep=keep).reset_index(drop=True)
    removed = before - len(clean)

    if removed:
        logger.warning(
            "Đã xóa %d hàng duplicate (keep=%r, key=%s).", removed, keep, key
        )
    else:
        logger.info("deduplicate: không có gì cần xóa (key=%s).", key)

    return clean
