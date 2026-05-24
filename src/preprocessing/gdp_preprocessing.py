"""
Load and transform the World Bank GDP dataset.

Indicator: NY.GDP.MKTP.CD — GDP, current US$ (total nominal GDP).

Note: This is *total* national GDP, not per-capita. The EDA correlation and
feature-relationship modules expect a column named 'gdp_per_capita'; the merged
column is given that name for pipeline compatibility. For true per-capita
analysis, replace this dataset with NY.GDP.PCAP.CD data.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.preprocessing.transformation import load_raw, wide_to_long

_DEFAULT_GDP_PATH = (
    "data/raw/API_NY.GDP.MKTP.CD_DS2_en_csv_v2_126992/"
    "API_NY.GDP.MKTP.CD_DS2_en_csv_v2_126992.csv"
)


def load_gdp(filepath: str | Path = _DEFAULT_GDP_PATH) -> pd.DataFrame:
    """
    Load GDP wide-format CSV and return long-format DataFrame.

    Returns
    -------
    pd.DataFrame
        Columns: Country Name, Country Code, Indicator Name, Indicator Code,
                 year (int), gdp (float — current USD)
        Sorted by Country Code, year.
    """
    raw = load_raw(filepath)
    return wide_to_long(raw, value_name="gdp")


def transform_gdp(filepath: str | Path = _DEFAULT_GDP_PATH) -> pd.DataFrame:
    """One-step convenience: load_gdp() alias for consistency with transformation.py."""
    return load_gdp(filepath)
