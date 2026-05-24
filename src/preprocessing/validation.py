"""
Outlier detection for educational and economic time-series data.
"""

import pandas as pd
from dataclasses import dataclass

# Hard domain bounds per column: (min_valid, max_valid). None = unbounded.
# completion_rate allows up to 150 because World Bank net-enrollment figures
# sometimes exceed 100 when overage/underage students are counted.
_DOMAIN_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "completion_rate": (0.0, 150.0),
    "gdp_per_capita": (0.0, None),
    "unemployment_rate": (0.0, 100.0),
    "poverty_rate": (0.0, 100.0),
    "inflation_rate": (-50.0, 500.0),      # covers hyperinflation (e.g. Zimbabwe ~500%)
    "government_spending_pct_gdp": (0.0, 100.0),
}

# 'year' is numeric but is an identifier, not a measurement — exclude from IQR.
_NON_MEASUREMENT_COLS = {"year"}


@dataclass
class OutlierReport:
    domain_violations: pd.DataFrame    # rows violating hard bounds
    statistical_outliers: pd.DataFrame  # rows flagged by IQR
    summary: dict[str, int]

    @property
    def has_issues(self) -> bool:
        return len(self.domain_violations) > 0 or len(self.statistical_outliers) > 0


def detect_domain_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Flag rows where columns fall outside physically valid ranges.

    Returns offending rows with three extra columns:
      violation_col   — which column was out of range
      violation_value — the actual value
      violation_rule  — the valid range that was breached
    One output row per (original row × violated column) pair.
    """
    records = []

    for col, (lo, hi) in _DOMAIN_BOUNDS.items():
        if col not in df.columns:
            continue

        mask = pd.Series(False, index=df.index)
        if lo is not None:
            mask |= df[col].notna() & (df[col] < lo)
        if hi is not None:
            mask |= df[col].notna() & (df[col] > hi)

        if not mask.any():
            continue

        flagged = df[mask].copy()
        flagged["violation_col"] = col
        flagged["violation_value"] = flagged[col]
        lo_str = str(lo) if lo is not None else "-∞"
        hi_str = str(hi) if hi is not None else "+∞"
        flagged["violation_rule"] = f"valid range: [{lo_str}, {hi_str}]"
        records.append(flagged)

    extra_cols = ["violation_col", "violation_value", "violation_rule"]
    if not records:
        return pd.DataFrame(columns=list(df.columns) + extra_cols)

    return pd.concat(records, ignore_index=True)


def detect_statistical_outliers(
    df: pd.DataFrame,
    iqr_multiplier: float = 1.5,
) -> pd.DataFrame:
    """Flag rows where any measurement column is a Tukey IQR outlier.

    Returns flagged rows with an extra 'outlier_cols' column listing which
    column(s) triggered the flag for that row.

    IQR is computed globally across all rows (not per country) because:
    - cross-country anomalies are the primary concern
    - many countries have too few data points for reliable per-group stats
    Columns with IQR=0 (constant series) are skipped.
    """
    numeric_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in _NON_MEASUREMENT_COLS
    ]

    col_flags: dict[str, pd.Series] = {}
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo = q1 - iqr_multiplier * iqr
        hi = q3 + iqr_multiplier * iqr
        col_flags[col] = df[col].notna() & ((df[col] < lo) | (df[col] > hi))

    if not col_flags:
        return pd.DataFrame(columns=list(df.columns) + ["outlier_cols"])

    flags_df = pd.DataFrame(col_flags)
    any_outlier: pd.Series = flags_df.any(axis=1)
    flagged = df[any_outlier].copy()

    flags_df_flagged = flags_df[any_outlier]
    flagged["outlier_cols"] = flags_df_flagged.apply(
        lambda row: [c for c in flags_df_flagged.columns if row[c]], axis=1
    )

    return flagged.reset_index(drop=True)


def validate_outliers(df: pd.DataFrame, iqr_multiplier: float = 1.5) -> OutlierReport:
    """Run both domain-bound and IQR outlier checks; return a combined report."""
    domain_df = detect_domain_outliers(df)
    stat_df = detect_statistical_outliers(df, iqr_multiplier=iqr_multiplier)

    summary = {
        "total_rows": len(df),
        "domain_violations": len(domain_df),
        "statistical_outliers": len(stat_df),
    }

    return OutlierReport(
        domain_violations=domain_df,
        statistical_outliers=stat_df,
        summary=summary,
    )
