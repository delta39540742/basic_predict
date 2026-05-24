"""
Feature Selection pipeline (4 bước).

Pipeline
--------
Bước 1 — Variance filter
    Loại feature gần hằng số (variance < threshold).
    Áp dụng cho dummy/binary columns có quá ít quan sát dương.

Bước 2 — Random Forest importance
    Fit RandomForestRegressor để tính MDI importance.
    Dùng làm điểm tham chiếu cho bước 3 và 4.

Bước 3 — Pairwise correlation filter (multicollinearity)
    Tìm cặp feature có |r| >= corr_threshold (default 0.95).
    Trong mỗi cặp, giữ feature có RF importance cao hơn, loại cái còn lại.

Bước 4 — Importance cutoff
    Loại feature có normalized importance < min_importance (default 0.005).

Output
------
  data/processed/feature_scores.csv   — bảng điểm đầy đủ từng feature
  data/processed/selected_features.json — danh sách feature được chọn
  data/processed/featured_selected.csv  — dataset chỉ gồm feature được chọn

Chạy từ project root:
  python -m src.features.feature_selection
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold

from src.features.selection import (
    FLAG_COLS, ID_COLS, RAW_COLS, TARGET,
    drop_nan_rows, get_feature_cols, split_X_y,
)

logger = logging.getLogger(__name__)


# ── Kết quả trung gian ────────────────────────────────────────────────────────

@dataclass
class SelectionResult:
    """Kết quả đầy đủ của pipeline feature selection."""
    all_features: list[str]
    dropped_by_variance: list[str]
    dropped_by_multicollinearity: list[str]
    corr_pairs: list[tuple[str, str, float]]   # (feat_a, feat_b, |r|)
    dropped_by_importance: list[str]
    selected: list[str]
    scores: pd.DataFrame   # bảng điểm từng feature

    def print_report(self) -> None:
        sep = "-" * 62
        print("\n" + "=" * 62)
        print("FEATURE SELECTION REPORT")
        print("=" * 62)

        print(f"\n  {'Total input features':<38}: {len(self.all_features)}")
        print(f"  {'Dropped - Variance filter':<38}: {len(self.dropped_by_variance)}")
        print(f"  {'Dropped - Multicollinearity filter':<38}: "
              f"{len(self.dropped_by_multicollinearity)}")
        print(f"  {'Dropped - Importance/Corr cutoff':<38}: {len(self.dropped_by_importance)}")
        print(f"  {'Selected features':<38}: {len(self.selected)}")

        if self.dropped_by_variance:
            print("\n[Step 1] Dropped by Variance filter:")
            for f in self.dropped_by_variance:
                var = self.scores.set_index("feature")["variance"].get(f, float("nan"))
                print(f"  - {f}  (variance={var:.4f})")

        if self.corr_pairs:
            print("\n[Step 3] Highly correlated pairs (|r| >= threshold):")
            for a, b, r in sorted(self.corr_pairs, key=lambda x: -x[2]):
                print(f"  {a} <-> {b}  |r|={r:.3f}")
            if self.dropped_by_multicollinearity:
                print(f"  => Dropped: {self.dropped_by_multicollinearity}")

        if self.dropped_by_importance:
            print("\n[Step 4] Dropped by Importance/Corr cutoff:")
            sc = self.scores.set_index("feature")
            for f in self.dropped_by_importance:
                imp = sc["rf_importance"].get(f, float("nan"))
                pcorr = sc["abs_pearson"].get(f, float("nan"))
                print(f"  - {f}  (importance={imp:.4f}, |pearson|={pcorr:.3f})")

        print("\n" + sep)
        print("FEATURE SCORES (sorted by RF importance)")
        print(sep)
        cols_to_show = ["feature", "rf_importance", "variance", "abs_pearson", "abs_spearman", "selected"]
        show = self.scores[cols_to_show].copy()
        show["rf_importance"] = show["rf_importance"].map("{:.4f}".format)
        show["variance"] = show["variance"].map("{:.4f}".format)
        show["abs_pearson"] = show["abs_pearson"].map("{:.3f}".format)
        show["abs_spearman"] = show["abs_spearman"].map("{:.3f}".format)
        print(show.to_string(index=False))

        print("\n" + sep)
        print("SELECTED FEATURES:")
        for f in self.selected:
            print(f"  + {f}")
        print("=" * 62)


# ── Bước 1: Variance filter ───────────────────────────────────────────────────

def _variance_filter(
    X: pd.DataFrame,
    threshold: float,
) -> tuple[list[str], list[str]]:
    sel = VarianceThreshold(threshold=threshold)
    sel.fit(X)
    kept = X.columns[sel.get_support()].tolist()
    dropped = X.columns[~sel.get_support()].tolist()
    return kept, dropped


# ── Bước 2: RF importance ─────────────────────────────────────────────────────

def _rf_importance(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int,
    random_state: int,
) -> pd.Series:
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        min_samples_leaf=5,
    )
    rf.fit(X.fillna(X.median()), y)
    return pd.Series(rf.feature_importances_, index=X.columns)


# ── Bước 3: Pairwise correlation filter ──────────────────────────────────────

def _pairwise_corr_filter(
    X: pd.DataFrame,
    importance: pd.Series,
    threshold: float,
) -> tuple[list[str], list[tuple[str, str, float]], list[str]]:
    """Tìm các cặp tương quan cao, loại feature kém quan trọng hơn trong mỗi cặp."""
    corr = X.corr().abs()
    cols = corr.columns.tolist()

    high_pairs: list[tuple[str, str, float]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if r >= threshold:
                high_pairs.append((cols[i], cols[j], float(r)))

    to_drop: set[str] = set()
    for feat_a, feat_b, _ in sorted(high_pairs, key=lambda x: -x[2]):
        if feat_a in to_drop or feat_b in to_drop:
            continue
        imp_a = importance.get(feat_a, 0.0)
        imp_b = importance.get(feat_b, 0.0)
        loser = feat_b if imp_a >= imp_b else feat_a
        to_drop.add(loser)
        logger.debug(
            "  multicollinearity: drop %s (imp=%.4f) over %s (imp=%.4f)",
            loser, importance.get(loser, 0),
            feat_a if loser == feat_b else feat_b,
            importance.get(feat_a if loser == feat_b else feat_b, 0),
        )

    kept = [c for c in cols if c not in to_drop]
    return kept, high_pairs, list(to_drop)


# ── Bước 4: Importance cutoff (hybrid: importance OR correlation) ─────────────

def _importance_cutoff(
    features: list[str],
    importance: pd.Series,
    min_importance: float,
    target_corr: pd.DataFrame | None = None,
    min_corr: float = 0.10,
) -> tuple[list[str], list[str]]:
    """Giữ feature nếu thoả MỘT trong hai điều kiện:

    1. RF importance (raw) >= min_importance
    2. |Pearson correlation với target| >= min_corr

    Tiêu chí kết hợp này cần thiết khi có feature AR như cr_lag1 (~97% importance)
    khiến các feature contextual (GDP, Region) bị che khuất hoàn toàn dù có
    tương quan có ý nghĩa với target.
    """
    kept, dropped = [], []
    for f in features:
        imp_ok = importance.get(f, 0.0) >= min_importance
        corr_ok = (
            target_corr is not None
            and float(target_corr["abs_pearson"].get(f, 0.0)) >= min_corr
        )
        (kept if imp_ok or corr_ok else dropped).append(f)
    return kept, dropped


# ── Correlation với target (dùng cho report) ─────────────────────────────────

def _target_correlation(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    pearson = X.corrwith(y, method="pearson").rename("pearson")
    spearman = X.corrwith(y, method="spearman").rename("spearman")
    return pd.concat([pearson, spearman], axis=1).assign(
        abs_pearson=lambda d: d["pearson"].abs(),
        abs_spearman=lambda d: d["spearman"].abs(),
    )


# ── Pipeline chính ────────────────────────────────────────────────────────────

def select_features(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    *,
    variance_threshold: float = 0.01,
    corr_threshold: float = 0.95,
    min_importance: float = 0.001,
    min_corr: float = 0.10,
    n_estimators: int = 300,
    random_state: int = 42,
) -> SelectionResult:
    """
    Chay toan bo 4-buoc feature selection pipeline.

    Parameters
    ----------
    df                 : DataFrame tu featured.csv (da qua drop_nan_rows)
    feature_cols       : danh sach feature can xet; None -> get_feature_cols(df)
    variance_threshold : nguong variance toi thieu (default 0.01)
    corr_threshold     : nguong |r| de coi la multicollinear (default 0.95)
    min_importance     : nguong RF importance toi thieu (default 0.001)
    min_corr           : nguong |Pearson| toi thieu cho tieu chi hybrid (default 0.10)
    n_estimators       : so cay Random Forest (default 300)
    random_state       : seed

    Returns
    -------
    SelectionResult chua danh sach feature duoc chon va bang diem.
    """
    if feature_cols is None:
        feature_cols = get_feature_cols(df)

    X, y = split_X_y(df, feature_cols)
    logger.info("select_features: %d features, %d samples", len(feature_cols), len(df))

    # ── Bước 1: Variance filter ───────────────────────────────────────────────
    after_var, dropped_by_var = _variance_filter(X, variance_threshold)
    logger.info("Step 1 - Variance filter: dropped %d feature(s): %s", len(dropped_by_var), dropped_by_var)

    # ── Bước 2: RF importance (trên tất cả feature, trước khi filter) ─────────
    logger.info("Step 2 - Fitting Random Forest (%d trees)...", n_estimators)
    importance_all = _rf_importance(X, y, n_estimators, random_state)
    logger.info("Step 2 - RF done. Top-3: %s", importance_all.nlargest(3).to_dict())

    # ── Bước 3: Pairwise correlation filter ───────────────────────────────────
    X_after_var = X[after_var]
    importance_after_var = importance_all[after_var]
    after_corr, high_pairs, dropped_by_corr = _pairwise_corr_filter(
        X_after_var, importance_after_var, corr_threshold
    )
    logger.info(
        "Step 3 - Multicollinearity: %d high pairs, dropped %d: %s",
        len(high_pairs), len(dropped_by_corr), dropped_by_corr,
    )

    # ── Bước 4: Importance cutoff (hybrid) ───────────────────────────────────
    # Giu feature neu importance >= min_importance HOAC |Pearson| >= min_corr.
    # Can thiet vi cr_lag1 (~97% importance) che khuat cac feature contextual.
    target_corr_df = _target_correlation(X[after_corr], y)
    after_imp, dropped_by_imp = _importance_cutoff(
        after_corr, importance_all, min_importance,
        target_corr=target_corr_df, min_corr=min_corr,
    )
    logger.info(
        "Step 4 - Importance/Corr cutoff: dropped %d: %s",
        len(dropped_by_imp), dropped_by_imp,
    )

    selected = after_imp

    # ── Bảng điểm ─────────────────────────────────────────────────────────────
    target_corr = _target_correlation(X, y)
    scores = pd.DataFrame({
        "feature": feature_cols,
        "variance": X.var().values,
        "rf_importance": [importance_all.get(f, 0.0) for f in feature_cols],
        "abs_pearson": [target_corr["abs_pearson"].get(f, float("nan")) for f in feature_cols],
        "abs_spearman": [target_corr["abs_spearman"].get(f, float("nan")) for f in feature_cols],
    })
    scores["selected"] = scores["feature"].isin(selected)
    scores = scores.sort_values("rf_importance", ascending=False).reset_index(drop=True)

    return SelectionResult(
        all_features=feature_cols,
        dropped_by_variance=dropped_by_var,
        dropped_by_multicollinearity=dropped_by_corr,
        corr_pairs=high_pairs,
        dropped_by_importance=dropped_by_imp,
        selected=selected,
        scores=scores,
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def run(
    filepath: str | Path = "data/processed/featured.csv",
    scores_path: str | Path = "data/processed/feature_scores.csv",
    selected_path: str | Path = "data/processed/selected_features.json",
    out_dataset_path: str | Path = "data/processed/featured_selected.csv",
    **kwargs,
) -> SelectionResult:
    """Load featured.csv, chạy selection, lưu kết quả."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    df = pd.read_csv(filepath)
    df = drop_nan_rows(df)
    logger.info("Loaded: %d rows, %d countries", len(df), df["Country Code"].nunique())

    result = select_features(df, **kwargs)
    result.print_report()

    # Lưu bảng điểm
    Path(scores_path).parent.mkdir(parents=True, exist_ok=True)
    result.scores.to_csv(scores_path, index=False)
    logger.info("Saved scores: %s", scores_path)

    # Lưu danh sách feature được chọn
    with open(selected_path, "w", encoding="utf-8") as f:
        json.dump(result.selected, f, indent=2, ensure_ascii=False)
    logger.info("Saved selected features (%d): %s", len(result.selected), selected_path)

    # Lưu dataset với feature được chọn (+ id + target + flags)
    keep_cols = ID_COLS + [TARGET] + result.selected + FLAG_COLS
    # Giữ thêm Region/IncomeGroup để dễ phân tích về sau
    for col in ("Region", "IncomeGroup"):
        if col in df.columns and col not in keep_cols:
            keep_cols.append(col)
    keep_cols = [c for c in keep_cols if c in df.columns]
    df_out = df[keep_cols].copy()
    df_out.to_csv(out_dataset_path, index=False)
    logger.info("Saved dataset: %s (%d rows, %d cols)", out_dataset_path, len(df_out), len(keep_cols))

    return result


if __name__ == "__main__":
    run()
