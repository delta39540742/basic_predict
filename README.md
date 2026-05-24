# Predicting Elementary School Completion Rate

A supervised machine learning project that forecasts the **primary school completion rate** (% of relevant age group) for 194 countries using World Bank panel data (1995–2023).

---

## Results

| Model | MAE (pp) | RMSE (pp) | R² |
|---|---|---|---|
| Mean (lower bound) | 15.74 | 19.18 | -0.06 |
| Persistence (cr_lag1) | 2.65 | 4.61 | 0.939 |
| Linear Regression | 2.81 | 4.57 | 0.940 |
| Ridge | 2.81 | 4.57 | 0.940 |
| Lasso | 2.78 | 4.56 | 0.940 |
| Gradient Boosting | 2.72 | 4.48 | 0.942 |
| **Random Forest** | **2.76** | **4.42** | **0.944** |

> MAE and RMSE are in percentage points (pp). Test set: 2018–2023.

**Random Forest** achieves the best RMSE and R². Gradient Boosting edges it on MAE. Both improve meaningfully over the Persistence baseline on RMSE (-4%) while staying competitive on MAE.

---

## Dataset

Two datasets from the **World Bank World Development Indicators (WDI)**:

### 1. Primary School Completion Rate
- **Indicator**: `SE.PRM.CMPT.FE.ZS` — Primary completion rate, female (% of relevant age group)
- **Definition**: Number of new entrants in the last grade of primary education divided by the population at the entrance age for that grade (gross intake ratio)
- **Original source**: UNESCO Institute for Statistics (UIS) — accessed via [UIS Data Browser](https://databrowser.uis.unesco.org/resources)
- **Download**: World Bank DataBank — date accessed 2026-03-19

### 2. GDP
- **Indicator**: `NY.GDP.MKTP.CD` — GDP (current US$)
- **Definition**: Total gross domestic product at current prices (no inflation adjustment), in United States dollars
- **Original source**: National Statistical Organizations, Central Banks, OECD, World Bank staff estimates
- **Download**: World Bank DataBank

### Merged dataset
- **Coverage**: 194 countries, 1995–2023 (29 years)
- **Raw rows**: 5,626 (balanced panel, ~194 rows/year)
- **Target**: `completion_rate` — renamed from `SE.PRM.CMPT.FE.ZS`
- **Split**: Train 1995–2017 (4,462 rows, 79%) / Test 2018–2023 (1,164 rows, 21%)

---

## Pipeline

```
Raw data
  └─ src/preprocessing/     -- merge, clean, impute GDP/completion_rate
       └─ data/processed/merged_clean.csv

Feature Engineering
  └─ src/features/engineering.py   -- lag, rolling, delta, temporal, encoding
       └─ data/processed/featured.csv

Feature Selection
  └─ src/features/feature_selection.py  -- correlation + RF importance + VIF
       └─ data/processed/featured_selected.csv  (9 features)

Normalization
  └─ src/features/normalize.py    -- RobustScaler on numeric features
       └─ data/processed/featured_scaled.csv

Train / Test Split
  └─ src/models/split.py          -- temporal split at 2018
       └─ data/processed/train.csv
       └─ data/processed/test.csv

Baseline Models
  └─ src/models/baseline.py       -- Mean, Persistence, Linear Regression
       └─ data/processed/baseline_metrics.csv

Model Improvement
  └─ src/models/train.py          -- Ridge, Lasso, RF, GBM + CV tuning
       └─ data/processed/model_metrics.csv
       └─ data/processed/model_predictions.csv

Interpretation
  └─ src/models/interpret.py      -- error breakdown by region / income / year / country
       └─ data/processed/interpret_error_by_*.csv

Dashboard
  └─ app.py                       -- Streamlit interactive dashboard
```

---

## Selected Features (9)

| Feature | Description | Type |
|---|---|---|
| `cr_lag1` | Completion rate, 1-year lag | Autoregressive |
| `cr_delta1` | CR momentum: cr_lag1 - cr_lag2 | Delta |
| `log_gdp_lag1` | Log GDP per capita, 1-year lag | Economic |
| `gdp_growth_rate` | GDP YoY growth rate | Economic |
| `year_norm` | Year normalized to [0, 1] | Temporal |
| `income_ord` | Income group ordinal (0–3) | Structural |
| `region_Europe & Central Asia` | Region dummy | Structural |
| `region_Latin America & Caribbean` | Region dummy | Structural |
| `region_Sub-Saharan Africa` | Region dummy | Structural |

**Note:** `cr_lag1` dominates RF feature importance (~82%). This is expected for AR panel data — year-over-year changes in completion rate are small and driven mostly by the previous year's value.

---

## Key Findings

- **AR dominance**: The lagged completion rate (`cr_lag1`) explains ~82% of RF importance. Annual changes are small and near-unpredictable with current features (max |correlation| of residuals with contextual features = 0.098).
- **Regional difficulty**: South Asia is hardest to predict (MAE ~4.1 pp); North America is easiest (~1.5 pp).
- **Income group**: RF outperforms linear models for Low income countries (MAE 2.22 vs 2.53 pp) — non-linearities matter more in developing economies.
- **Systematic bias**: All models slightly over-predict (actual < predicted) — completion rates grew slower than expected in 2018–2023, likely due to COVID-19 disruptions (2022 has the highest MAE of the test years).
- **Hardest countries**: St. Kitts and Nevis (11.4 pp), Rwanda (9.9 pp), Nepal (8.8 pp) — small island states and countries with rapid structural changes.

---

## Project Structure

```
predict_elementary_school_completion_rate/
├── app.py                          # Streamlit dashboard
├── data/
│   └── processed/                  # All intermediate and output CSVs
├── src/
│   ├── preprocessing/
│   │   ├── basic_preprocessing.py
│   │   ├── clean_data.py
│   │   ├── gdp_preprocessing.py
│   │   ├── imputation.py
│   │   ├── integration.py
│   │   ├── transformation.py
│   │   └── validation.py
│   ├── eda/
│   │   ├── correlation_analysis.py
│   │   ├── country_analysis.py
│   │   ├── dataset_overview.py
│   │   ├── distribution_analysis.py
│   │   ├── feature_relationship_analysis.py
│   │   ├── missing_analysis.py
│   │   ├── outlier_analysis.py
│   │   ├── report_generator.py
│   │   ├── time_series_analysis.py
│   │   └── visualization.py
│   ├── features/
│   │   ├── encoding.py             # Ordinal + one-hot encoding
│   │   ├── engineering.py          # Lag, rolling, delta, temporal features
│   │   ├── feature_selection.py    # Correlation + RF importance + VIF
│   │   ├── normalize.py            # RobustScaler documentation
│   │   ├── scaling.py              # Train-safe fit/apply scaler
│   │   └── selection.py
│   └── models/
│       ├── baseline.py             # Mean, Persistence, LinearRegression
│       ├── interpret.py            # Error breakdown by dimension
│       ├── split.py                # Temporal train/test split
│       └── train.py                # Ridge, Lasso, RF, GBM with CV tuning
```

---

## Running the Pipeline

Each step can be run independently from the project root:

```bash
# 1. Feature engineering
python -m src.features.engineering

# 2. Feature selection
python -m src.features.feature_selection

# 3. Normalization
python -m src.features.normalize

# 4. Train/test split
python -m src.models.split

# 5. Baseline models
python -m src.models.baseline

# 6. Model improvement (Ridge, Lasso, RF, GBM)
python -m src.models.train

# 7. Interpretation
python -m src.models.interpret

# 8. Dashboard
streamlit run app.py
```

---

## Cross-Validation Strategy

Year-based expanding window (3 folds) on the training set to avoid forward-looking leakage:

```
Fold 1: train 1995-2011  |  val 2012-2013
Fold 2: train 1995-2013  |  val 2014-2015
Fold 3: train 1995-2015  |  val 2016-2017
```

Hyperparameters are selected by minimum average MAE across folds, then the model is refit on the full train set (1995–2017) before final evaluation on test (2018–2023).

---

## Dashboard

The Streamlit dashboard (`app.py`) provides 4 interactive pages:

| Page | Content |
|---|---|
| **Model Overview** | Metrics table for all 7 models, MAE bar chart |
| **Predictions Explorer** | Actual vs Predicted scatter, country-level time series, residuals per year |
| **Error Analysis** | MAE + bias breakdown by Region, Income Group, and Year |
| **Country Rankings** | Top-N hardest/easiest countries (filterable by region), full sortable table |

```bash
streamlit run app.py
# Opens at http://localhost:8501
```

---

## Dependencies

```
pandas
numpy
scikit-learn
streamlit
plotly
```

Install with:

```bash
pip install pandas numpy scikit-learn streamlit plotly
```
