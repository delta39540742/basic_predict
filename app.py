"""
Elementary School Completion Rate -- Forecast Dashboard

Run from project root:
  streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Completion Rate Forecast",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ──────────────────────────────────────────────────────────────────

MODELS = ["ridge", "lasso", "randomforest", "gradientboosting"]
MODEL_LABELS = {
    "ridge":            "Ridge",
    "lasso":            "Lasso",
    "randomforest":     "Random Forest",
    "gradientboosting": "Gradient Boosting",
}
MODEL_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
BEST_MODEL = "randomforest"


# ── Data loading ───────────────────────────────────────────────────────────────

@st.cache_data
def load_all() -> tuple:
    pred = pd.read_csv("data/processed/model_predictions.csv")
    meta = pd.read_csv("data/processed/featured_selected.csv")[
        ["Country Code", "year", "Region", "IncomeGroup"]
    ]
    pred = pred.merge(meta, on=["Country Code", "year"], how="left")
    for m in MODELS:
        pred[f"err_{m}"]    = pred["completion_rate"] - pred[f"pred_{m}"]
        pred[f"abserr_{m}"] = pred[f"err_{m}"].abs()

    bl = pd.read_csv("data/processed/baseline_metrics.csv")
    ml = pd.read_csv("data/processed/model_metrics.csv")
    all_metrics = pd.concat([bl, ml], ignore_index=True)

    err_region  = pd.read_csv("data/processed/interpret_error_by_region.csv")
    err_income  = pd.read_csv("data/processed/interpret_error_by_income.csv")
    err_year    = pd.read_csv("data/processed/interpret_error_by_year.csv")
    err_country = pd.read_csv("data/processed/interpret_error_by_country.csv")

    return pred, all_metrics, err_region, err_income, err_year, err_country


pred, all_metrics, err_region, err_income, err_year, err_country = load_all()


# ── Sidebar ────────────────────────────────────────────────────────────────────

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Page",
    ["Model Overview", "Predictions Explorer", "Error Analysis", "Country Rankings"],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Dataset: 194 countries, 1995-2023\n\n"
    "Train: 1995-2017 | Test: 2018-2023\n\n"
    "Target: primary school completion rate (%)"
)


# ── Page 1: Model Overview ─────────────────────────────────────────────────────

if page == "Model Overview":
    st.title("Model Overview")

    # Headline metrics
    rf   = all_metrics.loc[all_metrics["model"] == "RandomForest"].iloc[0]
    pers = all_metrics.loc[all_metrics["model"] == "Persistence(lag1)"].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Model", "Random Forest")
    c2.metric(
        "RF MAE (pp)", f"{rf['MAE']:.4f}",
        delta=f"{rf['MAE'] - pers['MAE']:+.4f} vs Persistence",
    )
    c3.metric(
        "RF RMSE (pp)", f"{rf['RMSE']:.4f}",
        delta=f"{rf['RMSE'] - pers['RMSE']:+.4f} vs Persistence",
        delta_color="inverse",
    )
    c4.metric("RF R2", f"{rf['R2']:.4f}")

    st.markdown("---")

    # Metrics table
    st.subheader("All-model comparison (test set 2018-2023)")

    display = all_metrics.copy()
    display["model"] = display["model"].replace({
        "Persistence(lag1)": "Persistence (cr_lag1)",
        "LinearRegression":  "Linear Regression",
        "RandomForest":      "Random Forest",
        "GradientBoosting":  "Gradient Boosting",
    })
    display = display.rename(columns={"model": "Model"}).set_index("Model")

    best_mae = display["MAE"].min()

    def _highlight(row):
        color = "background-color: #d4edda; font-weight: bold" if row["MAE"] == best_mae else ""
        return [color] * len(row)

    st.dataframe(
        display.style
        .format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R2": "{:.4f}"})
        .apply(_highlight, axis=1),
        use_container_width=True,
        height=280,
    )
    st.caption("Green row = best MAE. Units: percentage points (pp).")

    # MAE bar chart
    st.markdown("---")
    st.subheader("MAE Comparison")
    fig = px.bar(
        all_metrics.assign(model=all_metrics["model"].replace({
            "Persistence(lag1)": "Persistence",
            "LinearRegression":  "Linear Regression",
            "RandomForest":      "Random Forest",
            "GradientBoosting":  "Gradient Boosting",
        })),
        x="model", y="MAE",
        color="MAE",
        color_continuous_scale="RdYlGn_r",
        text="MAE",
        labels={"model": "", "MAE": "MAE (pp)"},
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_layout(showlegend=False, height=420, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)


# ── Page 2: Predictions Explorer ──────────────────────────────────────────────

elif page == "Predictions Explorer":
    st.title("Predictions Explorer")

    # Controls
    ctrl1, ctrl2 = st.columns([1, 2])
    with ctrl1:
        sel_model = st.selectbox(
            "Model",
            MODELS,
            format_func=lambda k: MODEL_LABELS[k],
            index=MODELS.index(BEST_MODEL),
        )
        sel_regions = st.multiselect(
            "Filter Region",
            sorted(pred["Region"].dropna().unique()),
            default=sorted(pred["Region"].dropna().unique()),
        )

    pred_f = pred[pred["Region"].isin(sel_regions)] if sel_regions else pred

    # Scatter: actual vs predicted
    with ctrl2:
        st.subheader("Actual vs Predicted")

    fig_sc = px.scatter(
        pred_f,
        x="completion_rate",
        y=f"pred_{sel_model}",
        color="Region",
        hover_data={"Country Name": True, "year": True,
                    f"err_{sel_model}": ":.3f",
                    "completion_rate": ":.3f",
                    f"pred_{sel_model}": ":.3f"},
        labels={
            "completion_rate": "Actual (%)",
            f"pred_{sel_model}": "Predicted (%)",
            f"err_{sel_model}": "Residual (pp)",
        },
        opacity=0.55,
        height=480,
    )
    lo = float(pred_f["completion_rate"].min())
    hi = float(pred_f["completion_rate"].max())
    fig_sc.add_shape(
        type="line", x0=lo, y0=lo, x1=hi, y1=hi,
        line=dict(color="black", dash="dash", width=1.5),
    )
    fig_sc.update_layout(legend=dict(orientation="h", y=-0.18))
    st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown("---")

    # Country time series
    st.subheader("Country Time Series")
    countries = sorted(pred["Country Name"].dropna().unique())
    default_idx = countries.index("Viet Nam") if "Viet Nam" in countries else 0
    sel_country = st.selectbox("Select Country", countries, index=default_idx)

    df_c = pred[pred["Country Name"] == sel_country].sort_values("year")

    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=df_c["year"], y=df_c["completion_rate"],
        name="Actual", line=dict(color="black", width=3),
        mode="lines+markers",
    ))
    for m, color in zip(MODELS, MODEL_COLORS):
        fig_ts.add_trace(go.Scatter(
            x=df_c["year"], y=df_c[f"pred_{m}"],
            name=MODEL_LABELS[m],
            line=dict(dash="dash", color=color, width=1.8),
            mode="lines+markers",
        ))
    fig_ts.update_layout(
        title=f"{sel_country} -- Actual vs Model Predictions (2018-2023)",
        xaxis_title="Year",
        yaxis_title="Completion Rate (%)",
        height=420,
        xaxis=dict(tickmode="array", tickvals=df_c["year"].tolist()),
        legend=dict(orientation="h", y=-0.22),
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    # Residuals for the selected country
    if not df_c.empty:
        st.subheader(f"Residuals by Year -- {sel_country}")
        res_df = pd.DataFrame({
            "year": df_c["year"].values,
            **{MODEL_LABELS[m]: df_c[f"err_{m}"].values for m in MODELS},
        })
        res_melt = res_df.melt("year", var_name="Model", value_name="Residual (pp)")
        fig_res = px.bar(
            res_melt, x="year", y="Residual (pp)", color="Model",
            barmode="group",
            color_discrete_sequence=MODEL_COLORS,
            height=340,
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_res.update_layout(
            xaxis=dict(tickmode="array", tickvals=df_c["year"].tolist()),
        )
        st.plotly_chart(fig_res, use_container_width=True)
        st.caption("Residual = Actual - Predicted. Positive = under-predict. Negative = over-predict.")


# ── Page 3: Error Analysis ─────────────────────────────────────────────────────

elif page == "Error Analysis":
    st.title("Error Analysis")

    tab1, tab2, tab3 = st.tabs(["By Region", "By Income Group", "By Year"])

    # ── Tab 1: By Region ───────────────────────────────────────────────────────
    with tab1:
        st.subheader("MAE by Region")
        mae_cols_r = [f"MAE_{m}" for m in MODELS]
        mel_r = err_region.melt(
            id_vars="Region",
            value_vars=mae_cols_r,
            var_name="Model", value_name="MAE (pp)",
        )
        mel_r["Model"] = mel_r["Model"].str.replace("MAE_", "").map(MODEL_LABELS)
        fig_r = px.bar(
            mel_r, x="Region", y="MAE (pp)", color="Model",
            barmode="group",
            color_discrete_sequence=MODEL_COLORS,
            height=430,
            labels={"Region": ""},
        )
        fig_r.update_layout(xaxis_tickangle=-15, legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig_r, use_container_width=True)

        st.subheader("Bias by Region  (actual - predicted)")
        bias_cols_r = [c for c in err_region.columns if c.startswith("bias_")]
        bias_r = err_region[["Region"] + bias_cols_r].set_index("Region")
        bias_r.columns = [MODEL_LABELS.get(c.replace("bias_", ""), c) for c in bias_cols_r]
        fig_bh = px.imshow(
            bias_r,
            color_continuous_scale="RdBu",
            color_continuous_midpoint=0,
            text_auto=".3f",
            aspect="auto",
            labels=dict(color="Bias (pp)"),
            height=330,
        )
        st.plotly_chart(fig_bh, use_container_width=True)
        st.caption("Negative = model over-predicts (predicted > actual). Positive = under-predicts.")

    # ── Tab 2: By Income Group ─────────────────────────────────────────────────
    with tab2:
        st.subheader("MAE by Income Group")
        mae_cols_i = [f"MAE_{m}" for m in MODELS]
        mel_i = err_income.melt(
            id_vars="IncomeGroup",
            value_vars=mae_cols_i,
            var_name="Model", value_name="MAE (pp)",
        )
        mel_i["Model"] = mel_i["Model"].str.replace("MAE_", "").map(MODEL_LABELS)
        fig_i = px.bar(
            mel_i, x="IncomeGroup", y="MAE (pp)", color="Model",
            barmode="group",
            color_discrete_sequence=MODEL_COLORS,
            height=400,
            labels={"IncomeGroup": ""},
        )
        fig_i.update_layout(legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig_i, use_container_width=True)

        st.subheader("Bias by Income Group")
        bias_cols_i = [c for c in err_income.columns if c.startswith("bias_")]
        bias_i = err_income[["IncomeGroup"] + bias_cols_i].set_index("IncomeGroup")
        bias_i.columns = [MODEL_LABELS.get(c.replace("bias_", ""), c) for c in bias_cols_i]
        fig_bh2 = px.imshow(
            bias_i,
            color_continuous_scale="RdBu",
            color_continuous_midpoint=0,
            text_auto=".3f",
            aspect="auto",
            labels=dict(color="Bias (pp)"),
            height=280,
        )
        st.plotly_chart(fig_bh2, use_container_width=True)
        st.caption("Negative = model over-predicts. Positive = under-predicts.")

    # ── Tab 3: By Year ─────────────────────────────────────────────────────────
    with tab3:
        st.subheader("MAE by Year")
        fig_y = go.Figure()
        for m, color in zip(MODELS, MODEL_COLORS):
            fig_y.add_trace(go.Scatter(
                x=err_year["year"], y=err_year[f"MAE_{m}"],
                name=MODEL_LABELS[m],
                line=dict(color=color, width=2),
                mode="lines+markers",
            ))
        fig_y.update_layout(
            xaxis_title="Year", yaxis_title="MAE (pp)", height=360,
            xaxis=dict(tickmode="array", tickvals=err_year["year"].tolist()),
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(fig_y, use_container_width=True)

        st.subheader("Prediction Bias by Year  (actual - predicted)")
        fig_by = go.Figure()
        fig_by.add_hline(y=0, line_dash="dash", line_color="gray")
        for m, color in zip(MODELS, MODEL_COLORS):
            fig_by.add_trace(go.Bar(
                x=err_year["year"], y=err_year[f"bias_{m}"],
                name=MODEL_LABELS[m],
                marker_color=color, opacity=0.75,
            ))
        fig_by.update_layout(
            barmode="group",
            xaxis_title="Year", yaxis_title="Bias (pp)", height=360,
            xaxis=dict(tickmode="array", tickvals=err_year["year"].tolist()),
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(fig_by, use_container_width=True)
        st.caption("Negative = model over-predicts (predicted > actual). Note 2022 spike -- COVID-19 aftermath.")


# ── Page 4: Country Rankings ───────────────────────────────────────────────────

elif page == "Country Rankings":
    st.title("Country Rankings by Prediction Accuracy")

    # Filters
    f1, f2, f3 = st.columns(3)
    n_hard = f1.slider("Show N hardest", 5, 40, 15)
    n_easy = f2.slider("Show N easiest", 5, 20, 10)
    sel_r  = f3.multiselect(
        "Filter Region",
        sorted(err_country["Region"].dropna().unique()),
        default=sorted(err_country["Region"].dropna().unique()),
    )

    filtered = err_country[err_country["Region"].isin(sel_r)] if sel_r else err_country

    # Hardest
    st.markdown("---")
    st.subheader(f"Top {n_hard} -- Hardest to Predict  (highest RF MAE)")
    hardest = filtered.nlargest(n_hard, "MAE_randomforest").sort_values("MAE_randomforest")
    fig_hard = px.bar(
        hardest,
        x="MAE_randomforest", y="Country Name",
        color="Region",
        orientation="h",
        labels={"MAE_randomforest": "RF MAE (pp)", "Country Name": ""},
        hover_data=["IncomeGroup", "MAE_gradientboosting", "n_rows"],
        height=max(380, n_hard * 28),
    )
    fig_hard.update_layout(legend=dict(orientation="h", y=-0.18))
    st.plotly_chart(fig_hard, use_container_width=True)

    # Easiest
    st.markdown("---")
    st.subheader(f"Top {n_easy} -- Best Predicted  (lowest RF MAE)")
    easiest = filtered.nsmallest(n_easy, "MAE_randomforest").sort_values(
        "MAE_randomforest", ascending=False
    )
    fig_easy = px.bar(
        easiest,
        x="MAE_randomforest", y="Country Name",
        color="Region",
        orientation="h",
        labels={"MAE_randomforest": "RF MAE (pp)", "Country Name": ""},
        hover_data=["IncomeGroup", "n_rows"],
        height=max(300, n_easy * 30),
    )
    fig_easy.update_layout(legend=dict(orientation="h", y=-0.18))
    st.plotly_chart(fig_easy, use_container_width=True)

    # Full sortable table
    st.markdown("---")
    st.subheader("Full Country Error Table  (sortable)")
    tbl = filtered[[
        "Country Name", "Region", "IncomeGroup", "n_rows",
        "MAE_randomforest", "MAE_gradientboosting", "MAE_ridge", "MAE_lasso",
    ]].rename(columns={
        "MAE_randomforest":     "MAE_RF",
        "MAE_gradientboosting": "MAE_GBM",
        "MAE_ridge":            "MAE_Ridge",
        "MAE_lasso":            "MAE_Lasso",
        "n_rows":               "N",
    }).reset_index(drop=True)

    st.dataframe(
        tbl.style
        .format({"MAE_RF": "{:.4f}", "MAE_GBM": "{:.4f}",
                 "MAE_Ridge": "{:.4f}", "MAE_Lasso": "{:.4f}"})
        .background_gradient(subset=["MAE_RF"], cmap="YlOrRd"),
        use_container_width=True,
        height=520,
    )
