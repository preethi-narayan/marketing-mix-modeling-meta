# app.py — Streamlit MMM Simulator

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from statsmodels.api import OLS, add_constant

from marketing_mix_model.utils import load_and_prepare_data, COLUMN_RENAME_MAP
from marketing_mix_model.adstock import apply_adstock
from marketing_mix_model.modeling import calculate_roi  # use existing ROI helper

# config
st.set_page_config(page_title="Marketing Mix Budget Simulator", layout="wide")

DATA_PATH = "marketing_mix_model/data/dt_simulated_weekly.csv"
MEDIA_VARS = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
CONTROL_VARS = ["competitor_sales_B"]
BEST_DECAYS = {"tv_S": 0.3, "ooh_S": 0.7, "print_S": 0.1, "facebook_S": 0.2, "search_S": 0.6}

FRIENDLY = {var: COLUMN_RENAME_MAP.get(var, var) for var in MEDIA_VARS}
FRIENDLY["sales"] = COLUMN_RENAME_MAP.get("sales", "Actual Sales")
FRIENDLY["predicted_sales"] = COLUMN_RENAME_MAP.get("predicted_sales", "Predicted Sales")


def money(x):
    try:
        return f"${x:,.0f}"
    except Exception:
        return x

def pct(x):
    try:
        return f"{x:.1f}%"
    except Exception:
        return x

def build_ols(df):
    """Fit OLS on adstocked media + controls."""
    X = df[[f"{v}_adstock" for v in MEDIA_VARS] + CONTROL_VARS]
    X = add_constant(X)
    y = df["sales"]
    return OLS(y, X).fit(), X, y

def make_adstock(df):
    """Apply per-channel adstock to df in-place; returns df for chaining."""
    for var in MEDIA_VARS:
        df[f"{var}_adstock"] = apply_adstock(df, [var], decay=BEST_DECAYS[var])[f"{var}_adstock"]
    return df

def simulate_allocations(df, allocations_pct, weekly_total_budget, model):
    """
    Take allocation % per channel + weekly total budget.
    Overwrite each media column to a flat weekly spend per allocation.
    Recompute adstock and predict scenario sales.
    """
    df_scn = df.copy()
    for var in MEDIA_VARS:
        df_scn[var] = weekly_total_budget * (allocations_pct[var] / 100.0)

    make_adstock(df_scn)
    X_sim = add_constant(df_scn[[f"{v}_adstock" for v in MEDIA_VARS] + CONTROL_VARS])
    df_scn["scenario_pred"] = model.predict(X_sim)
    return df_scn

def normalize_to_100(d):
    s = sum(d.values()) or 1
    out = {k: int(round(v / s * 100)) for k, v in d.items()}
    drift = 100 - sum(out.values())
    if drift != 0:
        # nudge the largest bucket to fix rounding drift
        biggest = max(out, key=lambda k: out[k])
        out[biggest] = max(0, out[biggest] + drift)
    return out

# header
st.title("Marketing Mix Modeling — Budget Reallocation Simulator")
st.markdown(
    """
This app shows a **baseline view** of your model’s recommendations first (fit quality and channel impact),
then lets you **reallocate budget** and see the predicted change in sales.
"""
)

# baseline model fit
df = load_and_prepare_data(DATA_PATH)
make_adstock(df)                           # baseline adstock
model, X_base, y_base = build_ols(df)      # baseline model
df["baseline_pred"] = model.predict(X_base)

# default weekly total budget: sum of average weekly spends
default_weekly_total = float(sum(df[v].mean() for v in MEDIA_VARS))

# baseline snapshot (recommendations)
st.subheader("Baseline Snapshot (Model Recommendations)")

k1, k2, k3 = st.columns(3)
r2 = float(model.rsquared)
r2_adj = float(model.rsquared_adj)
k1.metric("Model R² (fit)", f"{r2:.3f}")
k2.metric("Adj. R²", f"{r2_adj:.3f}")
k3.metric("Weeks", f"{len(df):,}")

# current average allocation (historical)
avg_spend_df = pd.DataFrame({
    "Channel": [FRIENDLY[v] for v in MEDIA_VARS],
    "Avg Weekly Spend": [df[v].mean() for v in MEDIA_VARS],
})
avg_spend_df["Percent of Total"] = (avg_spend_df["Avg Weekly Spend"] / avg_spend_df["Avg Weekly Spend"].sum() * 100)

left, right = st.columns([1, 1])
with left:
    st.caption("Current allocation in the dataset (historical averages).")
    pie_current = px.pie(
        avg_spend_df, names="Channel", values="Avg Weekly Spend",
        title="Historical Average Allocation", hole=0.4
    )
    st.plotly_chart(pie_current, use_container_width=True)

# model-estimated impact per channel (ROI proxy already defined in your modeling.py)
roi_df, conf_int_df = calculate_roi(model, df, MEDIA_VARS)  # index are original var names
roi_view = roi_df.copy()

# map index to friendly names for display
index_map = {var: FRIENDLY[var] for var in MEDIA_VARS}
roi_view = roi_view.rename(index=index_map).sort_values("ROI", ascending=True)

with right:
    st.caption("Model-estimated channel impact (Coefficient × Mean Spend).")
    impact_bar = px.bar(
        roi_view.reset_index().rename(columns={"index": "Channel"}),
        x="ROI", y="Channel", orientation="h", template="plotly_white",
        title="Model-estimated Impact by Channel (ROI proxy)"
    )
    impact_bar.update_layout(xaxis_title="Impact (sales units)", yaxis_title="")
    st.plotly_chart(impact_bar, use_container_width=True)

with st.expander("How to read this"):
    st.write(
        "- **Historical Average Allocation** shows how the dataset’s weekly budget was split across channels.\n"
        "- **Model-estimated Impact** ranks channels by predicted contribution at historical spend levels "
        "(Coefficient × Mean Spend). Higher bars → larger modeled impact.\n"
        "- Use this as a baseline recommendation: channels with higher impact are candidates for more budget."
    )

# suggested allocation based on model impact (normalize positive impacts to 100%)
raw_reco = {var: max(float(roi_df.loc[var, "ROI"]), 0.0) for var in MEDIA_VARS}
if sum(raw_reco.values()) == 0:
    suggested_pct = {var: round(100 / len(MEDIA_VARS)) for var in MEDIA_VARS}
else:
    suggested_pct = normalize_to_100(raw_reco)

suggest_df = pd.DataFrame({
    "Channel": [FRIENDLY[v] for v in MEDIA_VARS],
    "Suggested % (Model)": [suggested_pct[v] for v in MEDIA_VARS],
    "Historical %": [round(p, 1) for p in avg_spend_df["Percent of Total"]]
}).sort_values("Suggested % (Model)", ascending=False)

st.markdown("#### Model-Suggested Allocation (based on impact)")
st.dataframe(suggest_df, use_container_width=True)

# scenario controls
st.sidebar.header("Scenario Inputs")
st.sidebar.caption("Set your **total weekly marketing budget**, then pick your allocation split.")

# one-time init of sliders in session_state
if "allocations" not in st.session_state:
    st.session_state.allocations = {v: round(100 / len(MEDIA_VARS)) for v in MEDIA_VARS}

# buttons to adopt suggestions or reset
b1, b2 = st.sidebar.columns(2)
if b1.button("Use Suggested"):
    st.session_state.allocations = suggested_pct
if b2.button("Reset Even"):
    st.session_state.allocations = {v: round(100 / len(MEDIA_VARS)) for v in MEDIA_VARS}

weekly_total = st.sidebar.number_input(
    "Total Weekly Budget",
    min_value=0.0, value=float(round(default_weekly_total, 0)), step=1000.0,
    help="Total weekly spend to allocate across channels."
)

# sliders reflect session_state.allocations
allocations = {}
total_pct = 0
for var in MEDIA_VARS:
    friendly = FRIENDLY[var]
    allocations[var] = st.sidebar.slider(
        f"{friendly} (%)",
        min_value=0, max_value=100,
        value=int(st.session_state.allocations[var]),
        step=5,
        help=f"Percent of total weekly budget allocated to {friendly}."
    )
    total_pct += allocations[var]

# keep session_state in sync with slider changes
st.session_state.allocations = allocations

# check sum=100
if total_pct != 100:
    st.sidebar.warning(f"⚠️ Your allocations sum to **{total_pct}%**. They must sum to 100%.")
    if st.sidebar.button("Normalize to 100%"):
        st.session_state.allocations = normalize_to_100(st.session_state.allocations)
        st.experimental_rerun()
    st.stop()

# compute scenario
st.subheader("Simulate Impact")
st.caption("Now apply your allocation split and compare predicted sales to the baseline.")
run = st.button("Simulate Impact", type="primary", use_container_width=True)

if not run:
    st.info("Review the **Baseline Snapshot** above. When ready, click **Simulate Impact** to run your scenario.")
    st.stop()

df_scn = simulate_allocations(df, st.session_state.allocations, weekly_total, model)

# KPI calculations (compare vs baseline_pred totals)
baseline_total = float(df["baseline_pred"].sum())
scenario_total = float(df_scn["scenario_pred"].sum())
lift = scenario_total - baseline_total
lift_pct = (lift / baseline_total * 100.0) if baseline_total else 0.0

k1, k2, k3 = st.columns(3)
k1.metric("Baseline Predicted Sales (sum)", money(baseline_total))
k2.metric("Scenario Predicted Sales (sum)", money(scenario_total), delta=money(lift))
k3.metric("Predicted Lift (%)", pct(lift_pct))

st.caption(
    "Baseline = model prediction using **historical average spends**. "
    "Scenario = model prediction using **your allocation** at the chosen weekly total."
)

# budget before vs after
st.subheader("Budget Before vs After (Weekly Averages)")
budgets_df = pd.DataFrame({
    "Channel": [FRIENDLY[v] for v in MEDIA_VARS],
    "Historical Avg Weekly Spend": [df[v].mean() for v in MEDIA_VARS],
    "Scenario Avg Weekly Spend": [weekly_total * (st.session_state.allocations[v] / 100.0) for v in MEDIA_VARS],
})
budgets_long = budgets_df.melt(id_vars="Channel", var_name="Scenario", value_name="Spend")
bar = px.bar(
    budgets_long, x="Spend", y="Channel", color="Scenario", barmode="group",
    orientation="h", template="plotly_white"
)
bar.update_layout(xaxis_title="Spend (per week)", yaxis_title="")
st.plotly_chart(bar, use_container_width=True)

with st.expander("What this shows"):
    st.write(
        "- **Historical Avg Weekly Spend** is the dataset’s average per channel.\n"
        "- **Scenario Avg Weekly Spend** is how your **Total Weekly Budget** is split by the sliders.\n"
        "- We keep dates/controls fixed; only weekly media spend changes, and adstock is recomputed."
    )

# sales over time
st.subheader("Sales Over Time — Actual vs Baseline vs Scenario")
plot_df = pd.DataFrame({
    "date": df["date"],
    COLUMN_RENAME_MAP.get("sales", "Actual Sales"): df["sales"],
    "Baseline Predicted Sales": df["baseline_pred"],
    "Scenario Predicted Sales": df_scn["scenario_pred"],
})

lines = go.Figure()
lines.add_trace(go.Scatter(
    x=plot_df["date"], y=plot_df[COLUMN_RENAME_MAP.get("sales", "Actual Sales")],
    mode="lines", name="Actual Sales", line=dict(width=2)
))
lines.add_trace(go.Scatter(
    x=plot_df["date"], y=plot_df["Baseline Predicted Sales"],
    mode="lines", name="Baseline Predicted Sales", line=dict(dash="dash")
))
lines.add_trace(go.Scatter(
    x=plot_df["date"], y=plot_df["Scenario Predicted Sales"],
    mode="lines", name="Scenario Predicted Sales", line=dict(dash="dot")
))
lines.update_layout(
    xaxis_title="Week", yaxis_title="Sales",
    template="plotly_white", hovermode="x unified"
)
st.plotly_chart(lines, use_container_width=True)

with st.expander("What this shows"):
    st.write(
        "- **Actual Sales**: observed sales in the dataset.\n"
        "- **Baseline Predicted Sales**: model’s prediction at historical average spends.\n"
        "- **Scenario Predicted Sales**: model’s prediction if each week used your chosen budget split."
    )

# table - first 10 rows
st.subheader("Sample Rows (Top 10)")
sample = pd.DataFrame({
    "Week": df["date"].dt.strftime("%Y-%m-%d"),
    COLUMN_RENAME_MAP.get("sales", "Actual Sales"): df["sales"],
    "Baseline Predicted Sales": df["baseline_pred"],
    "Scenario Predicted Sales": df_scn["scenario_pred"],
})
st.dataframe(sample.head(10), use_container_width=True)

with st.expander("Notes / Assumptions"):
    st.markdown(
        """
- This is a **what-if** simulator using a simple OLS MMM on **adstocked** spends.
- **Adstock decays** are fixed: TV 0.3, OOH 0.7, Print 0.1, Facebook 0.2, Search 0.6.
- We do not model seasonality or diminishing returns here; treat results as directional.
- Dataset is **simulated** (Meta Robyn), so insights are illustrative.
        """
    )
