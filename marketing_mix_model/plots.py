import matplotlib.pyplot as plt
import pandas as pd

import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt 
from marketing_mix_model.utils import COLUMN_RENAME_MAP
import plotly.graph_objects as go


def plot_actual_vs_predicted(df, model, X, rename_map=None):
    predictions = model.get_prediction(X)
    pred_summary = predictions.summary_frame(alpha=0.05)

    # identify actual column
    actual_col = "Actual Sales" if "Actual Sales" in df.columns else "sales"
    x_col = "date"

    fig = go.Figure()

    # actual
    fig.add_trace(go.Scatter(
        x=df[x_col],
        y=df[actual_col],
        mode="lines",
        name="Actual Sales",
        line=dict(color="royalblue")
    ))

    # predicted
    fig.add_trace(go.Scatter(
        x=df[x_col],
        y=pred_summary["mean"],
        mode="lines",
        name="Predicted Sales",
        line=dict(color="firebrick", dash="dash")
    ))

    # confidence interval
    fig.add_trace(go.Scatter(
        x=pd.concat([df[x_col], df[x_col][::-1]]),
        y=pd.concat([pred_summary["mean_ci_upper"], pred_summary["mean_ci_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(255, 0, 0, 0.2)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        showlegend=True,
        name="95% Confidence Interval"
    ))

    fig.update_layout(
        title="Actual vs Predicted Sales with 95% Confidence Interval",
        xaxis_title="Date",
        yaxis_title="Sales",
        hovermode="x unified"
    )
    fig.show()




import plotly.graph_objects as go
from marketing_mix_model.utils import COLUMN_RENAME_MAP

def plot_roi_bar_chart(roi_df, conf_int_df=None, df=None):
    # sort by roi value
    roi_df = roi_df.sort_values("ROI", ascending=True)

    # user-friendly names
    renamed_index = roi_df.index.to_series().map(COLUMN_RENAME_MAP)
    roi_df.index = renamed_index

    reverse_map = {v: k for k, v in COLUMN_RENAME_MAP.items()}

    lower_bounds = []
    upper_bounds = []

    if conf_int_df is not None and df is not None:
        for channel in roi_df.index:
            original_var = reverse_map.get(channel, channel)
            adstock_var = f"{original_var}_adstock" if not original_var.endswith("_adstock") else original_var

            if adstock_var not in conf_int_df.index or original_var not in df.columns:
                print(f"Warning: '{adstock_var}' or '{original_var}' not found.")
                lower_bounds.append(0)
                upper_bounds.append(0)
                continue

            lower_ci = conf_int_df.loc[adstock_var, 0]
            upper_ci = conf_int_df.loc[adstock_var, 1]
            mean_spend = df[original_var].mean()

            roi_value = roi_df.loc[channel, "ROI"]
            lower_error = roi_value - (lower_ci * mean_spend)
            upper_error = (upper_ci * mean_spend) - roi_value

            lower_bounds.append(lower_error)
            upper_bounds.append(upper_error)

        error_x = dict(
            type='data',
            symmetric=False,
            array=upper_bounds,
            arrayminus=lower_bounds
        )
    else:
        error_x = None

    # plot
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=roi_df["ROI"],
        y=roi_df.index,
        orientation='h',
        error_x=error_x,
        marker=dict(color='rgba(58, 71, 80, 0.6)', line=dict(color='rgba(58, 71, 80, 1.0)', width=1)),
        hovertemplate='%{y}<br>ROI: %{x:.2f}<extra></extra>'
    ))

    fig.update_layout(
        title="Channel ROI with Confidence Intervals",
        xaxis_title="ROI (proxy)",
        yaxis_title="Channel",
        yaxis=dict(tickmode="linear"),
        template="plotly_white"
    )

    fig.show()




def plot_channel_spend(df, media_vars, rename_map=None):
    fig = go.Figure()

    if rename_map:
        df = df.rename(columns=rename_map)
        media_vars = [rename_map.get(var, var) for var in media_vars]

    for var in media_vars:
        fig.add_trace(go.Scatter(
            x=df["date"],
            y=df[var],
            mode="lines",
            name=var
        ))

    fig.update_layout(
        title="Channel Spend Over Time",
        xaxis_title="Date",
        yaxis_title="Spend",
        hovermode="x unified"
    )
    fig.show()

def plot_and_print_adstock_decay(best_decays, steps=10):
    """
    plot adstock decay curves and print decay rates with interpretations
    best_decays: dict of best decay rates per channel
    steps: number of weeks to plot decay curves
    """
    
    # print decay rates with interpretations
    decay_df = pd.DataFrame.from_dict(best_decays, orient='index', columns=['Decay']).sort_values(by='Decay')
    decay_df.index.name = 'Channel'
    decay_df.reset_index(inplace=True)
    
    def interpret_decay(value):
        if value >= 0.7:
            return "Long-lasting impact"
        elif value >= 0.4:
            return "Moderate carryover"
        else:
            return "Short-lived effect"

    decay_df['Interpretation'] = decay_df['Decay'].apply(interpret_decay)

    print("Tuned Adstock Decay Rates:\n")
    print(decay_df.to_string(index=False))

    # plot decay curves
    plt.figure(figsize=(10, 6))
    for channel, decay in best_decays.items():
        curve = [decay ** i for i in range(steps)]
        plt.plot(curve, marker='o', label=f"{channel} (decay={decay})")

    plt.title("Adstock Decay Curves by Channel")
    plt.xlabel("Weeks After Spend")
    plt.ylabel("Impact Weight")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


