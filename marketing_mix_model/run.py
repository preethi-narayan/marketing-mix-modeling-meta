"""
Marketing Mix Modeling using Meta Robyn's dt_simulated_weekly.csv
Author: Preethi Narayan
"""

import os
import pandas as pd
import statsmodels.api as sm
import plotly.io as pio

# set default renderer for plotly (to open in browser)
pio.renderers.default = "browser"

from marketing_mix_model.utils import *
from marketing_mix_model.adstock import *
from marketing_mix_model.modeling import *
from marketing_mix_model.plots import *
from marketing_mix_model.diagnostics import *


# config
DATA_PATH = "data/dt_simulated_weekly.csv" # path to data
MEDIA_VARS = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
CONTROL_VARS = ["competitor_sales_B"]
DECAY_RANGE = [i / 10 for i in range(1, 10)]  # 0.1 to 0.9

# user-friendly column names for plots
COLUMN_RENAME_MAP = {
    "sales": "Actual Sales",
    "predicted_sales": "Predicted Sales",
    "tv_S": "TV Spend",
    "tv_S_adstock": "TV (Adstocked)",
    "ooh_S": "OOH Spend",
    "ooh_S_adstock": "OOH (Adstocked)",
    "print_S": "Print Spend",
    "print_S_adstock": "Print (Adstocked)",
    "facebook_S": "Facebook Spend",
    "facebook_S_adstock": "Facebook (Adstocked)",
    "search_S": "Search Spend",
    "search_S_adstock": "Search (Adstocked)",
    "competitor_sales_B": "Competitor Sales",
    "const": "Intercept"
}

# load data
df = load_and_prepare_data(DATA_PATH)

# tune adstock decay rates using grid search
print("Tuning adstock decays...")
y_target = df["sales"]
best_decays = grid_search_adstock_decay(df, MEDIA_VARS, CONTROL_VARS, y_target, DECAY_RANGE)
print(f"Best decay values: {best_decays}")

# apply adstock with best decay values
for var in MEDIA_VARS:
    df[f"{var}_adstock"] = apply_adstock(df, [var], decay=best_decays[var])[f"{var}_adstock"]

# prepare data (adstocked media + controls) for modeling
X = df[[f"{var}_adstock" for var in MEDIA_VARS] + CONTROL_VARS]
X = sm.add_constant(X)
y = df["sales"]

# saturation parameters for Hill function
# apply Hill function transformation to adstocked media variables (optional)
apply_hill = True
if apply_hill:
    ALPHAS = {f"{var}_adstock": 1.5 for var in MEDIA_VARS}
    GAMMAS = {f"{var}_adstock": df[f"{var}_adstock"].mean() for var in MEDIA_VARS}
    hill_df = apply_hill_function(
        df,
        [f"{var}_adstock" for var in MEDIA_VARS],
        ALPHAS,
        GAMMAS
    )
    df[[f"{var}_adstock" for var in MEDIA_VARS]] = hill_df

# clean
X = df[[f"{var}_adstock" for var in MEDIA_VARS] + CONTROL_VARS]
X = sm.add_constant(X)
y = df["sales"]
X, y = check_missing_and_clean(X, y)

# build models
print("\nFitting models (OLS, Ridge, Lasso)...")
ols_model = build_model(X, y)
ridge_model = build_ridge_model(X, y, alpha=1.0)
lasso_model = build_lasso_model(X, y, alpha=0.1)

# compare
model_dict = {"OLS": ols_model, "Ridge": ridge_model, "Lasso": lasso_model}
comparison_results = [calculate_metrics(m, X, y, model_type=n) for n, m in model_dict.items()]
comparison_df = pd.DataFrame(comparison_results)

print("\nModel Comparison:\n")
print(comparison_df.to_string(index=False))

# select best model
best_model_name = comparison_df.sort_values("RMSE").iloc[0]["Model"]
best_model = model_dict[best_model_name]
print(f"\nSelected best model: {best_model_name}")

# predict sales
X_full = sm.add_constant(df[[f"{var}_adstock" for var in MEDIA_VARS] + CONTROL_VARS].apply(pd.to_numeric, errors="coerce"))
df["predicted_sales"] = predict_sales(best_model, X_full)

# rename df for presentation
user_friendly_df = df.copy().rename(columns=COLUMN_RENAME_MAP)

# plotting with clean names
plot_actual_vs_predicted(
    df=user_friendly_df,
    model=best_model,
    X=X_full.rename(columns=COLUMN_RENAME_MAP),
    rename_map=COLUMN_RENAME_MAP
)

# roi with original model vars
roi_df, conf_int_df = calculate_roi(best_model, df, MEDIA_VARS)

# rename for plots
media_rename_map = {
    f"{var}_adstock": COLUMN_RENAME_MAP[f"{var}_adstock"] for var in MEDIA_VARS
}

roi_df = roi_df.rename(index=media_rename_map)
conf_int_df = conf_int_df.rename(index=media_rename_map)

plot_roi_bar_chart(
    roi_df,
    conf_int_df=conf_int_df,
    df=user_friendly_df
)

plot_channel_spend(
    df=user_friendly_df,
    media_vars=[COLUMN_RENAME_MAP[var] for var in MEDIA_VARS],
    rename_map=COLUMN_RENAME_MAP
)

# diagnostics
export_model_diagnostics(
    model=best_model,
    X=X,
    y_true=y,
    y_pred=df["predicted_sales"],
    output_path=None
)

# export user-friendly results
export_cols = [
    "Actual Sales", "Predicted Sales",
    "TV Spend", "TV (Adstocked)",
    "OOH Spend", "OOH (Adstocked)",
    "Print Spend", "Print (Adstocked)",
    "Facebook Spend", "Facebook (Adstocked)",
    "Search Spend", "Search (Adstocked)",
    "Competitor Sales"
]
os.makedirs("output", exist_ok=True)
user_friendly_df[export_cols].to_csv("output/model_output_user_friendly.csv", index=False)
print("\n Exported user-friendly results to: output/model_output_user_friendly.csv")