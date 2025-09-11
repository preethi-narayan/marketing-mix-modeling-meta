# marketing_mix_model/diagnostics.py

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import shapiro
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np

# plotting functions

def plot_residuals_vs_fitted(y_true, y_pred, output_path=None):
    """
    plot residuals (errors) vs. predicted values
    helps us visually check whether residuals are randomly distributed (which is good) or show patterns (which is bad)
    patters here may suggest problems like non-linearity, heteroscedasticity (data points equally scattered around regression line), or outliers
    """
    residuals = y_true - y_pred
    plt.figure(figsize=(10, 5))
    sns.scatterplot(x=y_pred, y=residuals)
    plt.axhline(0, linestyle='--', color='red')
    plt.title("Residuals vs. Fitted Values")
    plt.xlabel("Fitted Values")
    plt.ylabel("Residuals")
    plt.tight_layout()
    if output_path:
        plt.savefig(os.path.join(output_path, "residuals_vs_fitted.png"))
    plt.show()

def plot_qq(residuals, output_path=None):
    """
    q-q plot (quantile-quantile plot) checks if residuals follow a normal distribution
    if points roughly fall along the straight line, residuals are close to normal - a key assumption in OLS (ordinary least squares) regression
    """
    plt.figure(figsize=(6, 6))
    sm.qqplot(residuals, line='s', fit=True)
    plt.title("Q-Q Plot of Residuals")
    if output_path:
        plt.savefig(os.path.join(output_path, "qq_plot.png"))
    plt.show()

def plot_residual_histogram(residuals, output_path=None):
    """
    histogram of residuals with a density curve
    another way to visually assess if errors are normally distributed (bell shape)
    """
    plt.figure(figsize=(8, 5))
    sns.histplot(residuals, kde=True, bins=30)
    plt.title("Histogram of Residuals")
    plt.xlabel("Residual")
    plt.tight_layout()
    if output_path:
        plt.savefig(os.path.join(output_path, "residual_histogram.png"))
    plt.show()

# statistical tests

def compute_durbin_watson(residuals):
    """
    durbin-watson test to check for autocorrelation in residuals
    value ranges from 0 to 4
    value around 2 means no autocorrelation (ideal)
    value < 2 indicates positive autocorrelation (bad for time series data)
    """
    return durbin_watson(residuals)

def compute_vif(X):
    """
    compute variance inflation factor (VIF) for each feature in X
    VIF quantifies how much the variance of a regression coefficient is inflated due to multicollinearity
    VIF > 5 or 10 indicates high multicollinearity, which can destabilize coefficient estimates
    in simpler terms, it tells us if some features are too correlated with each other
    """
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X.columns
    vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return vif_data

def run_shapiro_test(residuals):
    """
    shapiro-wilk test for normality of residuals
    null hypothesis: data is normally distributed
    alternative hypothesis: data is not normally distributed
    p-value < 0.05 typically leads to rejecting the null hypothesis (i.e., residuals are not normal)
    """
    stat, p = shapiro(residuals)
    return stat, p

def run_breusch_pagan_test(model, X):
    """
    breusch-pagan test for heteroscedasticity (non-constant variance of residuals)
    null hypothesis: homoscedasticity (constant variance)
    alternative hypothesis: heteroscedasticity (non-constant variance)
    p-value < 0.05 typically leads to rejecting the null hypothesis (i.e., evidence of heteroscedasticity)
    """
    lm_stat, lm_pvalue, f_stat, f_pvalue = het_breuschpagan(model.resid, X)
    return lm_stat, lm_pvalue, f_stat, f_pvalue

# advanced plots

def plot_partial_regression(model):
    """
    partial regression plots (added variable plots) show the relationship between the response variable and a predictor,
    after accounting for the effects of other predictors in the model
    helps visualize the unique contribution of each predictor
    """
    sm.graphics.plot_partregress_grid(model)
    plt.tight_layout()
    plt.show()

def plot_influence(model):
    """
    influence plot identifies influential data points that have a disproportionate impact on the regression results
    combines information on leverage (how far an observation's predictor values are from the mean) and residuals
    helps detect outliers and leverage points that may unduly affect the model
    """
    sm.graphics.influence_plot(model, criterion="cooks")
    plt.tight_layout()
    plt.show()

# calculate metrics
def calculate_metrics(model, X, y, model_type="OLS"):
    """
    Calculate evaluation metrics for a regression model.

    Parameters:
    - model: trained regression model (e.g., OLS, Ridge, Lasso)
    - X: feature DataFrame
    - y: true target values
    - model_type: string label to indicate the model name

    Returns:
    - Dictionary with model name and metrics: RMSE, R², MAE
    """
    if model_type == "OLS":
        y_pred = model.predict(X)
    else:
        y_pred = model.predict(X.values)

    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    return {
        "Model": model_type,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    }

# main function to export diagnostics

def export_model_diagnostics(model, X, y_true, y_pred, output_path=None):
    residuals = y_true - y_pred

    if output_path and not os.path.exists(output_path):
        os.makedirs(output_path)

    # plots
    plot_residuals_vs_fitted(y_true, y_pred, output_path)
    plot_qq(residuals, output_path)
    plot_residual_histogram(residuals, output_path)

    # durbin-watson
    dw = compute_durbin_watson(residuals)
    print("\nDurbin-Watson Statistic:", round(dw, 3))

    # vif
    vif_df = compute_vif(X)
    print("\nVariance Inflation Factor (VIF):\n", vif_df)

    # shapiro-wilk
    shapiro_stat, shapiro_p = run_shapiro_test(residuals)
    print("\nShapiro-Wilk Test for Normality:\nStatistic:", round(shapiro_stat, 4), ", p-value:", round(shapiro_p, 4))

    # breusch-pagan
    lm_stat, lm_pval, f_stat, f_pval = run_breusch_pagan_test(model, X)
    print("\nBreusch-Pagan Test for Heteroskedasticity:")
    print(f"LM Stat: {round(lm_stat, 4)}, LM p-value: {round(lm_pval, 4)}")
    print(f"F Stat: {round(f_stat, 4)}, F p-value: {round(f_pval, 4)}")

    # influence and partial regression plots
    print("\nDisplaying Partial Regression and Influence Plots...")
    plot_partial_regression(model)
    plot_influence(model)

    # save summary to text file
    if output_path:
        with open(os.path.join(output_path, "diagnostics_summary.txt"), "w") as f:
            f.write(f"Durbin-Watson: {dw}\n")
            f.write("\nVIF:\n")
            f.write(vif_df.to_string(index=False))
            f.write(f"\n\nShapiro-Wilk: Stat={shapiro_stat}, p={shapiro_p}\n")
            f.write(f"Breusch-Pagan: LM Stat={lm_stat}, LM p={lm_pval}, F Stat={f_stat}, F p={f_pval}\n")