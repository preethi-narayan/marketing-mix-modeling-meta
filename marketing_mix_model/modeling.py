import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def build_model(X: pd.DataFrame, y: pd.Series):
    """
    build and fit an OLS regression model
    X: pandas DataFrame of independent variables (including adstocked media and controls)
    y: pandas Series of the dependent variable (sales)
    returns: fitted OLS model
    """
    model = sm.OLS(y, X).fit()
    print(model.summary())
    return model

def build_ridge_model(X, y, alpha=1.0):
    model = Ridge(alpha=alpha)
    model.fit(X, y)
    return model

def build_lasso_model(X, y, alpha=0.1):
    model = Lasso(alpha=alpha)
    model.fit(X, y)
    return model

def predict_sales(model, X: pd.DataFrame) -> pd.Series:
    """
    use the fitted model to predict sales
    model: fitted OLS model
    X: pandas DataFrame of independent variables for prediction
    returns: pandas Series of predicted sales
    """
    return model.predict(X)

def calculate_roi(model, df, media_vars):
    """
    calculate ROI for each media variable based on model coefficients by multiplying coefficient by mean spend
    formula: ROI = Coefficient * Mean Spend
    model: fitted OLS model
    df: pandas DataFrame containing media spend data
    media_vars: list of media variable column names
    returns: DataFrame with ROI and confidence intervals for each media variable
    """
    roi_dict = {}
    conf_int = model.conf_int()

    for var in media_vars:
        coef = model.params[f"{var}_adstock"]
        mean_spend = df[var].mean()
        roi = coef * mean_spend

        lower_ci = conf_int.loc[f"{var}_adstock", 0] * mean_spend
        upper_ci = conf_int.loc[f"{var}_adstock", 1] * mean_spend

        roi_dict[var] = {
            "ROI": roi,
            "CI Lower": lower_ci,
            "CI Upper": upper_ci
        }

    roi_df = pd.DataFrame.from_dict(roi_dict, orient="index")
    print("\n ROI with Confidence Intervals:")
    print(roi_df.round(2))
    return roi_df, conf_int
