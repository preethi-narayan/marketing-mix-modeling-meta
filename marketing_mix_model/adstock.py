import pandas as pd
import numpy as np
from typing import Dict
from statsmodels.api import OLS, add_constant

def adstock(series: pd.Series, decay: float) -> pd.Series:
    """
    apply adstock transformation to a pandas Series
    adstock transformation models the delayed effect of advertising on sales
    formula: Adstock_t = Spend_t + decay * Adstock_(t-1)
    series: pandas Series of media spend
    decay: decay rate between 0 and 1, where 0 means no carryover effect and 1 means full carryover effect
    """
    result = [series.iloc[0]]
    for i in range(1, len(series)):
        result.append(series.iloc[i] + decay * result[i - 1])
    return pd.Series(result, index=series.index)

def apply_adstock(df: pd.DataFrame, media_vars: list, decay: float = 0.5) -> pd.DataFrame:
    """
    apply adstock transformation to multiple media variables in a DataFrame
    df: pandas DataFrame containing media variables
    media_vars: list of column names in df to apply adstock transformation
    decay: decay rate between 0 and 1
    """
    for var in media_vars:
        df[f"{var}_adstock"] = adstock(df[var], decay=decay)
    return df

def grid_search_adstock_decay(
    df: pd.DataFrame, media_vars: list, control_vars: list, y: pd.Series, decay_range: list
) -> Dict[str, float]:
    """
    grid search to find the best adstock decay rate for each media variable
    df: pandas DataFrame containing media and control variables
    media_vars: list of media variable column names to tune
    control_vars: list of control variable column names to include in the model
    y: pandas Series of the dependent variable (in this case, sales)
    decay_range: list of decay rates to test (e.g., np.arange(0, 1.1, 0.1))
    returns: dictionary with media variable names as keys and best decay rates as values
    """
    best_decays = {}
    for var in media_vars:
        best_r2 = -np.inf
        best_decay = 0.0
        for decay in decay_range:
            temp_df = df.copy()
            temp_df[f"{var}_adstock"] = adstock(temp_df[var], decay)
            X_temp = temp_df[[f"{var}_adstock"] + control_vars]
            X_temp = add_constant(X_temp)
            X_temp, y_temp = X_temp.align(y, join='inner', axis=0)
            try:
                model = OLS(y_temp, X_temp).fit()
                r2 = model.rsquared
                if r2 > best_r2:
                    best_r2 = r2
                    best_decay = decay
            except Exception:
                continue
        best_decays[var] = best_decay
    return best_decays

def tune_adstock_decays(
    df: pd.DataFrame,
    media_vars: list,
    control_vars: list,
    dependent_var: str,
    decay_range: list
) -> Dict[str, float]:
    """
    tune adstock decay rates for multiple media variables using grid search
    df: pandas DataFrame containing media and control variables
    media_vars: list of media variable column names to tune
    control_vars: list of control variable column names to include in the model
    dependent_var: column name of the dependent variable (e.g., sales)
    decay_range: list of decay rates to test (e.g., np.arange(0, 1.1, 0.1))
    returns: dictionary with media variable names as keys and best decay rates as values
    """
    y = df[dependent_var]
    return grid_search_adstock_decay(df, media_vars, control_vars, y, decay_range)

def apply_hill_function(df, adstocked_vars, alphas, gammas):
    """
    apply Hill function transformation to adstocked variables in a DataFrame
    models diminishing returns of advertising spend
    df: pandas DataFrame containing adstocked media variables
    adstocked_vars: list of adstocked variable column names to transform
    alphas: dictionary with variable names as keys and alpha values as values
    gammas: dictionary with variable names as keys and gamma values as values
    """
    df_hill = pd.DataFrame(index=df.index)

    for var in adstocked_vars:
        alpha = alphas.get(var, 1.0)
        gamma = gammas.get(var, 1.0)
        df_hill[var] = (df[var] ** alpha) / (df[var] ** alpha + gamma ** alpha)

    return df_hill
