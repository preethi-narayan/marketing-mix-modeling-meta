import pandas as pd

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

def load_and_prepare_data(csv_path: str) -> pd.DataFrame:
    """
    load data from CSV and prepare it for modeling
    csv_path: path to the CSV file
    returns: pandas DataFrame with 'date' and 'sales' columns
    """
    df = pd.read_csv(csv_path, parse_dates=["DATE"])
    df = df.rename(columns={
        "DATE": "date",
        "revenue": "sales"
    })
    return df

def check_missing_and_clean(X: pd.DataFrame, y: pd.Series):
    """
    check for missing values in X and y, convert to numeric, and drop rows with any missing values
    X: pandas DataFrame of independent variables (adstocked media and controls)
    y: pandas Series of the dependent variable (sales)
    """
    X = X.apply(pd.to_numeric, errors='coerce')
    y = pd.to_numeric(y, errors='coerce')

    print("Missing value counts:")
    print(X.isna().sum())
    print("Target missing:", y.isna().sum())

    df_model = pd.concat([X, y], axis=1).dropna()
    X_clean = df_model.drop(columns="sales")
    y_clean = df_model["sales"]

    if X_clean.empty or y_clean.empty:
        raise ValueError("No data left after cleaning — check which columns are causing missing values.")

    return X_clean, y_clean
