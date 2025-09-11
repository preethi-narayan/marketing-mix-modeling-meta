# Marketing Mix Modeling (MMM) — Meta Simulated Dataset

This project applies Marketing Mix Modeling (MMM) using Meta's `dt_simulated_weekly.csv` dataset. The goal is to estimate how different marketing channels (TV, Facebook, Print, Search, etc.) contribute to sales over time — accounting for both immediate and lagged effects using adstock transformations.

---

## Project Objectives

- Understand how weekly sales are influenced by marketing efforts across multiple channels.
- Tune **adstock decay rates** to capture carryover/lag effects from past spend.
- Build an **OLS regression model** with control variables.
- Estimate **channel-level ROI** with confidence intervals.
- Visualize **decay curves**, **predicted vs actual sales**, and **channel ROI**.
- Explore model diagnostics like **residuals** and **multicollinearity**.

---

## Project Structure

```
marketing-mix-modeling-meta/
├── app.py                           # Streamlit MMM Simulator (UI)
├── marketing_mix_model/
│   ├── data/
│   │   └── dt_simulated_weekly.csv  # Meta's weekly sales & media spend dataset
│   ├── adstock.py                   # Adstock transformation logic
│   ├── diagnostics.py               # Residuals/Q-Q plots, diagnostics summary
│   ├── modeling.py                  # Model training, ROI calc, prediction
│   ├── plots.py                     # Plotting functions (sales, ROI, decay curves)
│   ├── run.py                       # CLI pipeline tying everything together
│   └── utils.py                     # Helpers (VIFs, formatting, etc.)
├── notebooks/
│   ├── marketing_mix_model.ipynb    # Exploration / experimentation
│   └── outputs/
│       └── diagnostics/
│           ├── diagnostics_summary.txt
│           ├── qq_plot.png
│           ├── residual_histogram.png
│           └── residuals_vs_fitted.png
├── output/
│   └── model_output_user_friendly.csv  # Exported model results
└── README.md                        # You're here
```
---

## Features

### Adstock Tuning
- Grid search to find optimal decay values per channel
- Decay curves help interpret how long media effects last

### Regression Model
- OLS regression using `statsmodels`
- Design matrix includes adstocked media variables + control variables
- Full model summary (coefficients, p-values, R², etc.)

### ROI Estimation
- ROI = Coefficient × Mean Spend
- Includes confidence intervals (based on coefficient CI × spend)

### Diagnostics
- Residual analysis: Durbin-Watson, Jarque-Bera, skewness
- VIFs to assess multicollinearity

---

## How to Run

1. Install required dependencies:
```bash
pip install pandas numpy statsmodels matplotlib seaborn plotly streamlit scikit-learn
```

2. Load and run the `run.py` script **or** open the Jupyter notebook version and execute the cells step-by-step.

---

## Sample Results

**Tuned Adstock Decay Rates:**

| Channel     | Decay | Interpretation         |
|-------------|--------|-------------------------|
| `print_S`   | 0.1    | Very short-lived impact |
| `facebook_S`| 0.2    | Mostly front-loaded     |
| `tv_S`      | 0.3    | Short-term carryover    |
| `search_S`  | 0.6    | Medium-length effect    |
| `ooh_S`     | 0.7    | Long-lasting impact     |

**OLS Model Fit:**
- **R² ≈ 0.87** — strong fit
- **Significant drivers**: Facebook, TV, Print, Competitor Sales
- **ROI insights**: Facebook and Print yielded the highest returns

---

## Notes

- This is a simulated dataset and results should not be treated as real business recommendations.
- Future enhancements could include:
  - Regularization (Ridge, Lasso)
  - Bayesian MMM with uncertainty modeling
  - Saturation curves or diminishing return modeling

---

## References

- [Meta Robyn GitHub](https://github.com/facebookexperimental/Robyn)
- [Statsmodels Documentation](https://www.statsmodels.org/)
- [Wikipedia – Adstock](https://en.wikipedia.org/wiki/Advertising_adstock)

---

## Author

**Preethi Narayan**  
M.S. Artificial Intelligence @ UT Austin
B.S. Data Science @ NYU
B.A. Data Science @ NYU
B.S. Business Technology Management @ NYU
