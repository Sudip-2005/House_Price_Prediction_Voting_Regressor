# House Price Prediction using Voting Regressor

A supervised continuous regression project that estimates the fair market value (`price`) of residential properties in King County (`kc_house_data.csv`) using a weighted **`VotingRegressor`** ensemble combining **Random Forest**, **Gradient Boosting (GBM)**, and **XGBoost**.

## Overview
- **Dataset:** 21,613 records, 21 features covering property layout, square footage, construction quality, temporal attributes, neighborhood benchmarks, and geospatial coordinates.
- **Model:** Weighted `VotingRegressor` (`[1, 1, 2]`) aggregating `RandomForestRegressor`, `GradientBoostingRegressor`, and `XGBRegressor`.
- **Target:** `price` (continuous sale price in USD).

## Tech Stack
- **Language:** Python 3
- **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`
- **Environment:** Jupyter Notebook / Google Colab

## Workflow
1. **Data Loading & Inspection:** Loads `kc_house_data.csv`, verifies missing values (0), exact duplicates (0), and re-sale property IDs (177), and outputs summary statistics.
2. **Exploratory Data Analysis (EDA):** Visualizes `price`, `log1p(price)`, `sqft_living`, and `log1p(sqft_lot)` distributions; boxplots against `grade`, `condition`, `waterfront`, and `view`; a geospatial scatter plot (`lat`, `long`); and a full correlation heatmap.
3. **Preprocessing & Feature Engineering:** Parses `date` into `sale_year` and `sale_month`; engineers `house_age`, `is_renovated`, `years_since_renovation`, `has_basement`, and `sqft_living_ratio`; target-encodes `zipcode` using training-set statistics only; and scales features with `StandardScaler`.
4. **Model Benchmarking:** Trains and evaluates Linear Regression, Ridge, Decision Tree, Random Forest, Gradient Boosting (GBM), and XGBoost on an 80/20 split using $R^2$, MAE, MSE, and RMSE.
5. **Voting Regressor Ensemble:** Combines the top 3 models (Random Forest, GBM, and XGBoost) into a weighted `VotingRegressor` and compares it against each individual model.
6. **Explainability & Inference:** Plots Actual vs. Predicted prices, residual distributions, and ensemble-averaged feature importances, and provides an end-to-end `predict_house_price()` function for sample home valuation.

## How to Run
1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
