# Urban Housing Price Predictor

A modular Multiple Linear Regression pipeline that estimates residential
property sale prices from physical attributes, location features and
condition metrics. Built to the specification in
[`housing_price_prediction_spec.md`](housing_price_prediction_spec.md).

## Problem

Real-estate valuation is subjective and market-inefficient: buyers struggle
to judge fair value and sellers struggle to set competitive listing prices.
This project trains a **Multiple Linear Regression** model that delivers
data-driven price estimates to support agents and buyers.

## Dataset

The pipeline expects `housing_data.csv` with the following schema:

| Column            | Type        | Description                                         |
|-------------------|-------------|-----------------------------------------------------|
| `square_footage`  | numeric     | Total living area (sq ft)                           |
| `bedrooms`        | numeric     | Number of bedrooms                                  |
| `bathrooms`       | numeric     | Number of bathrooms (incl. fractional)              |
| `floors`          | numeric     | Number of floors/stories                            |
| `age_of_house`    | numeric     | Years since construction/renovation                 |
| `location_tier`   | categorical | `Tier_1` (Prime), `Tier_2` (Suburban), `Tier_3` (Rural) |
| `has_waterfront`  | binary      | 1 if waterfront, 0 otherwise                        |
| `condition_score` | numeric     | Condition rating 1-5                                |
| `price`           | numeric     | **Target** - sale price in USD                      |

If `housing_data.csv` is absent, a realistic 3,000-row synthetic benchmark is
generated automatically (see `src/data_generator.py`).

## Project Structure

```
prehouse/
├── main.py                      # End-to-end pipeline orchestrator
├── predict.py                   # Predict prices for new/unseen houses
├── requirements.txt
├── housing_data.csv             # Dataset (auto-generated if missing)
├── housing_price_prediction_spec.md
├── src/
│   ├── __init__.py
│   ├── config.py                # Central configuration / schema
│   ├── data_generator.py        # Synthetic dataset fallback
│   ├── data_loader.py           # Step 3.1 - loading
│   ├── eda.py                   # Step 3.2 - EDA & cleaning
│   ├── preprocessing.py         # Step 3.3 - encode / split / scale
│   └── model.py                 # Steps 3.4 & 3.5 - train & evaluate
└── outputs/                     # Generated plots, model, metrics
    ├── eda/
    └── model/
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

This executes all five specification steps in order:

1. **Data Loading** - read (or generate) `housing_data.csv`
2. **EDA & Cleaning** - missing values, duplicates, descriptive stats,
   target distribution & correlation heatmap
3. **Preprocessing** - one-hot encode `location_tier`, 80/20 train/test
   split (`random_state=42`), `StandardScaler` fit on train only
4. **Training** - fit `LinearRegression`, report coefficients & intercept
5. **Evaluation** - MAE / MSE / RMSE / R² and an Actual-vs-Predicted plot

Artefacts are written to `outputs/`:

- `outputs/eda/target_distribution.png`
- `outputs/eda/correlation_heatmap.png`
- `outputs/model/actual_vs_predicted.png`
- `outputs/model/linear_regression_model.joblib`
- `outputs/model/scaler.joblib`
- `outputs/model/feature_names.json`
- `outputs/model/metrics.json`

## Predicting on New Data

After `main.py` has trained the model, use `predict.py` to estimate prices for
houses not seen during training. Three input modes are supported:

```bash
# 1) Built-in example houses (quickest sanity check)
python predict.py

# 2) A single house via command-line flags
python predict.py --sf 2000 --bed 3 --bath 2 --floors 2 --age 10 \
    --waterfront 0 --condition 4 --tier Tier_2

# 3) A batch CSV (columns = all features except price; an optional price
#    column, e.g. for validation, is tolerated and preserved)
python predict.py --csv new_listings.csv --out predictions.csv
```

`predict.py` reuses the saved scaler and training feature order, so the
encoding of `location_tier` always matches what the model was trained on.

## Configuration

All tunables (paths, `random_state`, `test_size`, feature schema, synthetic
data parameters) live in [`src/config.py`](src/config.py). Drop a real
`housing_data.csv` at the project root to use authentic data instead of the
synthetic benchmark.

## Business Insights

Coefficient signs quantify each attribute's effect on price (e.g. the
waterfront and square-footage premiums, the depreciation with house age).
The model supports accurate listing pricing and helps flag underpriced
properties. Future work could capture non-linear effects (school ratings,
crime rates) via tree-based ensembles.
