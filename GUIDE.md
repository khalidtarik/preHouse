# Urban Housing Price Predictor — Complete Setup & Usage Guide

A complete, start-to-finish guide for installing, configuring, and running the
**Urban Housing Price Predictor** project on **any Windows computer**. It also
explains every feature and usage scenario.

The project trains a **Multiple Linear Regression** model that predicts
residential sale prices from physical, locational, and condition attributes.
It implements the full specification in
[`housing_price_prediction_spec.md`](housing_price_prediction_spec.md).

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Install Python on Windows](#2-install-python-on-windows)
3. [Get the Project Files](#3-get-the-project-files)
4. [Configure the Environment (Virtual Environment)](#4-configure-the-environment-virtual-environment)
5. [Install Dependencies](#5-install-dependencies)
6. [The Dataset](#6-the-dataset)
7. [Run the Project](#7-run-the-project)
8. [Understanding the Output](#8-understanding-the-output)
9. [Predicting Prices for New Houses](#9-predicting-prices-for-new-houses)
10. [Configuration (Tuning the Project)](#10-configuration-tuning-the-project)
11. [Using Your Own Real Dataset](#11-using-your-own-real-dataset)
12. [Programmatic Usage (in Python)](#12-programmatic-usage-in-python)
13. [Reproducing Results](#13-reproducing-results)
14. [Troubleshooting](#14-troubleshooting)
15. [Quick Reference](#15-quick-reference)

---

## 1. Prerequisites

| Requirement | Details |
|---|---|
| **Operating system** | Windows 10 or Windows 11 (64-bit). Also works on Windows 8.1. |
| **Python** | Version **3.10, 3.11, or 3.12** (3.12 recommended). |
| **Disk space** | ~1 GB (Python + data-science libraries). |
| **Permissions** | A standard user account that can install software. |
| **Tools used** | PowerShell (built into Windows). Command Prompt works too. |

> No GPU, no compiler, and no extra toolchain are required. All dependencies
> ship as pre-built wheels for Windows.

---

## 2. Install Python on Windows

### 2.1 Download
1. Go to the official site: **<https://www.python.org/downloads/windows/>**
2. Download the latest **Python 3.12.x** **64-bit** installer
   ("Windows installer (64-bit)").

### 2.2 Run the installer — IMPORTANT
When the installer opens:

1. **Tick the box** `Add python.exe to PATH`. *(If you skip this, `python` and
   `pip` will not be recognised in the terminal.)*
2. Click **Install Now**.
3. Wait for it to finish, then close the installer.

### 2.3 Verify the installation
Open **PowerShell** (press `Win`, type `powershell`, press Enter) and run:

```powershell
python --version
pip --version
```

You should see something like:
```
Python 3.12.0
pip 26.1.2 from ...
```

If `python` is "not recognized", either Python is not on PATH (re-run the
installer → *Modify* → tick *Add Python to PATH*) or you must reopen the
terminal after installing.

---

## 3. Get the Project Files

The project lives in a single folder, for example `D:\prehouse`. You should
already have these files:

```
prehouse\
├── main.py
├── predict.py
├── requirements.txt
├── housing_data.csv
├── housing_price_prediction_spec.md
├── README.md
└── src\
    ├── __init__.py
    ├── config.py
    ├── data_generator.py
    ├── data_loader.py
    ├── eda.py
    ├── preprocessing.py
    └── model.py
```

If you received the project as a `.zip`, **right-click → Extract All…** and
note the folder path (e.g. `D:\prehouse`).

Open **PowerShell** in that folder. The fastest way: open File Explorer to the
project folder, click the address bar, type `powershell`, and press Enter.

For the rest of this guide, all commands assume your terminal is inside the
project folder. To navigate there manually:

```powershell
cd D:\prehouse
```

---

## 4. Configure the Environment (Virtual Environment)

A virtual environment keeps this project's libraries isolated from the rest of
your system. **Strongly recommended**, but optional.

### 4.1 Create it
```powershell
python -m venv .venv
```
This creates a `.venv` folder inside the project.

### 4.2 Activate it

**In PowerShell:**
```powershell
.\.venv\Scripts\Activate.ps1
```

If you get an error about *running scripts is disabled*, allow scripts for your
user (one-time), then activate again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

**In Command Prompt (alternative):**
```cmd
.venv\Scripts\activate.bat
```

When activated, your prompt shows `(.venv)` at the start, e.g.
`(.venv) PS D:\prehouse>`.

> You must **re-activate** the environment every time you open a new terminal.
> To deactivate later: run `deactivate`.

### 4.3 Upgrade pip (good practice)
```powershell
python -m pip install --upgrade pip
```

---

## 5. Install Dependencies

With the virtual environment active, install everything from the
`requirements.txt` file:

```powershell
pip install -r requirements.txt
```

This installs:

| Package | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting (target distribution, actual vs predicted) |
| `seaborn` | Statistical plots (histogram, correlation heatmap) |
| `scikit-learn` | Train/test split, scaling, LinearRegression, metrics |
| `joblib` | Saving/loading the trained model and scaler |

### 5.1 Verify the installation
```powershell
python -c "import pandas, numpy, matplotlib, seaborn, sklearn, joblib; print('All dependencies OK')"
```
You should see `All dependencies OK`.

---

## 6. The Dataset

The project expects a file named **`housing_data.csv`** in the project root
with this exact column structure:

| Column | Type | Description |
|---|---|---|
| `square_footage` | numeric | Total living area (sq ft) |
| `bedrooms` | numeric | Number of bedrooms |
| `bathrooms` | numeric | Number of bathrooms (incl. fractional) |
| `floors` | numeric | Number of floors/stories |
| `age_of_house` | numeric | Years since construction/renovation |
| `has_waterfront` | binary | `1` if waterfront, `0` otherwise |
| `condition_score` | numeric | Condition rating 1–5 |
| `location_tier` | categorical | `Tier_1` (Prime), `Tier_2` (Suburban), `Tier_3` (Rural) |
| `price` | numeric | **Target** — sale price in USD |

**Three dataset scenarios:**

1. **A `housing_data.csv` is already present** → it is used as-is. (This is the
   default state of the delivered project, with a 3,000-row benchmark dataset.)
2. **No `housing_data.csv`** → the project automatically generates a realistic
   3,000-row synthetic dataset with the schema above, then uses it.
3. **Your own data** → replace `housing_data.csv` with your own CSV that matches
   the schema (see [Section 11](#11-using-your-own-real-dataset)).

---

## 7. Run the Project

From the project folder (with the environment active), run:

```powershell
python main.py
```

`main.py` executes the five specification steps **in order** and prints
diagnostics for each:

| Step | Module | What happens |
|---|---|---|
| **3.1 Loading** | `src/data_loader.py` | Loads (or generates) `housing_data.csv`; prints shape and first rows. |
| **3.2 EDA & Cleaning** | `src/eda.py` | Reports missing values & duplicates, drops duplicates, imputes gaps, prints descriptive statistics, and saves EDA plots. |
| **3.3 Preprocessing** | `src/preprocessing.py` | One-hot encodes `location_tier`, splits 80% train / 20% test (`random_state=42`), fits `StandardScaler` on the training set only, then scales both sets. |
| **3.4 Training** | `src/model.py` | Fits `LinearRegression`, prints the learned coefficients and intercept, and saves the model + scaler + feature names. |
| **3.5 Evaluation** | `src/model.py` | Predicts on the test set, prints MAE / MSE / RMSE / R², saves an Actual-vs-Predicted plot and a `metrics.json` file. |

A successful run ends with:
```
======================================================================
Pipeline finished successfully. See the 'outputs/' folder for artefacts.
======================================================================
```

### Expected results (benchmark dataset)
```
MAE: 24,985.03
MSE: 973,511,739.97
RMSE: 31,201.15
R^2 Score: 0.9830
```
(Your numbers may differ slightly if you change the dataset or config.)

---

## 8. Understanding the Output

All artefacts are written to the **`outputs/`** folder:

```
outputs\
├── eda\
│   ├── target_distribution.png      # Histogram + KDE of sale prices
│   └── correlation_heatmap.png      # Feature correlations (multicollinearity check)
└── model\
    ├── actual_vs_predicted.png      # Predicted vs actual scatter + ideal y=x line
    ├── linear_regression_model.joblib   # The trained model (reusable)
    ├── scaler.joblib                # The fitted StandardScaler (for new predictions)
    ├── feature_names.json           # Exact feature order the model expects
    └── metrics.json                 # MAE, MSE, RMSE, R² in JSON
```

**How to read each artefact:**

- **`target_distribution.png`** — shows whether house prices are skewed. A
  right-skewed shape is typical for housing markets.
- **`correlation_heatmap.png`** — reveals which features drive price and which
  features are correlated with each other (multicollinearity). Strong
  feature→price links (e.g. `square_footage`) confirm good predictors.
- **`actual_vs_predicted.png`** — points should hug the red `y = x` diagonal.
  Tight clustering = accurate predictions.
- **`metrics.json`**:
  - **R²** — fraction of price variance explained (0.983 ≈ 98% explained).
  - **MAE** — average prediction error in USD.
  - **RMSE** — error in USD that penalises large mistakes more heavily
    (always ≥ MAE).
- **Coefficients** (printed in the terminal) — the sign and size show each
  feature's effect on price: positive coefficients raise the predicted price
  (e.g. `square_footage`, `has_waterfront`), negative ones lower it
  (e.g. `age_of_house`).

To open the images, just double-click the `.png` files in File Explorer.

---

## 9. Predicting Prices for New Houses

After `main.py` has trained the model (creating the artefacts in
`outputs/model/`), use **`predict.py`** to estimate prices for houses **not
seen during training**. There are three input modes.

> If you have not run `python main.py` yet, `predict.py` will stop and tell you
> to train first.

### Mode 1 — Built-in example houses (quickest check)
```powershell
python predict.py
```
Scores three sample homes (a typical suburban home, a prime waterfront new
build, and a small older rural home) and prints predicted prices.

### Mode 2 — A single house via command-line flags
```powershell
python predict.py --sf 2000 --bed 3 --bath 2 --floors 2 --age 10 `
    --waterfront 0 --condition 4 --tier Tier_2
```

| Flag | Meaning | Example values |
|---|---|---|
| `--sf` | `square_footage` | `2000` |
| `--bed` | `bedrooms` | `3` |
| `--bath` | `bathrooms` | `2` |
| `--floors` | `floors` | `2` |
| `--age` | `age_of_house` | `10` |
| `--waterfront` | `has_waterfront` | `0` or `1` |
| `--condition` | `condition_score` | `1`–`5` |
| `--tier` | `location_tier` | `Tier_1`, `Tier_2`, or `Tier_3` |

> The backtick `` ` `` at the end of a line continues the command in
> **PowerShell**. In **Command Prompt**, use `^` instead, or type it all on
> one line.

### Mode 3 — Batch from a CSV file
Create a CSV whose columns are the **eight features** (no `price` column
needed). A sample file `new_listings.csv` is included:

```csv
square_footage,bedrooms,bathrooms,floors,age_of_house,has_waterfront,condition_score,location_tier
1450,2,1.5,1,25,0,3,Tier_2
3100,4,2.5,2,5,0,5,Tier_1
```

Then run:
```powershell
python predict.py --csv new_listings.csv --out predictions.csv
```
- Predictions are printed to the terminal **and** saved to `predictions.csv`.
- `--out` is optional; omit it to only print results.
- If your CSV also has a `price` column (e.g. a held-out validation set), it is
  preserved and shown alongside the predictions.

> Behind the scenes, `predict.py` reloads the saved model, scaler, and feature
> order so the encoding of `location_tier` always matches how the model was
> trained. This guarantees consistent, correct predictions.

---

## 10. Configuration (Tuning the Project)

All tunable settings live in **`src/config.py`**. Open it in any text editor
(Notepad, VS Code, etc.) to change behaviour:

| Setting | Default | Effect |
|---|---|---|
| `TEST_SIZE` | `0.2` | Fraction of data held out for testing (20%). |
| `RANDOM_STATE` | `42` | Random seed — keeps results reproducible. |
| `DATA_PATH` | `housing_data.csv` | Where the dataset is read from. |
| `OUTPUT_DIR` | `outputs` | Where artefacts are written. |
| `N_SAMPLES` | `3000` | Number of rows generated for synthetic data. |
| `NOISE_STD` | `30000.0` | Noise added to synthetic prices (higher → lower R²). |
| `TRUE_PARAMS` | *(see file)* | Underlying coefficients used to build synthetic data. |
| `LOCATION_TIERS` | `Tier_1/2/3` | Allowed location-tier values. |

After editing, simply re-run `python main.py`. The directories in
`OUTPUT_DIR` are created automatically if missing.

---

## 11. Using Your Own Real Dataset

1. Prepare a CSV with the **exact nine columns** listed in
   [Section 6](#6-the-dataset) and the header row matching those names.
2. Save it as **`housing_data.csv`** in the project root (overwrite the
   existing file, or back the existing one up first).
3. Run:
   ```powershell
   python main.py
   ```

**Robustness features that help with real data:**
- **Missing numeric values** are imputed with the column median.
- **Missing categorical values** are filled with `"Unknown"`.
- **Duplicate rows** are removed automatically.
- If the `price` column is absent, the loader stops with a clear error.

> Tip: for a fully rigorous workflow, supply a real `price` column in your
> `predict.py` batch CSV to compare predictions against actuals.

---

## 12. Programmatic Usage (in Python)

You can drive each stage from your own Python script or a Jupyter notebook:

```python
from src import data_loader, eda, preprocessing, model

df = data_loader.load_data()              # Step 3.1
clean = eda.run_eda(df)                   # Step 3.2 (returns cleaned DataFrame)
data = preprocessing.preprocess(clean)    # Step 3.3 (returns ProcessedData)
model_trained = model.train(data)         # Step 3.4
preds, metrics = model.evaluate(model_trained, data)  # Step 3.5
```

`preprocessing.preprocess()` returns a `ProcessedData` object containing
`X_train`, `X_test`, `y_train`, `y_test`, the scaled arrays, the `scaler`, and
`feature_names`. The model object is a standard scikit-learn
`LinearRegression`, so you can call `model_trained.predict(...)` directly.

---

## 13. Reproducing Results

The pipeline is fully deterministic because of `random_state = 42`:
- The train/test split is identical every run.
- Synthetic data generation (if used) is identical every run.
- Re-running `python main.py` reproduces the same metrics and the same model.

Results differ only if you change the dataset, `RANDOM_STATE`, `TEST_SIZE`, or
the synthetic-data parameters in `src/config.py`.

---

## 14. Troubleshooting

| Problem | Cause & Fix |
|---|---|
| **`'python' is not recognized`** | Python not on PATH. Re-run the installer → *Modify* → tick *Add Python to PATH*, then reopen the terminal. |
| **`'pip' is not recognized`** | Same as above; pip ships with Python. |
| **`running scripts is disabled on this system`** (PowerShell activate) | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, then activate again. Or use Command Prompt. |
| **`ModuleNotFoundError: No module named 'seaborn'`** (or any package) | Dependencies not installed. Activate the virtual environment, then run `pip install -r requirements.txt`. |
| **`Trained artefacts not found`** (from `predict.py`) | You must run `python main.py` first to create the model/scaler. |
| **`Column 'price' is missing from ...`** | Your CSV lacks the target column. Ensure the header has all nine columns. |
| **`Input CSV is missing required columns`** (batch predict) | Your prediction CSV must contain all eight feature columns. |
| **Predictions look wrong / all the same** | Ensure `main.py` was re-run after changing the dataset so the model and scaler are current. |
| **Portion of a line ignored** in PowerShell | Use the backtick `` ` `` for line continuation (PowerShell), not `\`. |

---

## 15. Quick Reference

```powershell
# --- One-time setup ---
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# --- Run the full pipeline ---
python main.py

# --- Predict on new houses ---
python predict.py                                          # built-in examples
python predict.py --sf 2000 --bed 3 --bath 2 --floors 2 `  # single house
    --age 10 --waterfront 0 --condition 4 --tier Tier_2
python predict.py --csv new_listings.csv --out predictions.csv   # batch
```

That's the entire workflow: **install Python → set up the environment →
install dependencies → run `main.py` → use `predict.py`.**
