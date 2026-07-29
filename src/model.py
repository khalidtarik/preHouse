"""Steps 3.4 & 3.5 - Model Training and Evaluation.

Responsibilities
----------------
* 3.4 - Fit a :class:`~sklearn.linear_model.LinearRegression` (Multiple Linear
  Regression) on the scaled training data and surface the learned
  coefficients / intercept.
* 3.5 - Predict on the held-out test set, compute MAE / MSE / RMSE / R^2 and
  draw the Actual-vs-Predicted scatter plot with the ideal ``y = x`` line.
* Persist the trained model and metrics to ``config.MODEL_DIR`` for reuse.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import matplotlib

matplotlib.use("Agg")  # noqa: E402 - headless-safe backend
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import StandardScaler  # noqa: E402

from . import config  # noqa: E402
from .preprocessing import ProcessedData  # noqa: E402

try:  # joblib ships with scikit-learn; guard just in case.
    from joblib import dump as _joblib_dump
except Exception:  # pragma: no cover - extremely defensive
    _joblib_dump = None


@dataclass
class Metrics:
    """Regression metrics computed on the test partition."""

    mae: float
    mse: float
    rmse: float
    r2: float


def train(data: ProcessedData) -> LinearRegression:
    """Fit the Multiple Linear Regression model and report its parameters."""
    model = LinearRegression()
    model.fit(data.X_train_scaled, data.y_train)

    coefficients = pd.DataFrame(
        {"Feature": data.feature_names, "Coefficient": model.coef_}
    )
    print("\nLearned coefficients:\n", coefficients.to_string(index=False))
    print(f"Intercept: {model.intercept_:.2f}")

    _persist_model(model)
    _persist_scaler(data.scaler)
    _persist_feature_names(data.feature_names)
    return model


def evaluate(model: LinearRegression, data: ProcessedData) -> tuple[np.ndarray, Metrics]:
    """Predict on the test set, print metrics and plot Actual vs Predicted."""
    y_pred = model.predict(data.X_test_scaled)

    mae = mean_absolute_error(data.y_test, y_pred)
    mse = mean_squared_error(data.y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(data.y_test, y_pred)

    metrics = Metrics(mae=float(mae), mse=float(mse), rmse=rmse, r2=float(r2))
    print(f"\nMAE: {metrics.mae:,.2f}")
    print(f"MSE: {metrics.mse:,.2f}")
    print(f"RMSE: {metrics.rmse:,.2f}")
    print(f"R^2 Score: {metrics.r2:.4f}")

    _plot_actual_vs_predicted(data.y_test.to_numpy(), y_pred)
    _persist_metrics(metrics)
    return y_pred, metrics


def _plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Scatter actual vs predicted prices with the ideal y = x reference line."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true, y_pred, alpha=0.4, s=22, color="#3b6fb6", edgecolor="none")

    # Ideal y = x line spanning the observed price range.
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], color="#d62728", lw=2, label="Ideal (y = x)")

    ax.set_title("Actual vs Predicted House Prices")
    ax.set_xlabel("Actual Price (USD)")
    ax.set_ylabel("Predicted Price (USD)")
    ax.legend()
    fig.tight_layout()

    out = config.MODEL_DIR / "actual_vs_predicted.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[model] Saved actual-vs-predicted plot -> {out}")


def _persist_model(model: LinearRegression) -> None:
    """Serialise the trained model to disk (best effort)."""
    if _joblib_dump is None:
        return
    out = config.MODEL_DIR / "linear_regression_model.joblib"
    _joblib_dump(model, out)
    print(f"[model] Saved trained model -> {out}")


def _persist_scaler(scaler: StandardScaler) -> None:
    """Serialise the fitted scaler so new data can be transformed identically."""
    if _joblib_dump is None:
        return
    out = config.MODEL_DIR / "scaler.joblib"
    _joblib_dump(scaler, out)
    print(f"[model] Saved scaler -> {out}")


def _persist_feature_names(feature_names: list[str]) -> None:
    """Record the exact feature order the model was trained on."""
    out = config.MODEL_DIR / "feature_names.json"
    out.write_text(json.dumps(feature_names, indent=2))
    print(f"[model] Saved feature names -> {out}")


def _persist_metrics(metrics: Metrics) -> None:
    """Write the evaluation metrics to a JSON file for downstream tooling."""
    out = config.MODEL_DIR / "metrics.json"
    out.write_text(json.dumps(asdict(metrics), indent=2))
    print(f"[model] Saved metrics -> {out}")
