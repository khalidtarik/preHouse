"""Step 3.3 - Data Preprocessing.

Responsibilities
----------------
* One-hot encode ``location_tier`` (``drop_first=True`` to avoid the dummy
  variable trap).
* Separate predictors ``X`` from the target ``y``.
* Split into 80% train / 20% test with a fixed ``random_state``.
* Fit a :class:`~sklearn.preprocessing.StandardScaler` on the training data
  only and apply it to both partitions to prevent data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import config


@dataclass
class ProcessedData:
    """Container bundling every artefact produced by the preprocessing step."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_scaled: object  # np.ndarray of scaled training features
    X_test_scaled: object  # np.ndarray of scaled test features
    scaler: StandardScaler
    feature_names: list[str]


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns, dropping the first level."""
    encoded = pd.get_dummies(df, columns=config.CATEGORICAL_FEATURES, drop_first=True)
    # Cast any resulting boolean dummy columns to int for downstream numerics.
    bool_cols = encoded.select_dtypes(include="bool").columns
    encoded[bool_cols] = encoded[bool_cols].astype(int)
    return encoded


def preprocess(df: pd.DataFrame) -> ProcessedData:
    """Run encoding, splitting and scaling, returning a :class:`ProcessedData`."""
    encoded = encode_categorical(df)

    X = encoded.drop(columns=[config.TARGET])
    y = encoded[config.TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("[preprocess] Encoded feature set shape:", X.shape)
    print("[preprocess] Train split:", X_train.shape, "| Test split:", X_test.shape)
    print("[preprocess] Final features:", list(X.columns))

    return ProcessedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        scaler=scaler,
        feature_names=list(X.columns),
    )
