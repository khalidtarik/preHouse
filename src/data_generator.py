"""Synthetic dataset generator for the housing price benchmark.

The specification (Section 2) assumes a ``housing_data.csv`` file that mirrors
a real-world real-estate dataset such as King County House Sales.  When that
file is not supplied, this module manufactures a statistically believable
benchmark with the exact schema described in the spec so the rest of the
pipeline always has something to chew on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def _sample_features(rng: np.random.Generator) -> pd.DataFrame:
    """Draw the predictor columns from realistic marginal distributions."""
    square_footage = rng.integers(low=800, high=4500, size=config.N_SAMPLES)
    bedrooms = rng.choice([1, 2, 3, 4, 5, 6], size=config.N_SAMPLES, p=[0.03, 0.15, 0.34, 0.30, 0.13, 0.05])
    bathrooms = np.round(rng.uniform(1.0, 4.5, size=config.N_SAMPLES), 1)
    floors = rng.choice([1, 2, 3], size=config.N_SAMPLES, p=[0.55, 0.38, 0.07])
    age_of_house = rng.integers(low=0, high=101, size=config.N_SAMPLES)
    has_waterfront = rng.choice([0, 1], size=config.N_SAMPLES, p=[0.92, 0.08])
    condition_score = rng.choice([1, 2, 3, 4, 5], size=config.N_SAMPLES, p=[0.04, 0.12, 0.34, 0.35, 0.15])
    location_tier = rng.choice(
        config.LOCATION_TIERS,
        size=config.N_SAMPLES,
        p=[0.30, 0.55, 0.15],
    )

    return pd.DataFrame(
        {
            "square_footage": square_footage,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "floors": floors,
            "age_of_house": age_of_house,
            "has_waterfront": has_waterfront,
            "condition_score": condition_score,
            "location_tier": location_tier,
        }
    )


def _compute_price(features: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Compute the target as a linear combination of features plus noise."""
    p = config.TRUE_PARAMS
    price = np.full(len(features), p["intercept"], dtype=float)

    for col in config.NUMERIC_FEATURES:
        price = price + features[col].to_numpy() * p[col]

    premium = features["location_tier"].map(p["location_premium"]).to_numpy()
    price = price + premium

    # Gaussian noise injects irreducible error so R^2 stays realistic (< 1).
    price = price + rng.normal(loc=0.0, scale=config.NOISE_STD, size=len(features))

    # Prices must be positive integers (USD).
    return np.maximum(price, 10_000.0).round().astype("int64")


def generate_dataset(path: str | None = None) -> pd.DataFrame:
    """Generate the synthetic dataset and persist it to ``config.DATA_PATH``.

    Parameters
    ----------
    path:
        Optional override for the destination CSV.  Defaults to
        ``config.DATA_PATH``.

    Returns
    -------
    pandas.DataFrame
        The freshly generated dataset ordered as ``config.FEATURE_COLUMNS``.
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    features = _sample_features(rng)
    features[config.TARGET] = _compute_price(features, rng)

    df = features[config.FEATURE_COLUMNS]
    destination = Path(path) if path is not None else config.DATA_PATH
    df.to_csv(destination, index=False)
    print(f"[data_generator] Wrote {len(df)} rows to {destination}")
    return df
