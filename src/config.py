"""Central configuration for the Urban Housing Price Predictor pipeline.

Keeping every tunable knob in one module makes the project easy to audit and
re-run: paths, reproducibility seeds, feature definitions and the data
schema all live here.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Filesystem layout
# --------------------------------------------------------------------------- #
# PROJECT_ROOT is the repository root (two levels up: src/config.py -> src -> root)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Source dataset.  When this file is missing, ``src.data_generator`` will
# synthesise a realistic benchmark dataset at this location.
DATA_PATH: Path = PROJECT_ROOT / "housing_data.csv"

# All generated artefacts (plots, metrics, serialised model) land here.
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"
EDA_DIR: Path = OUTPUT_DIR / "eda"
MODEL_DIR: Path = OUTPUT_DIR / "model"

# --------------------------------------------------------------------------- #
# Reproducibility / split configuration
# --------------------------------------------------------------------------- #
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

# --------------------------------------------------------------------------- #
# Dataset schema
# --------------------------------------------------------------------------- #
TARGET: str = "price"

# Numeric predictors as described in the specification (Section 2).
NUMERIC_FEATURES: list[str] = [
    "square_footage",
    "bedrooms",
    "bathrooms",
    "floors",
    "age_of_house",
    "has_waterfront",
    "condition_score",
]

# Categorical predictor that will be one-hot encoded.
CATEGORICAL_FEATURES: list[str] = ["location_tier"]

# Allowed neighbourhood tiers (Tier_1 = Prime, Tier_2 = Suburban,
# Tier_3 = Rural / Outskirts).
LOCATION_TIERS: list[str] = ["Tier_1", "Tier_2", "Tier_3"]

# The full ordered column layout used when synthesising the dataset.
FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]

# --------------------------------------------------------------------------- #
# Synthetic data generation parameters (used only as a fallback)
# --------------------------------------------------------------------------- #
N_SAMPLES: int = 3000
NOISE_STD: float = 30_000.0

# "Ground truth" coefficients used solely to manufacture a believable dataset
# so the trained model has meaningful signal to recover.
TRUE_PARAMS: dict = {
    "intercept": 50_000.0,
    "square_footage": 200.0,
    "bedrooms": 15_000.0,
    "bathrooms": 25_000.0,
    "floors": 10_000.0,
    "age_of_house": -2_500.0,
    "has_waterfront": 150_000.0,
    "condition_score": 20_000.0,
    # Absolute location premium applied per tier before the train/test split.
    "location_premium": {"Tier_1": 80_000.0, "Tier_2": 10_000.0, "Tier_3": -40_000.0},
}


def ensure_output_dirs() -> None:
    """Create every output directory used by the pipeline (idempotent)."""
    for directory in (OUTPUT_DIR, EDA_DIR, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
