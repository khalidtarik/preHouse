"""Predict sale prices for new/unseen houses using the trained model.

This script loads the artefacts produced by ``main.py`` (model, scaler and the
training feature order) and applies them to fresh input.  Three input modes
are supported:

1. Default      - predict on a few built-in example houses.
2. Single house - pass individual attributes via CLI flags.
3. Batch        - supply a CSV whose columns match ``housing_data.csv`` *minus*
                  the ``price`` column.

Examples
--------
    python predict.py                      # built-in examples
    python predict.py --sf 2000 --bed 3 --bath 2 --floors 2 --age 10 \\
        --waterfront 0 --condition 4 --tier Tier_2
    python predict.py --csv new_listings.csv --out predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from joblib import load as joblib_load
except Exception:  # pragma: no cover
    joblib_load = None

from src import config


def encode_for_prediction(raw: pd.DataFrame, feature_order: list[str]) -> pd.DataFrame:
    """One-hot encode new data so it matches the training feature schema.

    Unlike training-time encoding we deliberately keep *all* dummy columns
    (``drop_first=False``).  ``pd.get_dummies`` with ``drop_first=True`` would
    erase the lone category of a single-row input (e.g. a house whose only
    ``location_tier`` is ``Tier_2``), silently zeroing that feature.  By keeping
    every level and then ``reindex``-ing to ``feature_order`` we both drop the
    reference level (``Tier_1``) and fill any absent level with 0 - exactly
    matching how the model was trained.
    """
    encoded = pd.get_dummies(raw, columns=config.CATEGORICAL_FEATURES, drop_first=False)
    bool_cols = encoded.select_dtypes(include="bool").columns
    encoded[bool_cols] = encoded[bool_cols].astype(int)
    return encoded.reindex(columns=feature_order, fill_value=0)


# Column names expected in raw (pre-encoding) house input.
RAW_FEATURE_COLUMNS = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES

EXAMPLE_HOUSES = [
    # square_footage, bedrooms, bathrooms, floors, age, waterfront, condition, tier
    [2000, 3, 2.0, 2, 10, 0, 4, "Tier_2"],   # typical suburban home
    [3500, 4, 3.0, 2, 2, 1, 5, "Tier_1"],    # prime waterfront new build
    [1100, 2, 1.0, 1, 60, 0, 2, "Tier_3"],   # small older rural home
]


def load_artefacts():
    """Load the trained model, scaler and feature order from disk."""
    model_path = config.MODEL_DIR / "linear_regression_model.joblib"
    scaler_path = config.MODEL_DIR / "scaler.joblib"
    names_path = config.MODEL_DIR / "feature_names.json"

    missing = [p for p in (model_path, scaler_path, names_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Trained artefacts not found: "
            + ", ".join(str(p) for p in missing)
            + "\nRun `python main.py` first to train the model."
        )

    model = joblib_load(model_path)
    scaler = joblib_load(scaler_path)
    feature_names = pd.read_json(names_path)[0].tolist()
    return model, scaler, feature_names


def prepare_frame(rows: list[list], feature_order: list[str]) -> pd.DataFrame:
    """Build a raw-feature DataFrame and encode it to match the training schema."""
    raw = pd.DataFrame(rows, columns=RAW_FEATURE_COLUMNS)
    return encode_for_prediction(raw, feature_order)


def predict_rows(model, scaler, feature_order, rows) -> np.ndarray:
    """Encode, scale and predict for a list of raw feature rows."""
    encoded = prepare_frame(rows, feature_order)
    scaled = scaler.transform(encoded)
    return model.predict(scaled)


def run_examples(model, scaler, feature_order) -> None:
    """Predict prices for the built-in example houses."""
    print("\nPredictions for example houses:")
    prices = predict_rows(model, scaler, feature_order, EXAMPLE_HOUSES)
    raw = pd.DataFrame(EXAMPLE_HOUSES, columns=RAW_FEATURE_COLUMNS)
    raw["predicted_price"] = np.round(prices).astype("int64")
    print(raw.to_string(index=False))


def run_csv(model, scaler, feature_order, csv_path: Path, out_path: Path | None) -> None:
    """Predict prices for every row in a CSV file and optionally save results."""
    df = pd.read_csv(csv_path)

    # The input CSV must contain every raw feature column; a stray `price`
    # column (e.g. a held-out validation set) is tolerated and dropped.
    missing = [c for c in RAW_FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Input CSV is missing required columns: {missing}")

    input_rows = df[RAW_FEATURE_COLUMNS].values.tolist()
    prices = predict_rows(model, scaler, feature_order, input_rows)

    result = df.copy()
    result["predicted_price"] = np.round(prices).astype("int64")
    print("\nBatch predictions:")
    print(result.to_string(index=False))

    if out_path is not None:
        result.to_csv(out_path, index=False)
        print(f"\n[predict] Saved predictions -> {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict house prices with the trained model.")
    parser.add_argument("--csv", type=Path, help="CSV of new houses to score (batch mode).")
    parser.add_argument("--out", type=Path, help="Where to save batch predictions.")
    # Single-house CLI overrides.
    parser.add_argument("--sf", type=float, help="square_footage")
    parser.add_argument("--bed", type=float, help="bedrooms")
    parser.add_argument("--bath", type=float, help="bathrooms")
    parser.add_argument("--floors", type=float, help="floors")
    parser.add_argument("--age", type=float, help="age_of_house")
    parser.add_argument("--waterfront", type=int, choices=[0, 1], help="has_waterfront (0/1)")
    parser.add_argument("--condition", type=float, help="condition_score (1-5)")
    parser.add_argument("--tier", choices=config.LOCATION_TIERS, help="location_tier")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        model, scaler, feature_order = load_artefacts()
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
        return 1

    single_flags = [args.sf, args.bed, args.bath, args.floors, args.age,
                    args.waterfront, args.condition, args.tier]

    try:
        if args.csv is not None:
            if not args.csv.exists():
                print(f"[ERROR] CSV not found: {args.csv}")
                return 1
            run_csv(model, scaler, feature_order, args.csv, args.out)
        elif any(v is not None for v in single_flags):
            missing = [name for name, val in zip(
                RAW_FEATURE_COLUMNS, single_flags) if val is None]
            if missing:
                print(f"[ERROR] Missing required flags: {missing}")
                return 1
            row = [v for v in single_flags]
            prices = predict_rows(model, scaler, feature_order, [row])
            raw = pd.DataFrame([row], columns=RAW_FEATURE_COLUMNS)
            raw["predicted_price"] = int(round(prices[0]))
            print("\nSingle-house prediction:")
            print(raw.to_string(index=False))
        else:
            run_examples(model, scaler, feature_order)
    except (KeyError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
