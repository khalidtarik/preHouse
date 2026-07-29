"""End-to-end orchestration of the Urban Housing Price Predictor pipeline.

Run with::

    python main.py

The pipeline executes the five steps defined in
``housing_price_prediction_spec.md``:

1. Environment Setup & Data Loading  (src.data_loader)
2. Exploratory Data Analysis & Cleaning (src.eda)
3. Data Preprocessing                  (src.preprocessing)
4. Model Training                      (src.model.train)
5. Model Evaluation                    (src.model.evaluate)
"""

from __future__ import annotations

import sys
import traceback

from src import config
from src import data_loader, eda, model, preprocessing


def run_pipeline() -> int:
    """Execute every stage of the specification in order.

    Returns
    -------
    int
        Process exit code (0 on success, 1 on failure).
    """
    config.ensure_output_dirs()
    print("=" * 70)
    print("Urban Housing Price Predictor - Multiple Linear Regression")
    print("=" * 70)

    # Step 3.1 - Data Loading
    print("\n[Step 3.1] Loading data ...")
    df = data_loader.load_data()

    # Step 3.2 - EDA & Cleaning
    print("\n[Step 3.2] Exploratory Data Analysis & Cleaning ...")
    cleaned = eda.run_eda(df)

    # Step 3.3 - Preprocessing
    print("\n[Step 3.3] Preprocessing (encoding, split, scaling) ...")
    data = preprocessing.preprocess(cleaned)

    # Step 3.4 - Model Training
    print("\n[Step 3.4] Training Multiple Linear Regression ...")
    lr_model = model.train(data)

    # Step 3.5 - Model Evaluation
    print("\n[Step 3.5] Evaluating model ...")
    model.evaluate(lr_model, data)

    print("\n" + "=" * 70)
    print("Pipeline finished successfully. See the 'outputs/' folder for artefacts.")
    print("=" * 70)
    return 0


def main() -> int:
    try:
        return run_pipeline()
    except FileNotFoundError as exc:
        print(f"\n[ERROR] Data file issue: {exc}", file=sys.stderr)
    except KeyError as exc:
        print(f"\n[ERROR] Schema issue: {exc}", file=sys.stderr)
    except Exception:  # noqa: BLE001 - top-level safety net
        print("\n[ERROR] Unexpected failure during pipeline execution:", file=sys.stderr)
        traceback.print_exc()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
