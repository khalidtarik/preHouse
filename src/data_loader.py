"""Step 3.1 - Environment Setup & Data Loading.

Responsibilities
----------------
* Import the libraries required by the whole pipeline.
* Locate (or auto-generate) ``housing_data.csv``.
* Return a clean :class:`pandas.DataFrame` together with basic shape/head
  diagnostics.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config, data_generator


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the housing dataset, generating it on the fly when absent.

    Parameters
    ----------
    path:
        Optional explicit location of ``housing_data.csv``.  Falls back to
        ``config.DATA_PATH``.

    Returns
    -------
    pandas.DataFrame
        The raw dataset ready for EDA.

    Raises
    ------
    FileNotFoundError
        If the configured path does not exist **and** automatic generation
        fails for any reason.
    """
    source = Path(path) if path is not None else config.DATA_PATH

    if not source.exists():
        print(f"[data_loader] '{source}' not found - generating a synthetic dataset.")
        data_generator.generate_dataset(source)

    try:
        df = pd.read_csv(source)
    except Exception as exc:  # pragma: no cover - defensive guard
        raise FileNotFoundError(
            f"Unable to read dataset from '{source}'. Underlying error: {exc}"
        ) from exc

    # Guard against a dataset that does not contain the expected target column.
    if config.TARGET not in df.columns:
        raise KeyError(
            f"Column '{config.TARGET}' is missing from '{source}'. "
            f"Ensure the dataset contains the sale-price target."
        )

    print(f"[data_loader] Loaded dataset from {source}")
    print("Dataset Shape:", df.shape)
    print(df.head())
    return df
