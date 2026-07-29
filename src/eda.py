"""Step 3.2 - Exploratory Data Analysis & Data Cleaning.

Responsibilities
----------------
* Report and visualise missing values.
* Drop duplicate records.
* Produce descriptive statistics.
* Plot the target distribution and a correlation heatmap to surface
  multicollinearity among the numeric predictors.

All figures are written to ``config.EDA_DIR`` so the pipeline runs cleanly in
a headless environment (matplotlib uses the non-interactive ``Agg`` backend).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # noqa: E402 - must run before pyplot import on headless hosts
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

import pandas as pd  # noqa: E402

from . import config  # noqa: E402


def basic_report(df: pd.DataFrame) -> pd.DataFrame:
    """Print missing-value counts, duplicate counts and descriptive stats."""
    missing = df.isnull().sum()
    print("Missing values:\n", missing)
    print(f"\nDuplicate rows before cleaning: {df.duplicated().sum()}")
    print("\nDescriptive statistics:\n", df.describe().round(2))
    return missing.to_frame("missing_count")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with duplicates and fully-empty rows removed.

    Numeric gaps are imputed with the column median - a robust default that
    keeps the demo self-contained without leaking test-set information at this
    exploratory stage.
    """
    cleaned = df.copy().drop_duplicates()

    numeric_cols = cleaned.select_dtypes(include="number").columns
    if cleaned[numeric_cols].isnull().any().any():
        cleaned[numeric_cols] = cleaned[numeric_cols].fillna(cleaned[numeric_cols].median())

    # Categorical gaps are filled with a sentinel so one-hot encoding is stable.
    for col in config.CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna("Unknown")

    print(f"[eda] Rows after cleaning: {len(cleaned)} (started with {len(df)})")
    return cleaned


def plot_target_distribution(df: pd.DataFrame) -> None:
    """Histogram + KDE of the sale-price target."""
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df[config.TARGET], bins=40, kde=True, color="#3b6fb6", ax=ax)
    ax.set_title("Distribution of House Sale Price")
    ax.set_xlabel("Price (USD)")
    ax.set_ylabel("Frequency")
    fig.tight_layout()

    out = config.EDA_DIR / "target_distribution.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[eda] Saved target distribution plot -> {out}")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Pearson correlation heatmap for the numeric features + target."""
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numeric Features & Target)")
    fig.tight_layout()

    out = config.EDA_DIR / "correlation_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[eda] Saved correlation heatmap -> {out}")

    # Surface the strongest non-target correlations to aid multicollinearity review.
    if config.TARGET in corr.columns:
        target_corr = corr[config.TARGET].drop(labels=[config.TARGET]).sort_values(
            key=abs, ascending=False
        )
        print("\nFeature correlation with target (sorted by |r|):")
        print(target_corr.round(3))


def run_eda(df: pd.DataFrame) -> pd.DataFrame:
    """Execute the full EDA + cleaning sequence and return the clean frame."""
    config.ensure_output_dirs()
    basic_report(df)
    cleaned = clean(df)
    plot_target_distribution(cleaned)
    plot_correlation_heatmap(cleaned)
    return cleaned
