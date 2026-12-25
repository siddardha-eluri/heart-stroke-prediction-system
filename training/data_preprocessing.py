"""
data_preprocessing.py
=====================
Loads the raw stroke dataset, performs feature engineering, and produces
stratified train/test splits that are saved to data/processed/.

Feature order and categorical definitions match backend/app/model_service.py
exactly so that training artefacts and the production API are always in sync.

Usage
-----
    python -m training.data_preprocessing

Dataset must be placed at:
    <project_root>/data/raw/healthcare-dataset-stroke-data.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Project-root anchoring — works regardless of the caller's CWD.
# ---------------------------------------------------------------------------
_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parent.parent   # training/ -> project root

_RAW_CSV = _PROJECT_ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Authoritative feature constants (must match backend/app/model_service.py)
# ---------------------------------------------------------------------------
FEATURE_ORDER: list[str] = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "avg_glucose_level",
    "bmi",
    "bmi_missing",
    "smoking_status",
]

CAT_FEATURE_NAMES: list[str] = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]

CAT_FEATURE_INDICES: list[int] = [FEATURE_ORDER.index(c) for c in CAT_FEATURE_NAMES]

# Numeric feature bounds — used by export_model.py and feature schema generation.
NUMERIC_BOUNDS: dict[str, tuple[int, int]] = {
    "age": (1, 120),
    "avg_glucose_level": (0, 500),
    "bmi": (10, 70),
}

TARGET_COLUMN = "stroke"


def _check_dataset() -> None:
    """Exit with a helpful message if the dataset CSV is absent."""
    if not _RAW_CSV.is_file():
        print(
            "\n[data_preprocessing] Dataset missing.\n"
            "Place  healthcare-dataset-stroke-data.csv  in\n"
            f"  {_RAW_CSV.parent}\n"
            "and re-run this script.\n"
        )
        sys.exit(0)


def load_and_preprocess() -> tuple:
    """
    Load the raw CSV, engineer features, and return
    (X_train, X_test, y_train, y_test) as pandas DataFrames / Series.

    Steps
    -----
    1. Drop the ``id`` column.
    2. Add ``bmi_missing`` indicator (1 if bmi is NaN, else 0).
    3. Leave ``bmi`` as NaN so CatBoost can handle it natively.
    4. Keep ``smoking_status`` values as-is (Unknown is a valid category).
    5. Stratified 80/20 split with random_state=42.
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split

    _check_dataset()

    df = pd.read_csv(_RAW_CSV)
    print(f"[data_preprocessing] Loaded {len(df):,} rows from {_RAW_CSV.name}")

    # Drop non-predictor columns
    df = df.drop(columns=["id"], errors="ignore")

    # Drop the single 'Other' gender row to avoid a near-empty category
    df = df[df["gender"] != "Other"].copy()
    print(f"[data_preprocessing] After dropping 'Other' gender: {len(df):,} rows")

    # --- Feature engineering ---
    # bmi_missing indicator before we leave bmi as NaN
    df["bmi_missing"] = df["bmi"].isna().astype(int)

    # Ensure all FEATURE_ORDER columns are present
    for col in FEATURE_ORDER:
        if col not in df.columns:
            raise ValueError(
                f"Expected column '{col}' not found in dataset. "
                f"Columns present: {list(df.columns)}"
            )

    X = df[FEATURE_ORDER].copy()
    y = df[TARGET_COLUMN].copy()

    print(f"[data_preprocessing] Class distribution:\n{y.value_counts()}")
    print(f"[data_preprocessing] Positive-class rate: {y.mean():.4f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(
        f"[data_preprocessing] Train: {len(X_train):,} rows | "
        f"Test: {len(X_test):,} rows"
    )

    return X_train, X_test, y_train, y_test


def save_splits(X_train, X_test, y_train, y_test) -> None:
    """Persist train/test splits to data/processed/."""
    _PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(_PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(_PROCESSED_DIR / "X_test.csv", index=False)
    y_train.to_csv(_PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(_PROCESSED_DIR / "y_test.csv", index=False)

    print(f"[data_preprocessing] Splits saved to {_PROCESSED_DIR}")


def load_splits() -> tuple:
    """
    Load previously saved splits from data/processed/.
    Returns (X_train, X_test, y_train, y_test).
    """
    import pandas as pd

    X_train = pd.read_csv(_PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(_PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(_PROCESSED_DIR / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(_PROCESSED_DIR / "y_test.csv").squeeze("columns")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    _check_dataset()
    X_train, X_test, y_train, y_test = load_and_preprocess()
    save_splits(X_train, X_test, y_train, y_test)
    print("[data_preprocessing] Done.")
