"""
external_validation.py
======================
Validates the production model on an independent external dataset.

If no external dataset is found in data/external/, prints instructions
and exits cleanly.

Expected file location
----------------------
  data/external/<any_filename>.csv

The CSV must contain the same predictor columns as the main dataset
(columns will be aligned to FEATURE_ORDER automatically) plus a
``stroke`` column as the ground-truth label.

Outputs
-------
  training/artifacts/external_validation_results.json

Usage
-----
    python -m training.external_validation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parent.parent

_EXTERNAL_DIR = _PROJECT_ROOT / "data" / "external"
_ARTIFACTS_DIR = _PROJECT_ROOT / "training" / "artifacts"
_MODELS_DIR = _PROJECT_ROOT / "models"
_MODEL_PATH = _MODELS_DIR / "strokeguard_catboost.cbm"


def _check_external_data() -> Path | None:
    """Return path to first CSV found in data/external/, or None."""
    if not _EXTERNAL_DIR.is_dir():
        return None
    csvs = list(_EXTERNAL_DIR.glob("*.csv"))
    return csvs[0] if csvs else None


def _compute_metrics(y_true, y_pred, y_proba) -> dict:
    from sklearn.metrics import (
        accuracy_score, average_precision_score, balanced_accuracy_score,
        confusion_matrix, f1_score, matthews_corrcoef, precision_score,
        recall_score, roc_auc_score,
    )

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": cm.tolist(),
    }


def run_external_validation(csv_path: Path) -> dict:
    import json as _json
    import pandas as pd
    from catboost import CatBoostClassifier, Pool

    from training.data_preprocessing import CAT_FEATURE_INDICES, FEATURE_ORDER

    print(f"[external_validation] Loading external dataset: {csv_path}")
    df = pd.read_csv(csv_path)

    # Drop id if present
    df = df.drop(columns=["id"], errors="ignore")

    target_col = "stroke"
    if target_col not in df.columns:
        print(
            f"[external_validation] ERROR: '{target_col}' column not found in {csv_path}.\n"
            "The external CSV must contain a 'stroke' column (0/1)."
        )
        sys.exit(1)

    y_ext = df[target_col]

    # Add bmi_missing if needed
    if "bmi_missing" not in df.columns:
        df["bmi_missing"] = df["bmi"].isna().astype(int)

    # Align columns to FEATURE_ORDER
    missing_cols = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing_cols:
        print(
            f"[external_validation] ERROR: Missing columns in external dataset: "
            f"{missing_cols}"
        )
        sys.exit(1)

    X_ext = df[FEATURE_ORDER].copy()

    # Load threshold
    threshold = 0.5
    threshold_path = _MODELS_DIR / "threshold.json"
    if threshold_path.is_file():
        with open(threshold_path) as fh:
            threshold = _json.load(fh).get("threshold", 0.5)

    # Load model
    if not _MODEL_PATH.is_file():
        print(f"[external_validation] ERROR: Model not found at {_MODEL_PATH}")
        sys.exit(1)

    model = CatBoostClassifier()
    model.load_model(str(_MODEL_PATH))
    print(f"[external_validation] Model loaded. Threshold: {threshold}")

    pool = Pool(X_ext, cat_features=CAT_FEATURE_INDICES)
    y_proba = model.predict_proba(pool)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    metrics = _compute_metrics(y_ext, y_pred, y_proba)
    print(
        f"[external_validation] ROC-AUC={metrics['roc_auc']:.4f} | "
        f"PR-AUC={metrics['pr_auc']:.4f} | Recall={metrics['recall']:.4f}"
    )

    return {
        "external_dataset": csv_path.name,
        "n_samples": int(len(X_ext)),
        "n_positive": int(y_ext.sum()),
        "threshold_used": float(threshold),
        "metrics": metrics,
    }


def main() -> None:
    ext_csv = _check_external_data()

    if ext_csv is None:
        print(
            "\n[external_validation] No external dataset found.\n"
            "To run external validation:\n"
            f"  1. Place a CSV file in  {_EXTERNAL_DIR}\n"
            "  2. The CSV must contain the same predictor columns as the\n"
            "     main dataset, plus a 'stroke' column (0/1 ground truth).\n"
            "  3. Re-run  python -m training.external_validation\n"
        )
        sys.exit(0)

    results = run_external_validation(ext_csv)

    _ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _ARTIFACTS_DIR / "external_validation_results.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"[external_validation] Results saved to {out_path}")


if __name__ == "__main__":
    main()
