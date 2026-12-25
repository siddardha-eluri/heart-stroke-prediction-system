"""
threshold_optimization.py
=========================
Optimises the decision threshold by maximising F2-score (beta=2) on
out-of-fold calibrated (or uncalibrated fallback) predictions from the
training split.  The final test set is never used here.

The selected threshold is frozen and written to models/threshold.json.

Outputs
-------
  models/threshold.json

Usage
-----
    python -m training.threshold_optimization

Prerequisites
-------------
Run  python -m training.data_preprocessing  and
     python -m training.calibration  first (calibration.pkl is used if
     present, otherwise raw probabilities are used).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parent.parent

_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
_MODELS_DIR = _PROJECT_ROOT / "models"


def _check_dataset() -> None:
    _csv = _PROJECT_ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
    if not _csv.is_file():
        print(
            "\n[threshold_optimization] Dataset missing.\n"
            "Place  healthcare-dataset-stroke-data.csv  in\n"
            f"  {_csv.parent}\n"
            "and re-run  python -m training.data_preprocessing  first.\n"
        )
        sys.exit(0)


def _check_processed() -> None:
    required = ["X_train.csv", "y_train.csv"]
    missing = [f for f in required if not (_PROCESSED_DIR / f).is_file()]
    if missing:
        print(
            "\n[threshold_optimization] Processed data not found.\n"
            "Run  python -m training.data_preprocessing  first.\n"
        )
        sys.exit(0)


def _fbeta_score(precision, recall, beta=2.0) -> float:
    """Compute F-beta from precision and recall (avoids divide-by-zero)."""
    denom = (beta ** 2) * precision + recall
    if denom == 0:
        return 0.0
    return (1 + beta ** 2) * precision * recall / denom


def run_threshold_optimization() -> dict:
    import joblib
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier, Pool
    from sklearn.metrics import precision_score, recall_score
    from sklearn.model_selection import StratifiedKFold

    from training.data_preprocessing import CAT_FEATURE_INDICES

    X_train = pd.read_csv(_PROCESSED_DIR / "X_train.csv")
    y_train = pd.read_csv(_PROCESSED_DIR / "y_train.csv").squeeze("columns")

    # --- Generate OOF predictions ---
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_proba = np.zeros(len(y_train))

    cal_pkl = _MODELS_DIR / "calibration.pkl"
    use_calibrated = cal_pkl.is_file()

    print(
        f"[threshold_optimization] Calibrator found: {use_calibrated}. "
        f"Using {'calibrated' if use_calibrated else 'uncalibrated'} probabilities."
    )

    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr = X_train.iloc[train_idx].reset_index(drop=True)
        X_val = X_train.iloc[val_idx].reset_index(drop=True)
        y_tr = y_train.iloc[train_idx].reset_index(drop=True)

        base_model = CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            random_seed=42,
            verbose=0,
            cat_features=CAT_FEATURE_INDICES,
        )
        base_model.fit(Pool(X_tr, label=y_tr, cat_features=CAT_FEATURE_INDICES))

        if use_calibrated:
            calibrator = joblib.load(cal_pkl)
            # Use the calibrator's predict_proba on the fold validation data
            try:
                proba = calibrator.predict_proba(X_val)[:, 1]
            except Exception:
                proba = base_model.predict_proba(Pool(X_val, cat_features=CAT_FEATURE_INDICES))[:, 1]
        else:
            proba = base_model.predict_proba(Pool(X_val, cat_features=CAT_FEATURE_INDICES))[:, 1]

        oof_proba[val_idx] = proba

    y_arr = np.array(y_train)

    # --- Grid search threshold by F2-score ---
    thresholds = np.arange(0.10, 0.90, 0.01)
    best_threshold = 0.5
    best_f2 = -1.0
    threshold_grid_results = []

    for t in thresholds:
        y_pred_t = (oof_proba >= t).astype(int)
        prec = precision_score(y_arr, y_pred_t, zero_division=0)
        rec = recall_score(y_arr, y_pred_t, zero_division=0)
        f2 = _fbeta_score(prec, rec, beta=2.0)
        threshold_grid_results.append({"threshold": float(t), "f2": float(f2),
                                        "precision": float(prec), "recall": float(rec)})
        if f2 > best_f2:
            best_f2 = f2
            best_threshold = float(t)

    print(
        f"[threshold_optimization] Best threshold: {best_threshold:.2f} | "
        f"F2-score: {best_f2:.4f}"
    )

    result = {
        "threshold": round(float(best_threshold), 2),
        "method": "f2_maximization",
        "f2_score": round(float(best_f2), 6),
        "note": "Selected on training CV validation folds only. Test set never used.",
        "calibrated_probabilities_used": use_calibrated,
        "beta": 2.0,
    }

    return result


def main() -> None:
    _check_dataset()
    _check_processed()

    result = run_threshold_optimization()

    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    threshold_path = _MODELS_DIR / "threshold.json"
    with open(threshold_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print(f"[threshold_optimization] threshold.json saved to {threshold_path}")


if __name__ == "__main__":
    main()
