"""
train_catboost.py
=================
Trains a CatBoost classifier on the processed training split using
5-fold StratifiedKFold cross-validation and reports nine evaluation metrics
per fold plus a confusion matrix.

Results are saved to training/artifacts/catboost_cv_results.json.

Usage
-----
    python -m training.train_catboost

Prerequisites
-------------
Run  python -m training.data_preprocessing  first to create data/processed/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parent.parent

_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
_ARTIFACTS_DIR = _PROJECT_ROOT / "training" / "artifacts"


def _check_processed() -> None:
    required = ["X_train.csv", "y_train.csv"]
    missing = [f for f in required if not (_PROCESSED_DIR / f).is_file()]
    if missing:
        print(
            "\n[train_catboost] Processed data not found.\n"
            "Run  python -m training.data_preprocessing  first.\n"
            "If the dataset CSV is absent, see data/raw/ instructions.\n"
        )
        sys.exit(0)


def _check_dataset() -> None:
    _csv = _PROJECT_ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
    if not _csv.is_file():
        print(
            "\n[train_catboost] Dataset missing.\n"
            "Place  healthcare-dataset-stroke-data.csv  in\n"
            f"  {_csv.parent}\n"
            "and re-run  python -m training.data_preprocessing  first.\n"
        )
        sys.exit(0)


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score,
        confusion_matrix, balanced_accuracy_score, matthews_corrcoef,
    )
    import numpy as np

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


def run_cv() -> dict:
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier, Pool
    from sklearn.model_selection import StratifiedKFold

    from training.data_preprocessing import CAT_FEATURE_INDICES, FEATURE_ORDER

    X_train = pd.read_csv(_PROCESSED_DIR / "X_train.csv")
    y_train = pd.read_csv(_PROCESSED_DIR / "y_train.csv").squeeze("columns")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_results: list[dict] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_tr = X_train.iloc[train_idx].reset_index(drop=True)
        X_val = X_train.iloc[val_idx].reset_index(drop=True)
        y_tr = y_train.iloc[train_idx].reset_index(drop=True)
        y_val = y_train.iloc[val_idx].reset_index(drop=True)

        model = CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            random_seed=42,
            verbose=0,
            eval_metric="AUC",
            cat_features=CAT_FEATURE_INDICES,
        )

        train_pool = Pool(X_tr, label=y_tr, cat_features=CAT_FEATURE_INDICES)
        val_pool = Pool(X_val, cat_features=CAT_FEATURE_INDICES)

        model.fit(train_pool)

        y_proba = model.predict_proba(val_pool)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        metrics = compute_metrics(y_val, y_pred, y_proba)
        metrics["fold"] = fold_idx
        fold_results.append(metrics)

        print(
            f"[train_catboost] Fold {fold_idx} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | "
            f"PR-AUC={metrics['pr_auc']:.4f} | "
            f"Recall={metrics['recall']:.4f}"
        )

    # Aggregate stats (exclude confusion_matrix and fold keys)
    metric_keys = [
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc", "specificity", "balanced_accuracy", "mcc",
    ]
    summary: dict[str, dict] = {}
    for k in metric_keys:
        vals = [r[k] for r in fold_results]
        summary[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "per_fold": vals,
        }

    result = {
        "model": "CatBoost",
        "n_folds": 5,
        "random_seed": 42,
        "fold_results": fold_results,
        "summary": summary,
    }

    print(
        f"\n[train_catboost] CV Summary | "
        f"ROC-AUC={summary['roc_auc']['mean']:.4f}±{summary['roc_auc']['std']:.4f} | "
        f"PR-AUC={summary['pr_auc']['mean']:.4f}±{summary['pr_auc']['std']:.4f}"
    )

    return result


def main() -> None:
    _check_dataset()
    _check_processed()

    _ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    results = run_cv()

    out_path = _ARTIFACTS_DIR / "catboost_cv_results.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"[train_catboost] Results saved to {out_path}")


if __name__ == "__main__":
    main()
