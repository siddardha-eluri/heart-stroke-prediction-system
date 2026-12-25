"""
leakage_experiment.py
=====================
Four experiments studying class imbalance and data-leakage effects.

Experiment A — Raw imbalanced CatBoost (5-fold CV, baseline).
Experiment B — CatBoost with auto class weights (5-fold CV).
Experiment C — CatBoost with SMOTENC applied *inside each training fold*
               via an imblearn Pipeline (valid, leakage-safe).
Experiment D — INTENTIONALLY INVALID LEAKAGE DEMONSTRATION.
               SMOTENC is applied *before* the train/test split.
               *** DO NOT USE FOR MODEL SELECTION OR DEPLOYMENT. ***
               This experiment exists only to quantify the metric
               inflation caused by leakage.

Results saved to: training/artifacts/leakage_results.json

Usage
-----
    python -m training.leakage_experiment

Prerequisites
-------------
Run  python -m training.data_preprocessing  first.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parent.parent

_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
_RAW_CSV = _PROJECT_ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
_ARTIFACTS_DIR = _PROJECT_ROOT / "training" / "artifacts"


def _check_dataset() -> None:
    if not _RAW_CSV.is_file():
        print(
            "\n[leakage_experiment] Dataset missing.\n"
            "Place  healthcare-dataset-stroke-data.csv  in\n"
            f"  {_RAW_CSV.parent}\n"
            "and re-run  python -m training.data_preprocessing  first.\n"
        )
        sys.exit(0)


def _check_processed() -> None:
    required = ["X_train.csv", "y_train.csv", "X_test.csv", "y_test.csv"]
    missing = [f for f in required if not (_PROCESSED_DIR / f).is_file()]
    if missing:
        print(
            "\n[leakage_experiment] Processed data not found.\n"
            "Run  python -m training.data_preprocessing  first.\n"
        )
        sys.exit(0)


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


def _cv_catboost(X_train, y_train, cat_indices, **extra_params) -> dict:
    """Run 5-fold CV and return aggregated metrics dict."""
    import numpy as np
    from catboost import CatBoostClassifier, Pool
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics: list[dict] = []

    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr = X_train.iloc[train_idx].reset_index(drop=True)
        X_val = X_train.iloc[val_idx].reset_index(drop=True)
        y_tr = y_train.iloc[train_idx].reset_index(drop=True)
        y_val = y_train.iloc[val_idx].reset_index(drop=True)

        params = dict(iterations=300, learning_rate=0.05, depth=6,
                      random_seed=42, verbose=0,
                      cat_features=cat_indices, **extra_params)
        model = CatBoostClassifier(**params)
        model.fit(Pool(X_tr, label=y_tr, cat_features=cat_indices))

        y_proba = model.predict_proba(Pool(X_val, cat_features=cat_indices))[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        fold_metrics.append(_compute_metrics(y_val, y_pred, y_proba))

    metric_keys = [
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc", "specificity", "balanced_accuracy", "mcc",
    ]
    summary: dict = {}
    for k in metric_keys:
        vals = [m[k] for m in fold_metrics]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    return {"fold_results": fold_metrics, "summary": summary}


# ---------------------------------------------------------------------------
# Experiment A — raw imbalanced CatBoost
# ---------------------------------------------------------------------------
def experiment_a(X_train, y_train, cat_indices) -> dict:
    print("[leakage_experiment] Experiment A: Raw imbalanced CatBoost (5-fold CV)")
    result = _cv_catboost(X_train, y_train, cat_indices)
    s = result["summary"]
    print(
        f"  ROC-AUC={s['roc_auc']['mean']:.4f}±{s['roc_auc']['std']:.4f} | "
        f"PR-AUC={s['pr_auc']['mean']:.4f}±{s['pr_auc']['std']:.4f}"
    )
    return {
        "experiment": "A",
        "description": "Raw imbalanced CatBoost — 5-fold CV baseline",
        "valid": True,
        **result,
    }


# ---------------------------------------------------------------------------
# Experiment B — CatBoost with class weights
# ---------------------------------------------------------------------------
def experiment_b(X_train, y_train, cat_indices) -> dict:
    print("[leakage_experiment] Experiment B: CatBoost with auto class weights")
    result = _cv_catboost(X_train, y_train, cat_indices, auto_class_weights="Balanced")
    s = result["summary"]
    print(
        f"  ROC-AUC={s['roc_auc']['mean']:.4f}±{s['roc_auc']['std']:.4f} | "
        f"PR-AUC={s['pr_auc']['mean']:.4f}±{s['pr_auc']['std']:.4f}"
    )
    return {
        "experiment": "B",
        "description": "CatBoost with auto_class_weights='Balanced' — 5-fold CV",
        "valid": True,
        **result,
    }


# ---------------------------------------------------------------------------
# Experiment C — SMOTENC inside each training fold (valid)
# ---------------------------------------------------------------------------
def experiment_c(X_train, y_train, cat_indices) -> dict:
    print(
        "[leakage_experiment] Experiment C: SMOTENC inside each fold "
        "(leakage-safe, using imblearn Pipeline)"
    )
    import numpy as np
    from catboost import CatBoostClassifier, Pool
    from imblearn.over_sampling import SMOTENC
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics: list[dict] = []

    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr = X_train.iloc[train_idx].reset_index(drop=True)
        X_val = X_train.iloc[val_idx].reset_index(drop=True)
        y_tr = y_train.iloc[train_idx].reset_index(drop=True)
        y_val = y_train.iloc[val_idx].reset_index(drop=True)

        # Apply SMOTENC *only* to training fold data, never to validation
        smote = SMOTENC(
            categorical_features=cat_indices,
            random_state=42,
            k_neighbors=5,
        )
        import pandas as pd
        X_tr_res, y_tr_res = smote.fit_resample(X_tr, y_tr)
        # SMOTENC may return numpy arrays; restore DataFrame with column names
        if not isinstance(X_tr_res, pd.DataFrame):
            X_tr_res = pd.DataFrame(X_tr_res, columns=X_tr.columns)

        model = CatBoostClassifier(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            random_seed=42,
            verbose=0,
            cat_features=cat_indices,
        )
        model.fit(Pool(X_tr_res, label=y_tr_res, cat_features=cat_indices))

        y_proba = model.predict_proba(Pool(X_val, cat_features=cat_indices))[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        fold_metrics.append(_compute_metrics(y_val, y_pred, y_proba))

    metric_keys = [
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc", "specificity", "balanced_accuracy", "mcc",
    ]
    summary: dict = {}
    for k in metric_keys:
        vals = [m[k] for m in fold_metrics]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    s = summary
    print(
        f"  ROC-AUC={s['roc_auc']['mean']:.4f}±{s['roc_auc']['std']:.4f} | "
        f"PR-AUC={s['pr_auc']['mean']:.4f}±{s['pr_auc']['std']:.4f}"
    )
    return {
        "experiment": "C",
        "description": (
            "CatBoost with SMOTENC applied strictly inside each training fold "
            "(no leakage — validation fold records are never resampled)"
        ),
        "valid": True,
        "fold_results": fold_metrics,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Experiment D — INTENTIONALLY INVALID LEAKAGE DEMONSTRATION
# ---------------------------------------------------------------------------
def experiment_d_INVALID(X_full, y_full, cat_indices) -> dict:
    """
    !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    INTENTIONALLY INVALID LEAKAGE DEMONSTRATION — DO NOT USE FOR MODEL
    SELECTION OR DEPLOYMENT.

    This experiment applies SMOTENC to the *full* dataset before splitting
    into train/validation folds. This causes synthetic minority-class
    records derived from validation set originals to appear in training
    folds, inflating recall and PR-AUC relative to Experiment C. It exists
    solely to demonstrate how pre-split resampling causes metric inflation.
    !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    """
    print()
    print("=" * 70)
    print("INTENTIONALLY INVALID LEAKAGE DEMONSTRATION — DO NOT USE FOR")
    print("MODEL SELECTION OR DEPLOYMENT.")
    print("=" * 70)
    print(
        "[leakage_experiment] Experiment D: SMOTENC applied BEFORE split "
        "(INVALID — for leakage quantification only)"
    )

    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier, Pool
    from imblearn.over_sampling import SMOTENC
    from sklearn.model_selection import StratifiedKFold

    # Resample BEFORE CV split — this is the invalid step
    smote = SMOTENC(
        categorical_features=cat_indices,
        random_state=42,
        k_neighbors=5,
    )
    X_res, y_res = smote.fit_resample(X_full, y_full)
    if not isinstance(X_res, pd.DataFrame):
        X_res = pd.DataFrame(X_res, columns=X_full.columns)
    y_res = pd.Series(y_res, name=y_full.name if hasattr(y_full, "name") else "stroke")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics: list[dict] = []

    for train_idx, val_idx in skf.split(X_res, y_res):
        X_tr = X_res.iloc[train_idx].reset_index(drop=True)
        X_val = X_res.iloc[val_idx].reset_index(drop=True)
        y_tr = y_res.iloc[train_idx].reset_index(drop=True)
        y_val = y_res.iloc[val_idx].reset_index(drop=True)

        model = CatBoostClassifier(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            random_seed=42,
            verbose=0,
            cat_features=cat_indices,
        )
        model.fit(Pool(X_tr, label=y_tr, cat_features=cat_indices))

        y_proba = model.predict_proba(Pool(X_val, cat_features=cat_indices))[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        fold_metrics.append(_compute_metrics(y_val, y_pred, y_proba))

    metric_keys = [
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc", "specificity", "balanced_accuracy", "mcc",
    ]
    summary: dict = {}
    for k in metric_keys:
        vals = [m[k] for m in fold_metrics]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    s = summary
    print(
        f"  INVALID ROC-AUC={s['roc_auc']['mean']:.4f}±{s['roc_auc']['std']:.4f} | "
        f"PR-AUC={s['pr_auc']['mean']:.4f}±{s['pr_auc']['std']:.4f}"
    )
    print()
    print("=" * 70)
    print("REMINDER: Experiment D results are INFLATED due to leakage.")
    print("NEVER use these for model selection or deployment.")
    print("=" * 70)
    print()

    return {
        "experiment": "D",
        "description": (
            "INTENTIONALLY INVALID LEAKAGE DEMONSTRATION — "
            "SMOTENC applied to full dataset BEFORE train/validation split. "
            "DO NOT USE FOR MODEL SELECTION OR DEPLOYMENT. "
            "Exists only to quantify metric inflation from pre-split resampling."
        ),
        "valid": False,
        "leakage_warning": (
            "INTENTIONALLY INVALID LEAKAGE DEMONSTRATION — "
            "DO NOT USE FOR MODEL SELECTION"
        ),
        "fold_results": fold_metrics,
        "summary": summary,
    }


def main() -> None:
    _check_dataset()
    _check_processed()

    import pandas as pd
    from training.data_preprocessing import CAT_FEATURE_INDICES

    X_train = pd.read_csv(_PROCESSED_DIR / "X_train.csv")
    y_train = pd.read_csv(_PROCESSED_DIR / "y_train.csv").squeeze("columns")

    # Experiment D operates on the full (pre-split) training data only.
    # We do NOT use the test set even for the invalid experiment.
    X_full_train = X_train.copy()
    y_full_train = y_train.copy()

    results = []
    results.append(experiment_a(X_train, y_train, CAT_FEATURE_INDICES))
    results.append(experiment_b(X_train, y_train, CAT_FEATURE_INDICES))
    results.append(experiment_c(X_train, y_train, CAT_FEATURE_INDICES))
    results.append(experiment_d_INVALID(X_full_train, y_full_train, CAT_FEATURE_INDICES))

    _ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _ARTIFACTS_DIR / "leakage_results.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"[leakage_experiment] Results saved to {out_path}")


if __name__ == "__main__":
    main()
