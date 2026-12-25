"""
train_benchmarks.py
===================
Benchmarks seven classifiers using 5-fold StratifiedKFold cross-validation
on the training split and reports nine evaluation metrics with CV mean ± std.

Classifiers
-----------
1. CatBoost
2. Logistic Regression  (StandardScaler + OneHotEncoder)
3. Random Forest        (OrdinalEncoder for cats)
4. XGBoost              (OrdinalEncoder for cats)
5. KNN                  (StandardScaler + OrdinalEncoder)
6. SVM                  (StandardScaler + OrdinalEncoder)
7. Gaussian Naive Bayes (OrdinalEncoder for cats)

Results saved to:
  training/artifacts/benchmark_results.json
  training/artifacts/benchmark_results.csv

Usage
-----
    python -m training.train_benchmarks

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
_ARTIFACTS_DIR = _PROJECT_ROOT / "training" / "artifacts"


def _check_dataset() -> None:
    _csv = _PROJECT_ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
    if not _csv.is_file():
        print(
            "\n[train_benchmarks] Dataset missing.\n"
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
            "\n[train_benchmarks] Processed data not found.\n"
            "Run  python -m training.data_preprocessing  first.\n"
        )
        sys.exit(0)


def _compute_metrics(y_true, y_pred, y_proba) -> dict:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score,
        confusion_matrix, balanced_accuracy_score, matthews_corrcoef,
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


def _build_pipelines(cat_cols: list[str], num_cols: list[str]):
    """Return a dict of {name: sklearn Pipeline}."""
    from catboost import CatBoostClassifier
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import (
        OneHotEncoder, OrdinalEncoder, StandardScaler,
    )
    from sklearn.svm import SVC
    from xgboost import XGBClassifier

    # CatBoost does its own categorical handling — wrap in a minimal Pipeline.
    # We pass cat_feature names as a param; CatBoost Pipeline accepts string names.
    catboost_pipe = Pipeline([
        (
            "clf",
            CatBoostClassifier(
                iterations=300,
                learning_rate=0.05,
                depth=6,
                random_seed=42,
                verbose=0,
                cat_features=cat_cols,
            ),
        )
    ])

    # Preprocessor for OHE-based models (Logistic Regression)
    ohe_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )

    # Preprocessor for ordinal models
    ord_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ],
        remainder="drop",
    )

    # Preprocessor for ordinal models without scaling (tree-based)
    ord_noscale_preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ],
        remainder="drop",
    )

    pipelines = {
        "CatBoost": catboost_pipe,
        "LogisticRegression": Pipeline([
            ("pre", ohe_preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")),
        ]),
        "RandomForest": Pipeline([
            ("pre", ord_noscale_preprocessor),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")),
        ]),
        "XGBoost": Pipeline([
            ("pre", ord_noscale_preprocessor),
            ("clf", XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                random_state=42,
                eval_metric="logloss",
                verbosity=0,
                scale_pos_weight=10,  # handles imbalance
            )),
        ]),
        "KNN": Pipeline([
            ("pre", ord_preprocessor),
            ("clf", KNeighborsClassifier(n_neighbors=7)),
        ]),
        "SVM": Pipeline([
            ("pre", ord_preprocessor),
            ("clf", SVC(probability=True, random_state=42, class_weight="balanced")),
        ]),
        "GaussianNB": Pipeline([
            ("pre", ord_noscale_preprocessor),
            ("clf", GaussianNB()),
        ]),
    }
    return pipelines


def run_benchmarks() -> list[dict]:
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold

    from training.data_preprocessing import CAT_FEATURE_NAMES, FEATURE_ORDER

    X_train = pd.read_csv(_PROCESSED_DIR / "X_train.csv")
    y_train = pd.read_csv(_PROCESSED_DIR / "y_train.csv").squeeze("columns")

    num_cols = [f for f in FEATURE_ORDER if f not in CAT_FEATURE_NAMES]
    cat_cols = list(CAT_FEATURE_NAMES)

    pipelines = _build_pipelines(cat_cols, num_cols)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    metric_keys = [
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc", "specificity", "balanced_accuracy", "mcc",
    ]

    all_results: list[dict] = []

    for name, pipe in pipelines.items():
        print(f"\n[train_benchmarks] === {name} ===")
        fold_metrics: list[dict] = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
            X_tr = X_train.iloc[train_idx].reset_index(drop=True)
            X_val = X_train.iloc[val_idx].reset_index(drop=True)
            y_tr = y_train.iloc[train_idx].reset_index(drop=True)
            y_val = y_train.iloc[val_idx].reset_index(drop=True)

            pipe.fit(X_tr, y_tr)

            if hasattr(pipe, "predict_proba"):
                y_proba = pipe.predict_proba(X_val)[:, 1]
            else:
                y_proba = pipe.decision_function(X_val)
            y_pred = pipe.predict(X_val)

            m = _compute_metrics(y_val, y_pred, y_proba)
            m["fold"] = fold_idx
            fold_metrics.append(m)

            print(
                f"  Fold {fold_idx} | ROC-AUC={m['roc_auc']:.4f} | "
                f"PR-AUC={m['pr_auc']:.4f} | Recall={m['recall']:.4f}"
            )

        # Aggregate
        summary: dict[str, dict] = {}
        for k in metric_keys:
            vals = [fm[k] for fm in fold_metrics]
            summary[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "per_fold": vals,
            }

        print(
            f"  Summary | ROC-AUC={summary['roc_auc']['mean']:.4f}±"
            f"{summary['roc_auc']['std']:.4f}"
        )

        all_results.append({
            "model": name,
            "n_folds": 5,
            "random_seed": 42,
            "fold_results": fold_metrics,
            "summary": summary,
        })

    return all_results


def main() -> None:
    _check_dataset()
    _check_processed()

    _ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    results = run_benchmarks()

    # --- JSON ---
    json_path = _ARTIFACTS_DIR / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    # --- CSV (one row per model with mean metrics) ---
    import csv
    metric_keys = [
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc", "specificity", "balanced_accuracy", "mcc",
    ]
    csv_path = _ARTIFACTS_DIR / "benchmark_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        header = ["model"] + [f"{k}_mean" for k in metric_keys] + [f"{k}_std" for k in metric_keys]
        writer.writerow(header)
        for r in results:
            row = [r["model"]]
            row += [r["summary"][k]["mean"] for k in metric_keys]
            row += [r["summary"][k]["std"] for k in metric_keys]
            writer.writerow(row)

    print(f"\n[train_benchmarks] Results saved to:\n  {json_path}\n  {csv_path}")


if __name__ == "__main__":
    main()
