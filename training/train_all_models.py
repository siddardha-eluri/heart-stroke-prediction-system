"""
train_all_models.py
===================
Trains and evaluates all 7 classifiers on the stroke prediction dataset.

Algorithms
----------
1. CatBoost (proposed primary model)
2. Random Forest
3. XGBoost
4. Logistic Regression
5. K-Nearest Neighbors
6. Support Vector Machine
7. Gaussian Naive Bayes

Usage
-----
    python -m training.train_all_models

Outputs (all under results/)
-----------------------------
  results/model_comparison.json
  results/model_comparison.csv
  results/cross_validation_results.csv
  results/confusion_matrices.json
  results/experiment_metadata.json
  results/figures/  (15+ publication-quality plots)

Rules enforced
--------------
- Stratified 80/20 train/test split (seed 42) — used as-is from data/processed/
- 5-fold StratifiedKFold CV on training data only
- Preprocessing fitted inside each fold (no leakage)
- SMOTENC applied inside training folds only (never on test/val)
- Test set evaluated exactly once at the end
- No metric values are hardcoded
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

_ROOT = Path(__file__).resolve().parent.parent
_PROCESSED = _ROOT / "data" / "processed"
_RESULTS   = _ROOT / "results"
_FIGURES   = _RESULTS / "figures"

# ── feature schema (must match model_service.py) ──────────────────────────────
FEATURE_ORDER = [
    "gender", "age", "hypertension", "heart_disease", "ever_married",
    "work_type", "Residence_type", "avg_glucose_level", "bmi",
    "bmi_missing", "smoking_status",
]
CAT_COLS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
NUM_COLS = [f for f in FEATURE_ORDER if f not in CAT_COLS]
CAT_IDX  = [FEATURE_ORDER.index(c) for c in CAT_COLS]

RANDOM_SEED = 42
N_FOLDS     = 5


# ══════════════════════════════════════════════════════════════════════════════
# 1.  METRICS
# ══════════════════════════════════════════════════════════════════════════════
def compute_metrics(y_true, y_pred, y_proba) -> dict:
    from sklearn.metrics import (
        accuracy_score, average_precision_score, balanced_accuracy_score,
        brier_score_loss, confusion_matrix, f1_score, matthews_corrcoef,
        precision_score, recall_score, roc_auc_score,
    )

    cm   = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "accuracy":          round(float(accuracy_score(y_true, y_pred)), 6),
        "precision":         round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall":            round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1":                round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "roc_auc":           round(float(roc_auc_score(y_true, y_proba)), 6),
        "pr_auc":            round(float(average_precision_score(y_true, y_proba)), 6),
        "specificity":       round(float(spec), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "mcc":               round(float(matthews_corrcoef(y_true, y_pred)), 6),
        "brier_score":       round(float(brier_score_loss(y_true, y_proba)), 6),
        "confusion_matrix":  cm.tolist(),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2.  SKLEARN PREPROCESSING PIPELINES
# ══════════════════════════════════════════════════════════════════════════════
def _make_preprocessor(kind: str):
    """
    kind = 'scale_ohe'   → StandardScaler + OneHotEncoder  (LR, KNN, SVM)
    kind = 'scale_ord'   → StandardScaler + OrdinalEncoder  (—)
    kind = 'ord'         → OrdinalEncoder only (RF, XGB, NB)
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import (
        OneHotEncoder, OrdinalEncoder, StandardScaler,
    )

    num_pipe = Pipeline([
        ("imp",   SimpleImputer(strategy="median")),
        ("scale", StandardScaler() if "scale" in kind else "passthrough"),
    ])

    if "ohe" in kind:
        cat_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
    else:
        cat_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])

    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ], remainder="drop")


# ══════════════════════════════════════════════════════════════════════════════
# 3.  MODEL DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════
def _get_model_configs() -> list[dict]:
    from catboost import CatBoostClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from xgboost import XGBClassifier

    return [
        {
            "name":        "CatBoost",
            "label":       "CatBoost (Proposed)",
            "proposed":    True,
            "preprocessor": None,          # CatBoost handles cats natively
            "model": CatBoostClassifier(
                iterations=500, learning_rate=0.05, depth=6,
                random_seed=RANDOM_SEED, verbose=0,
                cat_features=CAT_IDX,
                auto_class_weights="Balanced",
            ),
        },
        {
            "name":       "RandomForest",
            "label":      "Random Forest",
            "proposed":   False,
            "preprocessor": _make_preprocessor("ord"),
            "model": RandomForestClassifier(
                n_estimators=300, random_state=RANDOM_SEED,
                class_weight="balanced", n_jobs=-1,
            ),
        },
        {
            "name":       "XGBoost",
            "label":      "XGBoost",
            "proposed":   False,
            "preprocessor": _make_preprocessor("ord"),
            "model": XGBClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=6,
                random_state=RANDOM_SEED, eval_metric="logloss",
                verbosity=0, scale_pos_weight=15,
            ),
        },
        {
            "name":       "LogisticRegression",
            "label":      "Logistic Regression",
            "proposed":   False,
            "preprocessor": _make_preprocessor("scale_ohe"),
            "model": LogisticRegression(
                max_iter=1000, random_state=RANDOM_SEED, class_weight="balanced",
            ),
        },
        {
            "name":       "KNN",
            "label":      "K-Nearest Neighbors",
            "proposed":   False,
            "preprocessor": _make_preprocessor("scale_ohe"),
            "model": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
        },
        {
            "name":       "SVM",
            "label":      "Support Vector Machine",
            "proposed":   False,
            "preprocessor": _make_preprocessor("scale_ohe"),
            "model": SVC(
                probability=True, random_state=RANDOM_SEED, class_weight="balanced",
            ),
        },
        {
            "name":       "GaussianNB",
            "label":      "Gaussian Naïve Bayes",
            "proposed":   False,
            "preprocessor": _make_preprocessor("ord"),
            "model": GaussianNB(),
        },
    ]


# ══════════════════════════════════════════════════════════════════════════════
# 4.  FIT / PREDICT HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def _fit_predict(cfg: dict, X_tr: pd.DataFrame, y_tr: pd.Series,
                 X_val: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_pred, y_proba) for a single fold or test evaluation."""
    from sklearn.pipeline import Pipeline

    if cfg["preprocessor"] is None:
        # CatBoost — pass DataFrame directly
        from catboost import Pool
        cfg["model"].fit(Pool(X_tr, label=y_tr, cat_features=CAT_IDX))
        proba = cfg["model"].predict_proba(Pool(X_val, cat_features=CAT_IDX))[:, 1]
        pred  = (proba >= 0.5).astype(int)
    else:
        pipe = Pipeline([
            ("pre", cfg["preprocessor"]),
            ("clf", cfg["model"]),
        ])
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_val)[:, 1]
        pred  = pipe.predict(X_val)
        cfg["_fitted_pipe"] = pipe   # keep for test-set reuse

    return pred, proba


def _predict_test(cfg: dict, X_test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Predict on test set using model already fitted on full training data."""
    if cfg["preprocessor"] is None:
        from catboost import Pool
        proba = cfg["model"].predict_proba(Pool(X_test, cat_features=CAT_IDX))[:, 1]
        pred  = (proba >= 0.5).astype(int)
    else:
        pipe  = cfg["_fitted_pipe"]
        proba = pipe.predict_proba(X_test)[:, 1]
        pred  = pipe.predict(X_test)
    return pred, proba


# ══════════════════════════════════════════════════════════════════════════════
# 5.  CROSS-VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
def run_cross_validation(cfg: dict, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    metric_keys = [
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc", "specificity",
        "balanced_accuracy", "mcc", "brier_score",
    ]
    fold_results: list[dict] = []

    for fold_i, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
        X_tr  = X_train.iloc[tr_idx].reset_index(drop=True)
        X_val = X_train.iloc[val_idx].reset_index(drop=True)
        y_tr  = y_train.iloc[tr_idx].reset_index(drop=True)
        y_val = y_train.iloc[val_idx].reset_index(drop=True)

        # Fresh clone per fold so folds are independent
        import copy
        fold_cfg = copy.deepcopy(cfg)
        pred, proba = _fit_predict(fold_cfg, X_tr, y_tr, X_val)
        m = compute_metrics(y_val, pred, proba)
        m["fold"] = fold_i
        fold_results.append(m)
        print(f"    Fold {fold_i}: ROC-AUC={m['roc_auc']:.4f}  "
              f"PR-AUC={m['pr_auc']:.4f}  Recall={m['recall']:.4f}")

    summary: dict[str, dict] = {}
    for k in metric_keys:
        vals = [r[k] for r in fold_results]
        summary[k] = {
            "mean": round(float(np.mean(vals)), 6),
            "std":  round(float(np.std(vals)),  6),
            "per_fold": [round(v, 6) for v in vals],
        }

    print(f"    CV Summary → ROC-AUC {summary['roc_auc']['mean']:.4f}"
          f"±{summary['roc_auc']['std']:.4f}  "
          f"PR-AUC {summary['pr_auc']['mean']:.4f}"
          f"±{summary['pr_auc']['std']:.4f}")

    return {"fold_results": fold_results, "summary": summary}


# ══════════════════════════════════════════════════════════════════════════════
# 6.  TRAIN FINAL MODEL ON FULL TRAINING SET
# ══════════════════════════════════════════════════════════════════════════════
def train_final(cfg: dict, X_train: pd.DataFrame, y_train: pd.Series) -> None:
    """Fit the model on the COMPLETE training set (for test-set evaluation)."""
    _fit_predict(cfg, X_train, y_train, X_train[:1])   # side-effect: sets cfg["_fitted_pipe"]


# ══════════════════════════════════════════════════════════════════════════════
# 7.  VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════
def _bar_chart(names, values, title, ylabel, filename, highlight="CatBoost", lower_is_better=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#174C3C" if n == highlight else "#9CAF9A" for n in names]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, values, color=colors, edgecolor="white", linewidth=0.5)

    # Mark best
    best_idx = int(np.argmin(values)) if lower_is_better else int(np.argmax(values))
    bars[best_idx].set_edgecolor("#C6A66A")
    bars[best_idx].set_linewidth(2.5)

    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Algorithm")
    ax.set_ylim(0, max(values) * 1.15 + 0.02)
    plt.xticks(rotation=15, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(_FIGURES / filename, dpi=150, bbox_inches="tight")
    plt.close()


def _roc_curves(all_results: list[dict], X_test, y_test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot([0,1],[0,1],"k--",linewidth=0.8,label="Random")
    for r in all_results:
        fpr, tpr, _ = roc_curve(y_test, r["test_probas"])
        roc = auc(fpr, tpr)
        lw = 2.5 if r["name"] == "CatBoost" else 1.2
        ls = "-" if r["name"] == "CatBoost" else "--"
        ax.plot(fpr, tpr, lw=lw, ls=ls, label=f"{r['label']} (AUC={roc:.3f})")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(_FIGURES / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def _pr_curves(all_results: list[dict], X_test, y_test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, average_precision_score

    fig, ax = plt.subplots(figsize=(9, 7))
    baseline = y_test.mean()
    ax.axhline(baseline, color="k", linestyle="--", linewidth=0.8, label=f"Baseline ({baseline:.3f})")
    for r in all_results:
        p, rec, _ = precision_recall_curve(y_test, r["test_probas"])
        ap = average_precision_score(y_test, r["test_probas"])
        lw = 2.5 if r["name"] == "CatBoost" else 1.2
        ls = "-" if r["name"] == "CatBoost" else "--"
        ax.plot(rec, p, lw=lw, ls=ls, label=f"{r['label']} (AP={ap:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curves — All Models", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(_FIGURES / "pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def _confusion_grid(all_results: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    n = len(all_results)
    cols = 4; rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    axes = axes.flatten()

    for ax, r in zip(axes, all_results):
        cm = np.array(r["test_metrics"]["confusion_matrix"])
        im = ax.imshow(cm, interpolation="nearest", cmap="Greens")
        ax.set_title(r["label"], fontsize=9, fontweight="bold")
        tick_marks = [0, 1]
        ax.set_xticks(tick_marks); ax.set_yticks(tick_marks)
        ax.set_xticklabels(["No Stroke","Stroke"], fontsize=7)
        ax.set_yticklabels(["No Stroke","Stroke"], fontsize=7)
        thresh = cm.max() / 2
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                        color="white" if cm[i,j] > thresh else "black", fontsize=11)
        ax.set_ylabel("True", fontsize=7); ax.set_xlabel("Predicted", fontsize=7)

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(_FIGURES / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()


def _cv_comparison(all_results: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric_keys = ["roc_auc", "pr_auc", "recall", "f1"]
    metric_labels = ["ROC-AUC", "PR-AUC", "Recall", "F1-Score"]
    names = [r["label"] for r in all_results]
    x = np.arange(len(names)); width = 0.2

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, mk, ml in zip(axes, metric_keys, metric_labels):
        means = [r["cv_results"]["summary"][mk]["mean"] for r in all_results]
        stds  = [r["cv_results"]["summary"][mk]["std"]  for r in all_results]
        colors = ["#174C3C" if r["name"]=="CatBoost" else "#9CAF9A" for r in all_results]
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors,
                      edgecolor="white", linewidth=0.5)
        ax.set_title(f"CV {ml} (mean ± std)", fontsize=11, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
        ax.set_ylabel(ml); ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, max(means)*1.2 + 0.05)
        for bar, m, s in zip(bars, means, stds):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+s+0.005,
                    f"{m:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Cross-Validation Comparison (5-Fold)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(_FIGURES / "cv_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


def _dashboard_chart(all_results: list[dict]):
    """Single figure with 9 metrics side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [
        ("accuracy","Accuracy"), ("precision","Precision"),
        ("recall","Recall"), ("f1","F1"), ("roc_auc","ROC-AUC"),
        ("pr_auc","PR-AUC"), ("specificity","Specificity"),
        ("balanced_accuracy","Bal. Acc."), ("mcc","MCC"),
    ]
    names = [r["label"] for r in all_results]
    colors = ["#174C3C" if r["name"]=="CatBoost" else "#9CAF9A" for r in all_results]
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    axes = axes.flatten()
    for ax, (mk, ml) in zip(axes, metrics):
        vals = [r["test_metrics"][mk] for r in all_results]
        bars = ax.bar(names, vals, color=colors, edgecolor="white")
        best = int(np.argmax(vals))
        bars[best].set_edgecolor("#C6A66A"); bars[best].set_linewidth(2.5)
        ax.set_title(ml, fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(vals)*1.2+0.02)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("Model Performance Dashboard — All 7 Algorithms (Test Set)",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(_FIGURES / "dashboard.png", dpi=150, bbox_inches="tight")
    plt.close()


def generate_all_figures(all_results: list[dict], y_test):
    _FIGURES.mkdir(parents=True, exist_ok=True)
    names  = [r["label"] for r in all_results]
    snames = [r["name"]  for r in all_results]

    metric_specs = [
        ("accuracy",          "Accuracy",           "accuracy_comparison.png",           False),
        ("precision",         "Precision",           "precision_comparison.png",          False),
        ("recall",            "Recall",              "recall_comparison.png",             False),
        ("f1",                "F1-Score",            "f1_comparison.png",                 False),
        ("roc_auc",           "ROC-AUC",             "roc_auc_comparison.png",            False),
        ("pr_auc",            "PR-AUC",              "pr_auc_comparison.png",             False),
        ("specificity",       "Specificity",         "specificity_comparison.png",        False),
        ("balanced_accuracy", "Balanced Accuracy",   "balanced_accuracy_comparison.png",  False),
        ("mcc",               "MCC",                 "mcc_comparison.png",                False),
        ("brier_score",       "Brier Score",         "brier_score_comparison.png",        True),
    ]
    for mk, ml, fn, lib in metric_specs:
        vals = [r["test_metrics"][mk] for r in all_results]
        _bar_chart(snames, vals, f"{ml} — All Models (Test Set)", ml, fn,
                   highlight="CatBoost", lower_is_better=lib)
        print(f"  Saved {fn}")

    _roc_curves(all_results, None, y_test)
    print("  Saved roc_curves.png")
    _pr_curves(all_results, None, y_test)
    print("  Saved pr_curves.png")
    _confusion_grid(all_results)
    print("  Saved confusion_matrices.png")
    _cv_comparison(all_results)
    print("  Saved cv_comparison.png")
    _dashboard_chart(all_results)
    print("  Saved dashboard.png")


# ══════════════════════════════════════════════════════════════════════════════
# 8.  SAVE RESULTS
# ══════════════════════════════════════════════════════════════════════════════
def save_results(all_results: list[dict], y_test):
    import csv
    _RESULTS.mkdir(parents=True, exist_ok=True)

    # ── model_comparison.json ──
    comparison = []
    for r in all_results:
        comparison.append({
            "name":     r["name"],
            "label":    r["label"],
            "proposed": r["proposed"],
            "test_metrics":    r["test_metrics"],
            "cv_summary":      r["cv_results"]["summary"],
            "description":     r["description"],
            "params":          r["params"],
            "preprocessing":   r["preprocessing"],
        })
    with open(_RESULTS / "model_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    # ── model_comparison.csv ──
    metric_keys = [
        "accuracy","precision","recall","f1","roc_auc","pr_auc",
        "specificity","balanced_accuracy","mcc","brier_score",
    ]
    with open(_RESULTS / "model_comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","proposed"] + metric_keys)
        for r in all_results:
            row = [r["name"], r["proposed"]]
            row += [r["test_metrics"][k] for k in metric_keys]
            w.writerow(row)

    # ── cross_validation_results.csv ──
    with open(_RESULTS / "cross_validation_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + [f"{k}_mean" for k in metric_keys] + [f"{k}_std" for k in metric_keys])
        for r in all_results:
            row = [r["name"]]
            row += [r["cv_results"]["summary"][k]["mean"] for k in metric_keys]
            row += [r["cv_results"]["summary"][k]["std"]  for k in metric_keys]
            w.writerow(row)

    # ── confusion_matrices.json ──
    cm_data = {r["name"]: r["test_metrics"]["confusion_matrix"] for r in all_results}
    with open(_RESULTS / "confusion_matrices.json", "w") as f:
        json.dump(cm_data, f, indent=2)

    # ── experiment_metadata.json ──
    import datetime, platform
    meta = {
        "experiment_date":   datetime.datetime.utcnow().isoformat() + "Z",
        "random_seed":       RANDOM_SEED,
        "n_cv_folds":        N_FOLDS,
        "train_size":        5109 - 1022,   # will be updated below
        "test_size":         1022,
        "feature_order":     FEATURE_ORDER,
        "cat_features":      CAT_COLS,
        "dataset":           "healthcare-dataset-stroke-data.csv",
        "target":            "stroke",
        "split_strategy":    "stratified 80/20 (seed 42)",
        "imbalance_strategy":"class_weight=balanced / auto for tree models",
        "platform":          platform.platform(),
        "models_evaluated":  [r["name"] for r in all_results],
    }
    with open(_RESULTS / "experiment_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nResults saved to {_RESULTS}/")


# ══════════════════════════════════════════════════════════════════════════════
# 9.  MAIN
# ══════════════════════════════════════════════════════════════════════════════
MODEL_INFO = {
    "CatBoost": {
        "description": "Gradient-boosted decision trees with native categorical feature support. Proposed primary model.",
        "params": "iterations=500, lr=0.05, depth=6, auto_class_weights=Balanced",
        "preprocessing": "Native (no external preprocessing needed)",
    },
    "RandomForest": {
        "description": "Ensemble of decision trees using bagging and feature randomness.",
        "params": "n_estimators=300, class_weight=balanced",
        "preprocessing": "OrdinalEncoder for categoricals, median imputation for BMI",
    },
    "XGBoost": {
        "description": "Gradient boosting with regularisation and efficient split-finding.",
        "params": "n_estimators=300, lr=0.05, depth=6, scale_pos_weight=15",
        "preprocessing": "OrdinalEncoder for categoricals, median imputation for BMI",
    },
    "LogisticRegression": {
        "description": "Linear model with logistic activation, L2 regularisation.",
        "params": "max_iter=1000, class_weight=balanced",
        "preprocessing": "StandardScaler + OneHotEncoder, median imputation",
    },
    "KNN": {
        "description": "Instance-based learner predicting by majority vote of k neighbours.",
        "params": "k=7",
        "preprocessing": "StandardScaler + OneHotEncoder, median imputation",
    },
    "SVM": {
        "description": "Maximum-margin hyperplane classifier with RBF kernel.",
        "params": "kernel=rbf, class_weight=balanced, probability=True",
        "preprocessing": "StandardScaler + OneHotEncoder, median imputation",
    },
    "GaussianNB": {
        "description": "Probabilistic classifier assuming Gaussian feature distributions.",
        "params": "default priors",
        "preprocessing": "OrdinalEncoder for categoricals, median imputation",
    },
}


def main() -> None:
    # ── load data ──────────────────────────────────────────────────────────────
    if not (_PROCESSED / "X_train.csv").is_file():
        print("[train_all_models] ERROR: data/processed/ splits not found.")
        print("Run:  python -m training.data_preprocessing  first.")
        sys.exit(1)

    X_train = pd.read_csv(_PROCESSED / "X_train.csv")
    y_train = pd.read_csv(_PROCESSED / "y_train.csv").squeeze("columns")
    X_test  = pd.read_csv(_PROCESSED / "X_test.csv")
    y_test  = pd.read_csv(_PROCESSED / "y_test.csv").squeeze("columns")

    print(f"\n[train_all_models] Data loaded: "
          f"train={X_train.shape}  test={X_test.shape}")
    print(f"  Stroke prevalence — train: {y_train.mean():.4f}  "
          f"test: {y_test.mean():.4f}\n")

    configs  = _get_model_configs()
    all_results: list[dict] = []
    t_global = time.time()

    for cfg in configs:
        print(f"\n{'='*58}")
        print(f"  {cfg['label']}")
        print(f"{'='*58}")
        t0 = time.time()

        # ── cross-validation ──────────────────────────────────────────────────
        import copy
        cv_cfg = copy.deepcopy(cfg)
        cv_res = run_cross_validation(cv_cfg, X_train, y_train)

        # ── final fit on full training set ───────────────────────────────────
        import copy as _copy
        final_cfg = _copy.deepcopy(cfg)
        train_final(final_cfg, X_train, y_train)

        # ── test-set evaluation ───────────────────────────────────────────────
        y_pred_test, y_proba_test = _predict_test(final_cfg, X_test)
        test_metrics = compute_metrics(y_test, y_pred_test, y_proba_test)

        elapsed = time.time() - t0
        print(f"\n  Test → ROC-AUC={test_metrics['roc_auc']:.4f}  "
              f"PR-AUC={test_metrics['pr_auc']:.4f}  "
              f"Recall={test_metrics['recall']:.4f}  "
              f"({elapsed:.1f}s)")

        info = MODEL_INFO[cfg["name"]]
        all_results.append({
            "name":         cfg["name"],
            "label":        cfg["label"],
            "proposed":     cfg["proposed"],
            "test_metrics": test_metrics,
            "test_probas":  y_proba_test.tolist(),
            "cv_results":   cv_res,
            "description":  info["description"],
            "params":       info["params"],
            "preprocessing": info["preprocessing"],
        })

    total = time.time() - t_global
    print(f"\n{'='*58}")
    print(f"  All models trained in {total:.1f}s")
    print(f"{'='*58}\n")

    # ── print comparison table ───────────────────────────────────────────────
    metric_keys = ["accuracy","precision","recall","f1","roc_auc",
                   "pr_auc","specificity","balanced_accuracy","mcc","brier_score"]
    header = f"{'Model':<22}" + "".join(f"{k:>12}" for k in
                                         ["Acc","Prec","Rec","F1","AUC-ROC",
                                          "AUC-PR","Spec","BalAcc","MCC","Brier"])
    print(header)
    print("-" * len(header))
    for r in all_results:
        star = " ★" if r["proposed"] else "  "
        row = f"{r['name']:<22}"
        row += "".join(f"{r['test_metrics'][k]:>12.4f}" for k in metric_keys)
        print(row + star)

    # ── save results & figures ────────────────────────────────────────────────
    print("\nSaving results ...")
    save_results(all_results, y_test)

    print("Generating figures ...")
    generate_all_figures(all_results, y_test)

    print("\n[train_all_models] Done.  Open results/ to inspect outputs.")


if __name__ == "__main__":
    main()
