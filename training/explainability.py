"""
explainability.py
=================
Generates SHAP-based global feature importance and explanation plots, and
creates a representative 200-row background sample from actual training data
for use by LIME in the production API.

Outputs
-------
  training/artifacts/shap_global_importance.png
  training/artifacts/shap_summary.png
  training/artifacts/shap_dependence_<feature>.png  (top-3 features)
  models/lime_background.csv

Usage
-----
    python -m training.explainability

Prerequisites
-------------
Run  python -m training.data_preprocessing  first.
The CatBoost model  models/strokeguard_catboost.cbm  must exist.
"""

from __future__ import annotations

import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parent.parent

_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
_ARTIFACTS_DIR = _PROJECT_ROOT / "training" / "artifacts"
_MODELS_DIR = _PROJECT_ROOT / "models"
_MODEL_PATH = _MODELS_DIR / "strokeguard_catboost.cbm"


def _check_dataset() -> None:
    _csv = _PROJECT_ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
    if not _csv.is_file():
        print(
            "\n[explainability] Dataset missing.\n"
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
            "\n[explainability] Processed data not found.\n"
            "Run  python -m training.data_preprocessing  first.\n"
        )
        sys.exit(0)


def _check_model() -> None:
    if not _MODEL_PATH.is_file():
        print(
            f"\n[explainability] Model file not found at {_MODEL_PATH}.\n"
            "Ensure  models/strokeguard_catboost.cbm  exists.\n"
        )
        sys.exit(0)


def run_explainability() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import shap
    from catboost import CatBoostClassifier

    from training.data_preprocessing import CAT_FEATURE_INDICES, FEATURE_ORDER

    _ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X_train = pd.read_csv(_PROCESSED_DIR / "X_train.csv")
    y_train = pd.read_csv(_PROCESSED_DIR / "y_train.csv").squeeze("columns")

    # Load the production model
    model = CatBoostClassifier()
    model.load_model(str(_MODEL_PATH))
    print(f"[explainability] Model loaded from {_MODEL_PATH}")

    # --- SHAP values ---
    print("[explainability] Computing SHAP values (this may take a moment) ...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_train)

    # For binary classification shap may return shape (n, features, 2) or (n, features)
    # Normalise to 2D (n_samples, n_features)
    sv = shap_values.values
    if sv.ndim == 3:
        sv = sv[:, :, 1]  # positive class
    mean_abs_shap = np.abs(sv).mean(axis=0)
    feature_names = list(FEATURE_ORDER)

    # --- Global feature importance bar chart ---
    sorted_idx = np.argsort(mean_abs_shap)[::-1]
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_importance = mean_abs_shap[sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(sorted_features[::-1], sorted_importance[::-1], color="#2196F3")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Global Feature Importance (SHAP)")
    plt.tight_layout()
    bar_path = _ARTIFACTS_DIR / "shap_global_importance.png"
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[explainability] Global importance saved to {bar_path}")

    # --- SHAP beeswarm summary plot ---
    fig, ax = plt.subplots(figsize=(10, 7))
    # Reconstruct an Explanation with normalised values for beeswarm
    shap_exp = shap.Explanation(
        values=sv,
        base_values=explainer.expected_value if not hasattr(explainer.expected_value, "__len__") else explainer.expected_value[1],
        data=X_train.values,
        feature_names=feature_names,
    )
    shap.plots.beeswarm(shap_exp, max_display=11, show=False)
    summary_path = _ARTIFACTS_DIR / "shap_summary.png"
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[explainability] SHAP summary (beeswarm) saved to {summary_path}")

    # --- Dependence plots for top-3 features ---
    top3_features = [feature_names[i] for i in sorted_idx[:3]]
    print(f"[explainability] Top-3 features: {top3_features}")

    for feat in top3_features:
        feat_idx = feature_names.index(feat)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(
            X_train.iloc[:, feat_idx],
            sv[:, feat_idx],
            alpha=0.3,
            s=10,
            c="#E91E63",
        )
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel(feat)
        ax.set_ylabel("SHAP value")
        ax.set_title(f"SHAP Dependence Plot — {feat}")
        plt.tight_layout()
        safe_name = feat.replace("/", "_").replace(" ", "_")
        dep_path = _ARTIFACTS_DIR / f"shap_dependence_{safe_name}.png"
        plt.savefig(dep_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[explainability] Dependence plot for '{feat}' saved to {dep_path}")

    # --- LIME background sample ---
    # Stratified 200-row sample from actual training data (seed 42)
    n_background = min(200, len(X_train))
    pos_mask = y_train == 1
    neg_mask = y_train == 0
    n_pos = int(n_background * pos_mask.sum() / len(y_train))
    n_neg = n_background - n_pos

    rng = np.random.RandomState(42)
    pos_idx = rng.choice(X_train.index[pos_mask], size=min(n_pos, pos_mask.sum()), replace=False)
    neg_idx = rng.choice(X_train.index[neg_mask], size=min(n_neg, neg_mask.sum()), replace=False)
    all_idx = np.concatenate([pos_idx, neg_idx])
    rng.shuffle(all_idx)

    background_df = X_train.loc[all_idx, feature_names].reset_index(drop=True)
    lime_bg_path = _MODELS_DIR / "lime_background.csv"
    background_df.to_csv(lime_bg_path, index=False)
    print(
        f"[explainability] LIME background sample ({len(background_df)} rows) "
        f"saved to {lime_bg_path}"
    )

    print("[explainability] Done.")


def main() -> None:
    _check_dataset()
    _check_processed()
    _check_model()
    run_explainability()


if __name__ == "__main__":
    main()
