"""
calibration.py
==============
Fits sigmoid and isotonic probability calibrators on out-of-fold training
predictions, computes Brier scores, plots reliability diagrams, and saves
the best calibrator to models/calibration.pkl.

Outputs
-------
  training/artifacts/calibration_curve.png
  models/calibration.pkl

Usage
-----
    python -m training.calibration

Prerequisites
-------------
Run  python -m training.data_preprocessing  first.
"""

from __future__ import annotations

import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parent.parent

_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
_ARTIFACTS_DIR = _PROJECT_ROOT / "training" / "artifacts"
_MODELS_DIR = _PROJECT_ROOT / "models"


def _check_dataset() -> None:
    _csv = _PROJECT_ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
    if not _csv.is_file():
        print(
            "\n[calibration] Dataset missing.\n"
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
            "\n[calibration] Processed data not found.\n"
            "Run  python -m training.data_preprocessing  first.\n"
        )
        sys.exit(0)


def run_calibration() -> dict:
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier, Pool
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    from sklearn.metrics import brier_score_loss
    from sklearn.model_selection import StratifiedKFold

    from training.data_preprocessing import CAT_FEATURE_INDICES

    X_train = pd.read_csv(_PROCESSED_DIR / "X_train.csv")
    y_train = pd.read_csv(_PROCESSED_DIR / "y_train.csv").squeeze("columns")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Collect out-of-fold (OOF) uncalibrated predictions
    oof_proba = np.zeros(len(y_train))
    oof_indices = np.zeros(len(y_train), dtype=int)

    models_per_fold: list = []

    print("[calibration] Generating out-of-fold predictions ...")
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_tr = X_train.iloc[train_idx].reset_index(drop=True)
        X_val = X_train.iloc[val_idx].reset_index(drop=True)
        y_tr = y_train.iloc[train_idx].reset_index(drop=True)

        model = CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            random_seed=42,
            verbose=0,
            cat_features=CAT_FEATURE_INDICES,
        )
        model.fit(Pool(X_tr, label=y_tr, cat_features=CAT_FEATURE_INDICES))
        proba = model.predict_proba(Pool(X_val, cat_features=CAT_FEATURE_INDICES))[:, 1]
        oof_proba[val_idx] = proba
        oof_indices[val_idx] = val_idx
        models_per_fold.append(model)
        print(f"  Fold {fold_idx} done.")

    y_arr = np.array(y_train)

    # Uncalibrated Brier score
    brier_uncal = brier_score_loss(y_arr, oof_proba)
    print(f"[calibration] Uncalibrated Brier score: {brier_uncal:.6f}")

    # Fit a fresh final model on all training data for wrapping
    final_model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        random_seed=42,
        verbose=0,
        cat_features=CAT_FEATURE_INDICES,
    )
    final_model.fit(Pool(X_train, label=y_train, cat_features=CAT_FEATURE_INDICES))

    # Calibrate with sigmoid
    cal_sigmoid = CalibratedClassifierCV(final_model, method="sigmoid", cv="prefit")
    cal_sigmoid.fit(X_train, y_train)
    proba_sigmoid = cal_sigmoid.predict_proba(X_train)[:, 1]
    brier_sigmoid = brier_score_loss(y_arr, proba_sigmoid)
    print(f"[calibration] Sigmoid Brier score: {brier_sigmoid:.6f}")

    # Calibrate with isotonic
    cal_isotonic = CalibratedClassifierCV(final_model, method="isotonic", cv="prefit")
    cal_isotonic.fit(X_train, y_train)
    proba_isotonic = cal_isotonic.predict_proba(X_train)[:, 1]
    brier_isotonic = brier_score_loss(y_arr, proba_isotonic)
    print(f"[calibration] Isotonic Brier score: {brier_isotonic:.6f}")

    # Select the calibrator with the lower Brier score
    if brier_sigmoid <= brier_isotonic:
        best_method = "sigmoid"
        best_calibrator = cal_sigmoid
        best_brier = brier_sigmoid
    else:
        best_method = "isotonic"
        best_calibrator = cal_isotonic
        best_brier = brier_isotonic

    print(
        f"[calibration] Selected calibration method: {best_method} "
        f"(Brier={best_brier:.6f})"
    )

    # --- Reliability diagrams ---
    _ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Calibration Reliability Diagrams", fontsize=14)

    datasets = [
        ("Uncalibrated (OOF)", oof_proba, y_arr),
        ("Sigmoid (Train)", proba_sigmoid, y_arr),
        ("Isotonic (Train)", proba_isotonic, y_arr),
    ]

    for ax, (title, probas, labels) in zip(axes, datasets):
        frac_pos, mean_pred = calibration_curve(labels, probas, n_bins=10)
        ax.plot(mean_pred, frac_pos, "s-", label="Model")
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        ax.set_title(title)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.legend()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    plt.tight_layout()
    cal_plot_path = _ARTIFACTS_DIR / "calibration_curve.png"
    plt.savefig(cal_plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[calibration] Calibration curves saved to {cal_plot_path}")

    # Save best calibrator
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cal_pkl_path = _MODELS_DIR / "calibration.pkl"
    joblib.dump(best_calibrator, cal_pkl_path)
    print(f"[calibration] Calibrator saved to {cal_pkl_path}")

    return {
        "brier_uncalibrated": brier_uncal,
        "brier_sigmoid": brier_sigmoid,
        "brier_isotonic": brier_isotonic,
        "selected_method": best_method,
        "selected_brier": best_brier,
    }


def main() -> None:
    _check_dataset()
    _check_processed()
    result = run_calibration()
    print(f"[calibration] Done. Selected method: {result['selected_method']}")


if __name__ == "__main__":
    main()
