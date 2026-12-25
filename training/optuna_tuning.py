"""
optuna_tuning.py
================
Optimises CatBoost hyperparameters using Optuna, targeting
average_precision_score (PR-AUC) evaluated on 5-fold StratifiedKFold
applied to the training split only.  Test labels are never touched.

Outputs
-------
  training/artifacts/best_params.json
  training/artifacts/trial_history.csv
  training/artifacts/optimization_log.txt

Usage
-----
    python -m training.optuna_tuning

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
            "\n[optuna_tuning] Dataset missing.\n"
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
            "\n[optuna_tuning] Processed data not found.\n"
            "Run  python -m training.data_preprocessing  first.\n"
        )
        sys.exit(0)


def run_tuning(n_trials: int = 100) -> dict:
    import numpy as np
    import optuna
    import pandas as pd
    from catboost import CatBoostClassifier, Pool
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold

    from training.data_preprocessing import CAT_FEATURE_INDICES

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    X_train = pd.read_csv(_PROCESSED_DIR / "X_train.csv")
    y_train = pd.read_csv(_PROCESSED_DIR / "y_train.csv").squeeze("columns")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "iterations": trial.suggest_int("iterations", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.3, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "random_strength": trial.suggest_float("random_strength", 0.0, 10.0),
            "border_count": trial.suggest_int("border_count", 32, 255),
            "random_seed": 42,
            "verbose": 0,
            "cat_features": CAT_FEATURE_INDICES,
        }

        pr_auc_scores: list[float] = []

        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr = X_train.iloc[train_idx].reset_index(drop=True)
            X_val = X_train.iloc[val_idx].reset_index(drop=True)
            y_tr = y_train.iloc[train_idx].reset_index(drop=True)
            y_val = y_train.iloc[val_idx].reset_index(drop=True)

            model = CatBoostClassifier(**params)
            model.fit(Pool(X_tr, label=y_tr, cat_features=CAT_FEATURE_INDICES))
            y_proba = model.predict_proba(Pool(X_val, cat_features=CAT_FEATURE_INDICES))[:, 1]
            pr_auc_scores.append(average_precision_score(y_val, y_proba))

        return float(np.mean(pr_auc_scores))

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    _ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = _ARTIFACTS_DIR / "optimization_log.txt"

    with open(log_path, "w", encoding="utf-8") as log_fh:
        log_fh.write("Optuna CatBoost Hyperparameter Optimization Log\n")
        log_fh.write("=" * 60 + "\n")
        log_fh.write(f"Objective: maximize average_precision_score (PR-AUC)\n")
        log_fh.write(f"CV: 5-fold StratifiedKFold (training split only)\n")
        log_fh.write(f"Trials: {n_trials}\n")
        log_fh.write(f"Sampler seed: 42\n\n")

    class LoggingCallback:
        def __call__(self, study: optuna.Study, trial: optuna.Trial) -> None:
            if trial.number % 10 == 0:
                print(
                    f"[optuna_tuning] Trial {trial.number:3d} | "
                    f"PR-AUC={trial.value:.4f} | "
                    f"Best so far: {study.best_value:.4f}"
                )
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(
                    f"Trial {trial.number:3d}: value={trial.value:.6f} "
                    f"params={trial.params}\n"
                )

    study.optimize(objective, n_trials=n_trials, callbacks=[LoggingCallback()])

    best = {
        "best_params": study.best_params,
        "best_value": float(study.best_value),
        "optimization_objective": "average_precision_score (PR-AUC)",
        "n_trials": n_trials,
        "random_seed": 42,
        "cv_strategy": "5-fold StratifiedKFold on training split only",
        "note": "Test labels were never passed to Optuna.",
    }

    # Save best params
    best_path = _ARTIFACTS_DIR / "best_params.json"
    with open(best_path, "w", encoding="utf-8") as fh:
        json.dump(best, fh, indent=2)

    # Save trial history CSV
    import csv
    trial_path = _ARTIFACTS_DIR / "trial_history.csv"
    with open(trial_path, "w", newline="", encoding="utf-8") as fh:
        trials = study.trials
        if trials:
            param_keys = sorted(trials[0].params.keys())
            writer = csv.writer(fh)
            writer.writerow(["trial_number", "value"] + param_keys)
            for t in trials:
                writer.writerow(
                    [t.number, t.value] + [t.params.get(k) for k in param_keys]
                )

    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"\nBest trial: {study.best_trial.number}\n")
        fh.write(f"Best PR-AUC: {study.best_value:.6f}\n")
        fh.write(f"Best params: {study.best_params}\n")

    print(
        f"\n[optuna_tuning] Best PR-AUC: {study.best_value:.4f}\n"
        f"[optuna_tuning] Best params: {study.best_params}\n"
        f"[optuna_tuning] Artifacts saved to {_ARTIFACTS_DIR}"
    )

    return best


def main() -> None:
    _check_dataset()
    _check_processed()
    run_tuning(n_trials=100)


if __name__ == "__main__":
    main()
