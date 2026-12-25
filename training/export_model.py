"""
export_model.py
===============
Assembles model artifacts into a versioned metadata package and writes
models/model_metadata.json and models/feature_schema.json.

This script reads from whatever artifacts already exist (threshold.json,
calibration.pkl, lime_background.csv) and updates the metadata accordingly.

IMPORTANT: This script NEVER overwrites models/strokeguard_catboost.cbm.
If a newly trained model exists at models/strokeguard_catboost_v2.cbm it
is noted in metadata but the original production model is left intact.

Outputs
-------
  models/model_metadata.json
  models/feature_schema.json

Usage
-----
    python -m training.export_model
"""

from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parent.parent
_MODELS_DIR = _PROJECT_ROOT / "models"


def _get_package_version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def build_metadata() -> dict:
    from training.data_preprocessing import (
        CAT_FEATURE_INDICES,
        CAT_FEATURE_NAMES,
        FEATURE_ORDER,
    )

    # --- Threshold ---
    threshold_path = _MODELS_DIR / "threshold.json"
    if threshold_path.is_file():
        with open(threshold_path) as fh:
            threshold_data = json.load(fh)
        threshold_value = threshold_data.get("threshold", 0.5)
        threshold_method = threshold_data.get("method", "default")
    else:
        threshold_value = 0.5
        threshold_method = "default"

    # --- Calibration ---
    cal_pkl = _MODELS_DIR / "calibration.pkl"
    cal_results_path = _PROJECT_ROOT / "training" / "artifacts" / "calibration_curve.png"
    if cal_pkl.is_file():
        # Try to read the method from a companion JSON if available
        cal_meta_path = _MODELS_DIR / "calibration_meta.json"
        if cal_meta_path.is_file():
            with open(cal_meta_path) as fh:
                cal_method = json.load(fh).get("method", "sigmoid")
        else:
            cal_method = "sigmoid"  # default written by calibration.py
    else:
        cal_method = "none"

    # --- v2 model check ---
    v2_model = _MODELS_DIR / "strokeguard_catboost_v2.cbm"
    v2_note = (
        f"A retrained model exists at {v2_model}. "
        "Update the deployment path to use it."
        if v2_model.is_file()
        else None
    )

    # --- Package versions ---
    packages = [
        "catboost", "scikit-learn", "pandas", "numpy", "shap",
        "lime", "xgboost", "optuna", "imbalanced-learn",
        "fastapi", "uvicorn",
    ]
    pkg_versions = {p: _get_package_version(p) for p in packages}

    metadata = {
        "version": "1.0.0",
        "feature_order": list(FEATURE_ORDER),
        "cat_features": list(CAT_FEATURE_NAMES),
        "cat_feature_indices": list(CAT_FEATURE_INDICES),
        "training_dataset": "healthcare-dataset-stroke-data.csv",
        "training_note": "Initial model trained externally in Google Colab",
        "random_seed": 42,
        "calibration_method": cal_method,
        "threshold": threshold_value,
        "threshold_method": threshold_method,
        "package_versions": pkg_versions,
    }
    if v2_note:
        metadata["v2_note"] = v2_note

    return metadata


def build_feature_schema() -> dict:
    from training.data_preprocessing import (
        CAT_FEATURE_INDICES,
        CAT_FEATURE_NAMES,
        FEATURE_ORDER,
        NUMERIC_BOUNDS,
    )

    allowed_values = {
        "gender": ["Female", "Male"],
        "ever_married": ["No", "Yes"],
        "work_type": ["Children", "Govt_job", "Never_worked", "Private", "Self-employed"],
        "Residence_type": ["Rural", "Urban"],
        "smoking_status": ["Unknown", "formerly smoked", "never smoked", "smokes"],
    }

    numeric_bounds = {
        k: list(v) for k, v in NUMERIC_BOUNDS.items()
    }

    return {
        "feature_order": list(FEATURE_ORDER),
        "cat_features": list(CAT_FEATURE_NAMES),
        "cat_feature_indices": list(CAT_FEATURE_INDICES),
        "allowed_values": allowed_values,
        "numeric_bounds": numeric_bounds,
    }


def main() -> None:
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = build_metadata()
    meta_path = _MODELS_DIR / "model_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    print(f"[export_model] model_metadata.json written to {meta_path}")

    schema = build_feature_schema()
    schema_path = _MODELS_DIR / "feature_schema.json"
    with open(schema_path, "w", encoding="utf-8") as fh:
        json.dump(schema, fh, indent=2)
    print(f"[export_model] feature_schema.json written to {schema_path}")

    # Confirm the original model is still intact
    cbm_path = _MODELS_DIR / "strokeguard_catboost.cbm"
    if cbm_path.is_file():
        print(f"[export_model] Original model intact: {cbm_path}")
    else:
        print(f"[export_model] WARNING: {cbm_path} not found.")

    print("[export_model] Done.")


if __name__ == "__main__":
    main()
