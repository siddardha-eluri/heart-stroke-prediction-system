# Implementation Plan — StrokeGuard Phases 2–9

> **Ground truth**: All file paths, feature names, API contracts, and
> existing code are verified against the actual source files read during
> planning. No assumptions were fabricated.

---

## Phase 2 — Backend Repairs

- [ ] 1. Fix `DEFAULT_MODEL_PATH` import in `main.py` (B1).
      `health()` references `DEFAULT_MODEL_PATH` in its `else` branch but the
      name is never imported from `model_service`. Add `DEFAULT_MODEL_PATH` to
      the import line `from .model_service import ModelService, ModelNotReady`.
      Files: `backend/app/main.py`
      Verify: `python -c "from backend.app.main import app; print('Import OK')"` exits 0.

- [ ] 2. Replace synthetic LIME background with `lime_background.csv` loader (B2).
      Remove the 120-record `np.random` block inside `_startup()` in `main.py`.
      Replace with: attempt to load `models/lime_background.csv` as a
      `pd.DataFrame`; if the file does not exist, set `background_df = None`.
      Pass the result (real data or None) to `ExplanationService`.
      Files: `backend/app/main.py`
      Verify: server starts without error; `lime_explain` returns
      `available=False` gracefully when the CSV is absent.

- [ ] 3. Remove duplicate `ModelNotReady` and `SCHEMA_TO_FEATURE` definitions (B3).
      In `model_service.py` both names are defined twice — once before and
      once inside the class definition area (lines ~56–74 and ~76–84 based on
      reading the file). Delete the first duplicate block; keep the second.
      Files: `backend/app/model_service.py`
      Verify: `python -c "from backend.app.model_service import ModelService, DEFAULT_MODEL_PATH; print('OK')"` exits 0.

- [ ] 4. Fix `start_server.bat` to use relative path and `.venv` (B4).
      Replace hardcoded `cd /d "C:\Users\akula\..."` with `cd /d "%~dp0"`.
      Replace `python -m uvicorn` with
      `"%~dp0.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`.
      Files: `start_server.bat`
      Verify: opening a fresh terminal and running `start_server.bat` starts
      uvicorn on port 8000 without a path error.

- [ ] 5. Fix hardcoded Render URL in `prediction.html` (B5).
      Replace the inline `<script>window.API_BASE_URL = "https://stroke-prediction-hhku.onrender.com";</script>`
      block at the bottom of `prediction.html` with the dynamic snippet:
      ```html
      <script>
      window.API_BASE_URL = (window.location.hostname === '127.0.0.1' ||
        window.location.hostname === 'localhost')
        ? 'http://127.0.0.1:8000'
        : 'https://stroke-prediction-hhku.onrender.com';
      </script>
      ```
      Files: `frontend/prediction.html`
      Verify: open the page via `127.0.0.1` in a browser and confirm the
      health-check fetch targets `http://127.0.0.1:8000`.

- [ ] 6. Convert `@app.on_event('startup')` to lifespan context manager (B6).
      Replace the deprecated decorator with a `contextlib.asynccontextmanager`
      lifespan function and pass it to `FastAPI(lifespan=lifespan)`.
      Keep all startup logic identical; just change the wrapper.
      Files: `backend/app/main.py`
      Verify: `python -c "from backend.app.main import app; print('Import OK')"` exits 0;
      uvicorn starts cleanly with no deprecation warning.

- [ ] 7. Add `get_feature_schema()` to `ModelService` and expose `GET /api/features`.
      `get_feature_schema()` returns a dict:
      `{"feature_order": FEATURE_ORDER, "cat_features": CAT_FEATURE_NAMES,
        "cat_feature_indices": CAT_FEATURE_INDICES, "numeric_bounds": NUMERIC_BOUNDS,
        "model_path": str(self.model_path)}`.
      Add `GET /api/features` to `main.py` returning that dict (200 or 503 if
      model service is None).
      Files: `backend/app/model_service.py`, `backend/app/main.py`
      Verify: `curl http://127.0.0.1:8000/api/features` returns JSON with
      `feature_order` list of 11 features.

---

## Phase 3 — Training Pipeline

- [ ] 8. Create `data/raw/.gitkeep` and `training/` directory scaffolding.
      Create `data/raw/.gitkeep` (empty sentinel). Create all ten training
      scripts as importable Python modules with `if __name__ == "__main__":`
      guards. Each script opens with a dataset-existence check that prints
      instructions and exits gracefully if `data/raw/healthcare-dataset-stroke-data.csv`
      is missing.
      Files (create):
      - `data/raw/.gitkeep`
      - `training/__init__.py`
      - `training/data_preprocessing.py`
      - `training/train_catboost.py`
      - `training/train_benchmarks.py`
      - `training/optuna_tuning.py`
      - `training/leakage_experiment.py`
      - `training/calibration.py`
      - `training/threshold_optimization.py`
      - `training/explainability.py`
      - `training/external_validation.py`
      - `training/export_model.py`
      Verify: `python -c "import training.data_preprocessing"` exits 0 (no
      import errors, no crash because data is absent).

- [ ] 9. Implement `training/data_preprocessing.py`.
      Load CSV from `data/raw/`, drop `id`, encode `bmi_missing` indicator,
      apply stratified 80/20 split (seed 42), save `data/processed/X_train.csv`,
      `X_test.csv`, `y_train.csv`, `y_test.csv`. Document all categorical
      feature names and allowed values. Never impute BMI to a constant; pass
      NaN to CatBoost natively.
      Files: `training/data_preprocessing.py`
      Verify: when dataset is present, running the script produces four CSVs
      in `data/processed/` with correct shapes (80/20 split).

- [ ] 10. Implement `training/train_catboost.py`.
       Load preprocessed splits. Train CatBoost baseline with 5-fold
       StratifiedKFold on training data only (seed 42). Report CV metrics
       (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Specificity,
       Balanced Accuracy, MCC). Save fold results to
       `training/artifacts/catboost_cv_results.json`.
       Files: `training/train_catboost.py`
       Verify: script runs and writes `catboost_cv_results.json`.

- [ ] 11. Implement `training/train_benchmarks.py`.
       Implement all seven classifiers (CatBoost, Logistic Regression,
       Random Forest, XGBoost, KNN, SVM, Gaussian NB). Each model uses an
       appropriate sklearn `Pipeline` for scaling and encoding.
       Evaluate with the same StratifiedKFold (seed 42) on training data.
       Report all nine metrics plus CV mean ± std. Save results to
       `training/artifacts/benchmark_results.json` and
       `training/artifacts/benchmark_results.csv`.
       Files: `training/train_benchmarks.py`
       Verify: script runs and writes both artifact files.

- [ ] 12. Implement `training/optuna_tuning.py`.
       Optimize CatBoost on average precision (PR-AUC) via
       training-only StratifiedKFold. Never pass test labels.
       Search: `iterations`, `learning_rate`, `depth`, `l2_leaf_reg`,
       `bagging_temperature`, `random_strength`, `border_count`.
       100 trials, seed 42. Save `training/artifacts/best_params.json`,
       `training/artifacts/trial_history.csv`,
       `training/artifacts/optimization_log.txt`.
       Files: `training/optuna_tuning.py`
       Verify: script runs and writes three artifact files.

- [ ] 13. Implement `training/leakage_experiment.py`.
       Experiment A: imbalanced baseline. Experiment B: class weights.
       Experiment C (valid): SMOTENC inside each training fold only.
       Experiment D (invalid/labelled): SMOTENC before train/test split —
       clearly print "INTENTIONALLY INVALID LEAKAGE DEMONSTRATION" and exclude
       from model selection. Save `training/artifacts/leakage_results.json`.
       Files: `training/leakage_experiment.py`
       Verify: script runs and writes results file; Experiment D output is
       clearly annotated as invalid.

- [ ] 14. Implement `training/calibration.py`.
       Fit Platt (sigmoid) and isotonic calibration on out-of-fold training
       predictions. Compute Brier score and plot reliability diagrams
       (save to `training/artifacts/calibration_curve.png`).
       Select calibration method based on training-only validation evidence.
       Save selected method and calibrator to `models/calibration.pkl`.
       Files: `training/calibration.py`
       Verify: script runs and produces `models/calibration.pkl` and
       `calibration_curve.png`.

- [ ] 15. Implement `training/threshold_optimization.py`.
       Load calibrated probabilities from out-of-fold predictions.
       Maximize F2-score over threshold grid [0.1, 0.9] on validation data.
       Document selected threshold and rationale. Write `models/threshold.json`
       as `{"threshold": <float>, "method": "f2_maximization", "f2_score": <float>}`.
       Files: `training/threshold_optimization.py`
       Verify: script runs and writes `models/threshold.json`.

- [ ] 16. Implement `training/explainability.py`.
       Compute global SHAP feature importance and beeswarm summary on the
       full training set. Save plots to `training/artifacts/shap_global_importance.png`
       and `training/artifacts/shap_summary.png`. Compute SHAP dependence
       plots for top-3 features. Extract a representative 200-row stratified
       background sample from training data; save to `models/lime_background.csv`
       with exact column order matching `FEATURE_ORDER`.
       Files: `training/explainability.py`
       Verify: script runs and writes `models/lime_background.csv` plus PNG
       plots.

- [ ] 17. Implement `training/external_validation.py`.
       Check for external dataset in `data/external/`. If absent, print
       instructions and exit gracefully. If present, run the same prediction
       pipeline and report metrics.
       Files: `training/external_validation.py`
       Verify: script exits gracefully (with instructions) when no external
       dataset is found.

- [ ] 18. Implement `training/export_model.py`.
       Package the final trained model, calibration, threshold, and lime
       background into the versioned artifact set in `models/`. Write
       `models/model_metadata.json` and `models/feature_schema.json`.
       Never overwrite `models/strokeguard_catboost.cbm` with an untrained
       file; write to `models/strokeguard_catboost_v2.cbm` if retraining.
       Files: `training/export_model.py`
       Verify: script runs and all JSON artifact files are valid.

- [ ] 19. Add training dependencies to `requirements.txt`.
       Append if not already present: `xgboost`, `optuna`, `imbalanced-learn`,
       `numpy`, `matplotlib`, `seaborn`, `scipy`, `joblib`.
       Files: `requirements.txt`
       Verify: `pip install -r requirements.txt --dry-run` succeeds.

---

## Phase 4 — Model Artifact Files

- [ ] 20. Create `models/model_metadata.json`.
       Content: version "1.0.0", feature_order (11 features in correct order),
       cat_features list, training_dataset "healthcare-dataset-stroke-data.csv",
       training_note "Initial model trained externally in Google Colab",
       random_seed 42, threshold_method "default", calibration_method "none",
       threshold 0.5. Mark as preliminary pending full training pipeline output.
       Files: `models/model_metadata.json`
       Verify: `python -c "import json; d=json.load(open('models/model_metadata.json')); assert len(d['feature_order'])==11"` passes.

- [ ] 21. Create `models/feature_schema.json`.
       Content: feature_order, cat_features, cat_feature_indices, allowed_values
       for each categorical (all valid string options matching the Pydantic
       validators in schemas.py), numeric_bounds.
       Files: `models/feature_schema.json`
       Verify: JSON is valid and contains all 5 categorical feature allowed-values lists.

- [ ] 22. Create `models/threshold.json`.
       Content: `{"threshold": 0.5, "method": "default",
       "note": "Default 0.5; update with threshold_optimization.py output"}`.
       Files: `models/threshold.json`
       Verify: JSON is valid and threshold value is 0.5.

---

## Phase 5 — Update Backend to Use Artifacts

- [ ] 23. Update `model_service.py` to load metadata and threshold artifacts.
       In `__init__`, after resolving model path, attempt to load
       `models/model_metadata.json` → store as `self.metadata` (default `{}`
       if missing). Load `models/threshold.json` → store `self.decision_threshold`
       (default 0.5 if missing). Attempt to load `models/calibration.pkl` via
       joblib → store as `self.calibrator` (default `None` if missing).
       Add properties: `model_version` (returns `metadata.get("version","1.0.0")`),
       `decision_threshold` (returns loaded float).
       In `predict()`: if `self.calibrator` is not None, replace raw
       `predict_proba` output with calibrated probability. Apply threshold:
       `prediction = 1 if calibrated_prob >= self.decision_threshold else 0`.
       Append `model_version` and `decision_threshold` to the returned dict.
       Files: `backend/app/model_service.py`
       Verify: `python -c "from backend.app.model_service import ModelService; ms=ModelService(); print(ms.model_version, ms.decision_threshold)"` prints `1.0.0 0.5`.

- [ ] 24. Add `model_version` and `decision_threshold` to `PredictionResponse`.
       Add fields: `model_version: str = "1.0.0"` and
       `decision_threshold: float = 0.5` to `PredictionResponse` in schemas.py.
       Files: `backend/app/schemas.py`
       Verify: `python -c "from backend.app.schemas import PredictionResponse"` exits 0.

- [ ] 25. Include `model_version` and `decision_threshold` in `predict()` response.
       In `main.py`'s `predict()` endpoint, add `model_version` and
       `decision_threshold` from `result` dict to the `PredictionResponse(...)` call.
       Files: `backend/app/main.py`
       Verify: POST `/api/predict` response JSON contains both keys.

---

## Phase 6 — Frontend Improvements

- [ ] 26. Add Decision Threshold and Model Version rows to model-info section.
       In `prediction.html`, add two new `model-info__row` divs inside the
       `.model-info` div (after the Explanations row):
       - `Decision Threshold` / `<span id="decision-threshold">—</span>`
       - `Model Version` / `<span id="model-version">—</span>`
       Files: `frontend/prediction.html`
       Verify: the rows appear in the rendered model-info panel.

- [ ] 27. Update `prediction.js` to render model_version, decision_threshold,
       improve LIME bar width normalization, and add LIME-unavailable note.
       In `renderPrediction()`: populate `#decision-threshold` and
       `#model-version` elements from `result.decision_threshold` and
       `result.model_version`.
       In `renderContributions()`: when `valueKey === 'weight'` (LIME),
       compute `maxAbsVal = Math.max(...contributions.map(c => Math.abs(c[valueKey])))`,
       then `barWidth = maxAbsVal > 0 ? (absVal / maxAbsVal) * 100 : 0`.
       In `renderResult()` LIME branch: when `!lime.available`, append an
       extra note about placing `lime_background.csv` in `models/`.
       Files: `frontend/js/prediction.js`
       Verify: prediction result panel shows correct threshold and version;
       LIME bars are proportional rather than clipped.

- [ ] 28. Add research metrics placeholder section to `index.html`.
       Add a new `<section class="research section" id="research">` between the
       Methodology and Responsible AI sections. Include a heading "Model
       Performance" and a note: "Benchmark results will appear here after
       running the training pipeline." Use existing CSS class conventions.
       Files: `frontend/index.html`
       Verify: the section is visible in the rendered page.

---

## Phase 7 — Expanded Tests

- [ ] 29. Rewrite `test_final_api.py` with 12 test cases.
       Tests (all use `urllib` only, no extra test framework):
       1. health — 200, model_loaded True
       2. predict — 200, prediction in {0,1}, probability in [0,1]
       3. SHAP available — 11 contributions, base_value present
       4. LIME conditional — `available` True if `lime_background.csv`
          exists, else False; no crash either way
       5. missing BMI — bmi=None → patient_summary bmi_missing=1
       6. invalid gender → 422
       7. invalid smoking_status → 422
       8. age out of range (age=200) → 422
       9. probability range — 0.0 ≤ probability ≤ 1.0
       10. threshold present — `decision_threshold` key in response
       11. model_version present — `model_version` key in response
       12. feature schema — GET /api/features returns feature_order with 11 items
       Files: `test_final_api.py`
       Verify: `python test_final_api.py` with server running prints all
       12 passed.

---

## Phase 8 — Documentation

- [ ] 30. Write `README.md`.
       Cover: project purpose, quick-start (clone → pip install → start_server.bat),
       API endpoints, model artifact locations, training pipeline usage,
       disclaimer. Max ~150 lines.
       Files: `README.md`
       Verify: file is non-empty and contains quick-start section.

- [ ] 31. Write `TRAINING_GUIDE.md`.
       Cover: placing dataset in `data/raw/`, running each training script in
       order, what artifacts are produced, how to update the production model.
       Files: `TRAINING_GUIDE.md`
       Verify: file contains the script execution order.

- [ ] 32. Write `API_DOCUMENTATION.md`.
       Document all three endpoints: GET /api/health, POST /api/predict,
       GET /api/features. Include request/response schemas with field
       descriptions and example JSON for predict.
       Files: `API_DOCUMENTATION.md`
       Verify: file contains example JSON for /api/predict.

- [ ] 33. Write `RESEARCH_METHODOLOGY.md`.
       Summarize the research framework: leakage-safe pipeline, imbalance
       experiments, seven-model comparison, Optuna, calibration, threshold,
       SHAP/LIME. Cite the IEEE Access 2023 base paper. Add disclaimer that
       SHAP values do not establish medical causality.
       Files: `RESEARCH_METHODOLOGY.md`
       Verify: file is non-empty and contains SHAP causality disclaimer.

- [ ] 34. Write `REPRODUCIBILITY.md`.
       Provide step-by-step instructions to reproduce all results: seed 42
       everywhere, Python and package versions, exact script execution order,
       expected output files.
       Files: `REPRODUCIBILITY.md`
       Verify: file contains seed specification and package version list.

---

## Phase 9 — Import Verification

- [ ] 35. Verify backend imports cleanly after all changes.
       Run:
       ```
       d:\siddu\OneDrive\Desktop\Stroke_Prediction_system\stroke_prediction\.venv\Scripts\python.exe -c "from backend.app.main import app; print('Import OK')"
       d:\siddu\OneDrive\Desktop\Stroke_Prediction_system\stroke_prediction\.venv\Scripts\python.exe -c "from backend.app.model_service import ModelService, DEFAULT_MODEL_PATH; print('ModelService OK')"
       ```
       Both must print their success messages with exit code 0.
       Files: none (verification only)
       Verify: both commands exit 0.
