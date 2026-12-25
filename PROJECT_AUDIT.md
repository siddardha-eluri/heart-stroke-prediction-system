# PROJECT_AUDIT.md
_Generated: Phase 1 inspection — StrokeGuard_

---

## 1. Project Overview

StrokeGuard is a full-stack stroke risk prediction prototype consisting of:
- **FastAPI backend** (`backend/app/`) serving `/api/health` and `/api/predict`
- **Static frontend** (`frontend/`) — `index.html` (home) + `prediction.html` (form + results)
- **CatBoost model** (`models/strokeguard_catboost.cbm`) — 676,192 bytes, trained externally in Google Colab (last modified 2026-12-18)
- **No database, no auth, no patient data storage**

---

## 2. Backend — `backend/app/`

### `schemas.py` — Status: ✅ Well-formed
- `PatientInput`: 10 user fields + derived `bmi_missing` (via `model_validator`)
- Validators for all categorical fields (gender, ever_married, work_type, residence_type, smoking_status)
- `bmi` is optional (`Optional[float]`); `None` triggers `bmi_missing = 1`
- `PredictionResponse`, `HealthResponse`, `ExplanationBlock`, `ShapContribution`, `LimeContribution` all present
- **Issue**: `ShapContribution` and `LimeContribution` are defined but never used in the response (actual payload uses `Dict[str, Any]` lists)

### `model_service.py` — Status: ⚠️ Functional but has issues
- `FEATURE_ORDER` (11 features): `gender, age, hypertension, heart_disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, bmi_missing, smoking_status`
- `CAT_FEATURE_NAMES`: `gender, ever_married, work_type, Residence_type, smoking_status`
- **Issue 1 — Duplicate class/constant definitions**: `ModelNotReady` and `SCHEMA_TO_FEATURE` are both defined **twice** in the same file. This is dead code and will cause a `SyntaxWarning` or silently shadow the first definition.
- **Issue 2 — `Residence_type` casing mismatch**: Model uses `Residence_type` (capital R) but schema sends `residence_type` (lowercase r). The `SCHEMA_TO_FEATURE` mapping handles this, but it must remain consistent.
- **Issue 3 — Project root path**: `_PROJECT_ROOT = _PACKAGE_DIR.parent.parent` — `_PACKAGE_DIR` is `backend/app`, `.parent` is `backend`, `.parent.parent` is project root. This is **correct**.
- `build_dataframe()` correctly maps `residence_type` → `Residence_type`.
- `predict()` returns `prediction`, `prediction_label`, `probability`, `input_dataframe` — correct.
- No calibration or threshold applied yet (Phase 7 requirement).
- No model version metadata returned (Phase 10 requirement).

### `explanation_service.py` — Status: ⚠️ Functional but critical LIME issue
- **SHAP**: Uses `shap.Explainer(model)` — CatBoost-native, correct. Handles multi-output SHAP values (ndim==2 slice). Sorted by |value|. ✅
- **LIME Issue — SYNTHETIC BACKGROUND DATA**: `main.py` constructs 120 random synthetic records as the LIME background at startup. This violates research rules and produces unreliable LIME explanations. Must be replaced with actual training data (`lime_background.csv`).
- LIME encoding/decoding loop is correct in structure but depends on `background_data` being real records.
- `_init_lime()` gracefully handles missing background data (skips initialization). ✅
- LIME `predict_fn` correctly decodes integer-encoded categoricals back to strings before calling CatBoost. ✅

### `main.py` — Status: ⚠️ Functional but has issues
- **Issue 1 — `DEFAULT_MODEL_PATH` referenced but not imported**: In `health()`, `DEFAULT_MODEL_PATH` is referenced in the `else` branch but not imported from `model_service`. This causes a `NameError` when model_service is `None`.
- **Issue 2 — Synthetic LIME background**: 120 random records generated at startup (violates rules).
- **Issue 3 — `@app.on_event("startup")` deprecated**: FastAPI ≥ 0.93 recommends `lifespan` context manager instead.
- CORS: `allow_origins=["*"]` — appropriate for local/research use.
- `/api/health` and `/api/predict` endpoints: logically correct.
- `payload.model_dump()` → passes `bmi_missing` correctly since it's a field on the Pydantic model. ✅

---

## 3. Frontend

### `index.html` — Status: ✅ Clean
- Professional editorial design (DM Serif Display + Manrope)
- Sections: hero, how it works, capabilities, workflow steps, methodology, responsible AI, CTA, footer
- No JavaScript beyond navigation (no inline scripts that could break)

### `prediction.html` — Status: ⚠️ One issue
- Form fields: age, gender, ever_married, residence_type, work_type, hypertension, heart_disease, avg_glucose_level, bmi (optional), smoking_status — **correct match to schema**
- **Issue — Hardcoded API URL**: `window.API_BASE_URL = "https://stroke-prediction-hhku.onrender.com"` is set at page bottom, overriding the local fallback in `prediction.js`. Local development requires changing this or using an env-based build step.
- Results section: prediction card, model info, SHAP block, LIME block, patient summary, disclaimer — all present. ✅

### `css/style.css` — Status: ✅ Well-structured
- Design tokens via CSS custom properties
- Responsive breakpoints at 900px and 600px
- Minor note: `btn--primary:hover` block is opened inside an unrelated comment section — CSS is still valid because closing `}` is present.

### `css/prediction.css` — Status: ✅ Clean, complete

### `js/main.js` — Status: ✅ Minimal shared navigation script

### `js/prediction.js` — Status: ⚠️ Minor issues
- API base URL logic: `window.API_BASE_URL || 'http://127.0.0.1:8000'` — correct fallback but overridden by hardcoded Render URL.
- Form validation: validates gender, work_type, residence_type inline before API call. ✅
- `hypertension` and `heart_disease` default to `parseInt(...|| '0')` — if radios not checked, sends 0. This is acceptable behaviour.
- `ever_married` not validated client-side before submission (but backend schema validates it). Minor.
- Renders SHAP with `value` key and LIME with `weight` key — matches API response schema. ✅
- LIME `contributions` bar width: `Math.min(absVal * 100, 100)` — works for SHAP values (typically 0–1 range) but LIME weights can be larger; bar may clip. Visual issue only.

---

## 4. Model Artifact

| Property | Value |
|---|---|
| File | `models/strokeguard_catboost.cbm` |
| Size | 676,192 bytes (~660 KB) |
| Last modified | 2026-12-18 |
| Format | CatBoost binary model |
| Feature count | 11 (from service code) |
| Cat features | 5 (gender, ever_married, work_type, Residence_type, smoking_status) |

- Model is not yet inspected for its internal feature names (requires Python + catboost to load)
- No `model_metadata.json`, `feature_schema.json`, `threshold.json`, `calibration.pkl`, or `lime_background.csv` exist yet

---

## 5. Infrastructure

### `start_server.bat` — Status: ❌ Broken
- **Issue**: Hardcodes `C:\Users\akula\OneDrive\Desktop\stroke_prediction` as the working directory. This path does not match the actual project path (`C:\Users\Hi\OneDrive\Desktop\Stroke_Prediction_system\stroke_prediction` on this machine).
- Uses system `python` — does not activate `.venv`.
- Must be fixed to use `%~dp0` and `.venv\Scripts\python.exe`.

### `requirements.txt` — Status: ✅ Complete for runtime
- fastapi==0.129.2, uvicorn==0.41.0, catboost==1.2.10, shap==0.49.1, lime==0.2.0.1, pandas==2.3.3, scikit-learn==1.7.2, plotly==7.1.0, python-multipart==0.0.9
- **Missing for training pipeline**: optuna, imbalanced-learn, numpy, matplotlib, seaborn, scipy, joblib

### `pyproject.toml` — Status: ✅ Minimal but correct
- Only contains `[tool.vercel] entrypoint = "backend.app.main:app"`.

### `test_final_api.py` — Status: ⚠️ Partially functional
- Tests: health, predict, SHAP (expects 11 contributions), LIME (expects 11 contributions, `intercept` key), missing BMI
- **Issue**: LIME will fail because `available=False` when background is synthetic random data (ExplanationService logs "LIME initialized" but actual explanations may work for synthetic data — however the test asserts `available is True` and 11 contributions)
- No tests for invalid inputs, threshold, model version, or feature schema endpoint

---

## 6. Bug Summary

| # | Severity | File | Issue |
|---|---|---|---|
| B1 | 🔴 Critical | `main.py` | `DEFAULT_MODEL_PATH` referenced in `health()` but not imported — `NameError` if model_service is None |
| B2 | 🔴 Critical | `main.py` | LIME background is 120 synthetic random records — violates research rules |
| B3 | 🟠 High | `model_service.py` | `ModelNotReady` and `SCHEMA_TO_FEATURE` defined twice — duplicate code |
| B4 | 🟠 High | `start_server.bat` | Hardcoded wrong path; no `.venv` activation |
| B5 | 🟡 Medium | `prediction.html` | Hardcoded Render.com API URL overrides local dev fallback |
| B6 | 🟡 Medium | `main.py` | `@app.on_event("startup")` deprecated in FastAPI ≥ 0.93 |
| B7 | 🟡 Medium | `schemas.py` | `ShapContribution`/`LimeContribution` defined but unused |
| B8 | 🟡 Medium | `test_final_api.py` | LIME test may fail; no invalid-input tests |

---

## 7. Missing Components (Research Requirements)

- [ ] `training/` directory and all training pipeline scripts
- [ ] `models/model_metadata.json`
- [ ] `models/feature_schema.json`
- [ ] `models/threshold.json`
- [ ] `models/calibration.pkl`
- [ ] `models/lime_background.csv`
- [ ] Calibration applied in prediction pipeline
- [ ] Threshold applied in prediction pipeline
- [ ] Model version in API response
- [ ] Research dashboard in frontend
- [ ] Documentation files (README.md, etc.)
- [ ] `data/raw/` directory for dataset placement
