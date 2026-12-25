# RESEARCH_AUDIT.md
_Generated: Phase 1 inspection — StrokeGuard_

---

## Research Title
An Explainable and Leakage-Safe CatBoost Framework for Early Stroke Risk Prediction Using SHAP-Based Feature Attribution.

## Base Paper
IEEE Access 2023 — Automated stroke prediction (CatBoost classification on structured patient data).

---

## 1. Dataset

| Property | Status |
|---|---|
| Expected dataset | Kaggle stroke prediction dataset (~5,110 records, 12 columns) |
| Local availability | ❌ Not present — `data/` directory does not exist |
| `id` column | Must be dropped before modelling |
| Target column | `stroke` (binary: 0/1, ~4.87% positive rate — severely imbalanced) |
| Known categorical columns | `gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status` |
| Known numeric columns | `age`, `avg_glucose_level`, `bmi` (201 missing values) |
| Missing value strategy | BMI: indicator column `bmi_missing` + CatBoost native NaN handling |

**Action required**: Place `healthcare-dataset-stroke-data.csv` (or equivalent) in `data/raw/` before running training pipeline.

---

## 2. Current Model

| Property | Status |
|---|---|
| Algorithm | CatBoost (gradient-boosted decision trees) |
| Artifact | `models/strokeguard_catboost.cbm` (660 KB, 2026-12-18) |
| Feature order | 11 features (verified from model_service.py) |
| Hyperparameters | Unknown — not recorded in any metadata file |
| Training split | Unknown |
| Class imbalance handling | Unknown |
| Calibration | ❌ Not applied |
| Threshold | ❌ Not applied — uses default 0.5 |
| Cross-validation | Unknown |
| Random seed | Unknown |

---

## 3. Implemented Research Components

| Component | Status | Notes |
|---|---|---|
| CatBoost prediction | ✅ Working | Model loads and predicts |
| SHAP (individual) | ✅ Working | `shap.Explainer` on CatBoost model |
| LIME (individual) | ⚠️ Broken | Background data is synthetic random — invalid |
| Feature importance (global) | ❌ Missing | No endpoint or saved artifact |
| SHAP summary plot | ❌ Missing | |
| SHAP dependence plot | ❌ Missing | |
| SHAP waterfall plot | ❌ Missing | |
| SHAP/LIME agreement | ❌ Missing | |
| Leakage experiment | ❌ Missing | |
| Imbalance experiments | ❌ Missing | |
| Seven-model comparison | ❌ Missing | |
| Optuna tuning | ❌ Missing | |
| Probability calibration | ❌ Missing | |
| Threshold optimization | ❌ Missing | |
| External validation | ❌ Missing | Dataset required |
| Reproducible training pipeline | ❌ Missing | `training/` directory does not exist |

---

## 4. Leakage Risk Assessment

### Current state
- No training pipeline exists locally — cannot assess leakage in original Colab notebook.
- Production pipeline does not perform any resampling or feature selection.

### Required experiments (Phase 4)
- **Experiment A** (baseline): Raw imbalanced CatBoost, no resampling
- **Experiment B**: CatBoost with class_weight={"auto"} or manual scale_pos_weight
- **Experiment C** (valid): SMOTENC or equivalent applied strictly within each training fold
- **Experiment D** (intentionally invalid / leakage demonstration): SMOTENC applied before train/test split — clearly labelled, never used for model selection

### Leakage prevention rules to implement
1. Train/test split first, stratified, 80/20, seed-fixed — test set never touched again
2. All preprocessing (imputation, scaling) fit on training fold only, applied to validation fold
3. Resampling applied only within training folds
4. Feature selection (if any) done within folds
5. Optuna uses only training cross-validation folds
6. Calibration fit on out-of-fold training predictions
7. Threshold selected on validation predictions, not test predictions

---

## 5. Class Imbalance

| Metric | Expected value |
|---|---|
| Stroke positive rate | ~4.87% (249/5110) |
| Class ratio | ~1:19.5 |
| Recommended handling | Class weights + fold-contained SMOTENC |
| Metric focus | PR-AUC, F2-score, Recall (screening objective) |

Default accuracy is misleading at this imbalance ratio. ROC-AUC can be optimistic. PR-AUC and Recall are primary research metrics.

---

## 6. Seven-Model Comparison Requirements

| # | Model | Preprocessing note |
|---|---|---|
| 1 | CatBoost | Native categorical, no scaling needed |
| 2 | Logistic Regression | StandardScaler, OHE categoricals |
| 3 | Random Forest | No scaling, OHE or ordinal encoding |
| 4 | XGBoost | OHE or label encoding, no scaling required |
| 5 | KNN | StandardScaler required |
| 6 | SVM | StandardScaler required |
| 7 | Gaussian Naive Bayes | OHE or label encoding, no scaling |

Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Specificity, Balanced Accuracy, MCC, Confusion Matrix, CV mean ± std.

---

## 7. Optuna Configuration Requirements

- Objective: Average Precision (PR-AUC) on training-only cross-validation
- Search space: iterations, learning_rate, depth, l2_leaf_reg, bagging_temperature, random_strength, border_count
- Storage: local SQLite or JSON
- Save: best_params.json, trial_history.csv, optimization_log.txt
- Never expose test labels to Optuna

---

## 8. Calibration Requirements

- Methods: Platt (sigmoid) and isotonic regression
- Fit on out-of-fold training predictions (cross-validated)
- Evaluate: Brier score, calibration curve (reliability diagram)
- Select calibration method based on validation evidence only
- Save calibration model to `models/calibration.pkl`

---

## 9. Threshold Requirements

- Screening objective: maximize F2-score OR achieve recall ≥ specified constraint
- Select threshold on validation predictions from calibrated model
- Document selected threshold and rationale in `models/threshold.json`
- Apply threshold in production API prediction endpoint

---

## 10. SHAP/LIME Requirements

### LIME — Critical Fix Required
Current implementation uses 120 synthetic random records as background population. This must be replaced:
- Extract representative background sample from actual training data
- Save as `models/lime_background.csv` during training
- Load `lime_background.csv` at API startup for LIME initialization

### SHAP Improvements
- Global: feature importance plot saved to `training/artifacts/shap_global_importance.png`
- Summary: SHAP beeswarm plot saved to `training/artifacts/shap_summary.png`
- Dependence plots for top-3 features
- Waterfall plot for individual predictions
- SHAP/LIME top-feature agreement metric

---

## 11. Missing Training Infrastructure

```
training/
├── data_preprocessing.py    # Load, clean, split, feature engineering
├── train_catboost.py        # Train and evaluate CatBoost baseline
├── train_benchmarks.py      # 7-model comparison
├── optuna_tuning.py         # Optuna hyperparameter search
├── leakage_experiment.py    # Valid + intentionally-leaky experiments
├── calibration.py           # Platt / isotonic calibration
├── threshold_optimization.py # Threshold selection
├── explainability.py        # Global SHAP, LIME background extraction
├── external_validation.py   # External dataset validation (if available)
└── export_model.py          # Package and version final artifacts

data/
└── raw/
    └── healthcare-dataset-stroke-data.csv  ← MUST BE PLACED HERE MANUALLY
```

---

## 12. API Gaps vs Research Requirements

| Required | Current | Gap |
|---|---|---|
| Calibrated probability | Raw CatBoost probability | ❌ |
| Decision threshold | Not applied (implicit 0.5) | ❌ |
| Model version | Not in response | ❌ |
| Feature schema endpoint | Not present | ❌ |
| Global SHAP endpoint | Not present | ❌ |
| Experiment results endpoint | Not present | ❌ |

---

## 13. Frontend Research Dashboard Gaps

| Required section | Current status |
|---|---|
| Model performance comparison | ❌ Missing |
| Research methodology | ✅ Partial (static text in index.html) |
| Dataset distribution | ❌ Missing |
| Calibration results | ❌ Missing |
| Threshold information | ❌ Missing |
| SHAP feature importance (global) | ❌ Missing |
| Individual SHAP explanation (chart) | ⚠️ Bar chart only, no waterfall |
| LIME explanation | ⚠️ Bar chart only |
| Model information panel | ❌ Missing |
