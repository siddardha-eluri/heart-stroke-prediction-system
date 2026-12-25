"""
test_final_api.py
=================
Comprehensive API tests for StrokeGuard.
Covers existing prediction endpoints AND new model-comparison endpoints.

Usage:
    python test_final_api.py
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parent

PASS, FAIL = [], []

def _ok(name):  PASS.append(name); print(f"  PASS  {name}")
def _fail(name, reason): FAIL.append(name); print(f"  FAIL  {name}: {reason}")

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return r.status, json.loads(r.read())

def post(path, payload):
    data = json.dumps(payload).encode()
    req  = urllib.request.Request(BASE + path, data=data,
                                   headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())

VALID_PATIENT = {
    "gender": "Female", "age": 67, "hypertension": 1, "heart_disease": 0,
    "ever_married": "Yes", "work_type": "Private", "residence_type": "Urban",
    "avg_glucose_level": 228.69, "bmi": 36.6, "smoking_status": "formerly smoked",
}

print("\n" + "="*60)
print("  StrokeGuard API Tests")
print("="*60)

# ── 1. Health ─────────────────────────────────────────────────────────────────
print("\n[1] Health endpoint")
try:
    s, h = get("/api/health")
    assert s == 200,             f"status={s}"
    assert h["model_loaded"],    "model_loaded=False"
    assert h["status"] == "ok",  f"status={h['status']}"
    _ok("health_ok")
    _ok("model_loaded_true") if h["model_loaded"] else _fail("model_loaded_true","False")
except Exception as e: _fail("health", str(e))

# ── 2. Features ───────────────────────────────────────────────────────────────
print("\n[2] Features endpoint")
try:
    s, f = get("/api/features")
    assert s == 200
    assert len(f["feature_order"]) == 11, f"expected 11 features, got {len(f['feature_order'])}"
    assert "Residence_type" in f["feature_order"], "Residence_type missing"
    assert len(f["cat_features"]) == 5
    _ok("features_schema")
except Exception as e: _fail("features_schema", str(e))

# ── 3. Valid prediction ───────────────────────────────────────────────────────
print("\n[3] Prediction — valid input")
pred_response = None
try:
    s, r = post("/api/predict", VALID_PATIENT)
    assert s == 200,                        f"status={s}"
    assert r["prediction"] in (0, 1),       "prediction not 0/1"
    assert 0.0 <= r["probability"] <= 1.0,  "probability out of range"
    assert r["model_name"],                 "empty model_name"
    pred_response = r
    _ok("predict_valid")
    _ok("probability_in_range")
except Exception as e: _fail("predict_valid", str(e))

# ── 4. SHAP ───────────────────────────────────────────────────────────────────
print("\n[4] SHAP explanation")
if pred_response:
    try:
        shap = pred_response["shap_explanation"]
        assert shap["available"],                "SHAP available=False"
        assert len(shap["contributions"]) == 11, f"expected 11 SHAP features, got {len(shap['contributions'])}"
        feat_names = [c["feature"] for c in shap["contributions"]]
        assert "age" in feat_names and "bmi" in feat_names
        _ok("shap_available")
        _ok("shap_11_features")
    except Exception as e: _fail("shap", str(e))

# ── 5. Missing BMI ────────────────────────────────────────────────────────────
print("\n[5] Missing BMI")
try:
    p2 = dict(VALID_PATIENT); p2["bmi"] = None
    s, r = post("/api/predict", p2)
    assert s == 200,                             f"status={s}"
    assert r["patient_summary"]["bmi_missing"] == 1, "bmi_missing not 1"
    assert r["patient_summary"]["bmi"] == "Not provided"
    _ok("missing_bmi_indicator")
except Exception as e: _fail("missing_bmi_indicator", str(e))

# ── 6. Invalid inputs ─────────────────────────────────────────────────────────
print("\n[6] Invalid inputs → 422")
invalid_cases = [
    ("bad_gender",    {**VALID_PATIENT, "gender": "Robot"}),
    ("bad_work_type", {**VALID_PATIENT, "work_type": "Astronaut"}),
    ("missing_age",   {k:v for k,v in VALID_PATIENT.items() if k != "age"}),
    ("age_out_range", {**VALID_PATIENT, "age": 200}),
]
for name, payload in invalid_cases:
    try:
        s, _ = post("/api/predict", payload)
        assert s == 422, f"expected 422, got {s}"
        _ok(f"invalid_{name}_422")
    except Exception as e: _fail(f"invalid_{name}_422", str(e))

# ── 7. Model Comparison — all models ─────────────────────────────────────────
print("\n[7] /api/model-comparison")
cmp_data = None
try:
    s, d = get("/api/model-comparison")
    assert s == 200
    assert d["results_available"], "results_available=False — run training first"
    assert len(d["models"]) == 7,  f"expected 7 models, got {len(d['models'])}"
    cmp_data = d
    _ok("comparison_7_models")
except Exception as e: _fail("comparison_7_models", str(e))

# ── 8. All expected model names present ──────────────────────────────────────
print("\n[8] All 7 algorithm names present")
if cmp_data:
    expected = {"CatBoost","RandomForest","XGBoost","LogisticRegression","KNN","SVM","GaussianNB"}
    actual   = {m["name"] for m in cmp_data["models"]}
    missing  = expected - actual
    if missing: _fail("all_7_names", f"missing: {missing}")
    else:       _ok("all_7_names")

# ── 9. Metric completeness ────────────────────────────────────────────────────
print("\n[9] All 10 metrics present for every model")
if cmp_data:
    REQUIRED = ["accuracy","precision","recall","f1","roc_auc","pr_auc",
                "specificity","balanced_accuracy","mcc","brier_score"]
    all_ok = True
    for m in cmp_data["models"]:
        tm = m["test_metrics"]
        missing_m = [k for k in REQUIRED if k not in tm]
        if missing_m:
            _fail(f"metrics_{m['name']}", f"missing {missing_m}"); all_ok = False
    if all_ok: _ok("all_10_metrics_present")

# ── 10. Metric ranges ─────────────────────────────────────────────────────────
print("\n[10] Metric values in valid ranges")
if cmp_data:
    range_ok = True
    for m in cmp_data["models"]:
        tm = m["test_metrics"]
        for k in ["accuracy","precision","recall","f1","roc_auc","pr_auc","specificity","balanced_accuracy"]:
            v = tm[k]
            if not (0.0 <= v <= 1.0):
                _fail(f"range_{m['name']}_{k}", f"value={v}"); range_ok = False
        if not (-1.0 <= tm["mcc"] <= 1.0):
            _fail(f"range_{m['name']}_mcc", f"mcc={tm['mcc']}"); range_ok = False
        if tm["brier_score"] < 0:
            _fail(f"range_{m['name']}_brier", f"brier={tm['brier_score']}"); range_ok = False
    if range_ok: _ok("all_metric_ranges_valid")

# ── 11. CatBoost marked proposed ─────────────────────────────────────────────
print("\n[11] CatBoost marked as proposed model")
if cmp_data:
    try:
        cb = next(m for m in cmp_data["models"] if m["name"]=="CatBoost")
        assert cb["proposed"] is True
        _ok("catboost_proposed_flag")
    except Exception as e: _fail("catboost_proposed_flag", str(e))

# ── 12. CV summary present ────────────────────────────────────────────────────
print("\n[12] CV summary has mean and std for all metrics")
if cmp_data:
    cv_ok = True
    for m in cmp_data["models"]:
        for mk in ["roc_auc","pr_auc","recall","f1"]:
            cs = m.get("cv_summary",{}).get(mk,{})
            if "mean" not in cs or "std" not in cs:
                _fail(f"cv_{m['name']}_{mk}", "missing mean/std"); cv_ok = False
    if cv_ok: _ok("cv_summary_complete")

# ── 13. Comparison summary endpoint ──────────────────────────────────────────
print("\n[13] /api/model-comparison/summary")
try:
    s, d = get("/api/model-comparison/summary")
    assert s == 200
    assert d["results_available"]
    assert d["n_models"] == 7
    assert d["proposed_model"] == "CatBoost"
    assert len(d["best_by_metric"]) == 10, f"expected 10 best-by-metric, got {len(d['best_by_metric'])}"
    assert len(d["catboost_vs_others"]) == 60, f"expected 60 diffs (6 models × 10 metrics)"
    _ok("summary_endpoint")
    _ok("summary_best_by_metric")
    _ok("summary_catboost_diffs")
except Exception as e: _fail("summary_endpoint", str(e))

# ── 14. Single model endpoint ─────────────────────────────────────────────────
print("\n[14] /api/model-comparison/{model_name}")
try:
    s, d = get("/api/model-comparison/CatBoost")
    assert s == 200
    assert d["name"] == "CatBoost"
    assert d["proposed"] is True
    _ok("single_model_catboost")
except Exception as e: _fail("single_model_catboost", str(e))

try:
    s, _ = get("/api/model-comparison/NonExistentModel")
    # FastAPI raises HTTPException(404) which urllib raises as HTTPError
    _fail("single_model_404", f"expected HTTPError 404 but got status {s}")
except urllib.error.HTTPError as e:
    if e.code == 404:
        _ok("single_model_404")
    else:
        _fail("single_model_404", f"expected 404, got {e.code}")
except Exception as e:
    _fail("single_model_404", str(e))

# ── 15. Confusion matrix endpoint ────────────────────────────────────────────
print("\n[15] /api/model-comparison/{model_name}/confusion-matrix")
try:
    s, d = get("/api/model-comparison/SVM/confusion-matrix")
    assert s == 200
    cm = d["confusion_matrix"]
    assert len(cm) == 2 and len(cm[0]) == 2, "CM not 2×2"
    assert d["tp"] + d["tn"] + d["fp"] + d["fn"] == 1022, \
        f"CM sum={d['tp']+d['tn']+d['fp']+d['fn']} expected 1022"
    _ok("confusion_matrix_svm")
    _ok("confusion_matrix_sum_1022")
except Exception as e: _fail("confusion_matrix_svm", str(e))

# ── 16. Figures endpoint ──────────────────────────────────────────────────────
print("\n[16] /api/model-comparison/figures")
try:
    s, d = get("/api/model-comparison/figures")
    assert s == 200
    assert d["figures_available"], "figures_available=False"
    assert len(d["figures"]) >= 15, f"expected ≥15 figures, got {len(d['figures'])}"
    fnames = [f["filename"] for f in d["figures"]]
    for required in ["roc_curves.png","pr_curves.png","dashboard.png","confusion_matrices.png"]:
        assert required in fnames, f"{required} not in figures list"
    _ok("figures_endpoint")
    _ok("all_required_figures_present")
except Exception as e: _fail("figures_endpoint", str(e))

# ── 17. Figure files actually serve ──────────────────────────────────────────
print("\n[17] Static figure file serving")
try:
    with urllib.request.urlopen(BASE + "/results/figures/roc_curves.png", timeout=5) as r:
        assert r.status == 200
        assert len(r.read()) > 1000, "PNG too small"
    _ok("static_figure_serves")
except Exception as e: _fail("static_figure_serves", str(e))

# ── 18. No test-set leakage check (file-based) ───────────────────────────────
print("\n[18] Leakage guard — split files exist")
try:
    for f in ["X_train.csv","X_test.csv","y_train.csv","y_test.csv"]:
        assert (ROOT/"data"/"processed"/f).is_file(), f"{f} missing"
    import pandas as pd
    Xtr = pd.read_csv(ROOT/"data"/"processed"/"X_train.csv")
    Xte = pd.read_csv(ROOT/"data"/"processed"/"X_test.csv")
    ytr = pd.read_csv(ROOT/"data"/"processed"/"y_train.csv").squeeze()
    yte = pd.read_csv(ROOT/"data"/"processed"/"y_test.csv").squeeze()
    # check sizes are consistent with 80/20 stratified split
    total = len(Xtr) + len(Xte)
    ratio = len(Xte) / total
    assert 0.18 <= ratio <= 0.22, f"test ratio={ratio:.3f}, expected ~0.20"
    # stroke prevalence should be similar in both splits (stratified)
    tr_prev = float(ytr.mean()); te_prev = float(yte.mean())
    assert abs(tr_prev - te_prev) < 0.01, \
        f"stratification off: train={tr_prev:.4f} test={te_prev:.4f}"
    _ok("split_files_exist")
    _ok("stratified_split_ratio")
    _ok("stratified_prevalence_match")
except Exception as e: _fail("leakage_guard", str(e))

# ── 19. CatBoost feature schema compatibility ─────────────────────────────────
print("\n[19] CatBoost feature schema compatibility")
try:
    s, schema = get("/api/features")
    assert schema["feature_order"] == [
        "gender","age","hypertension","heart_disease","ever_married","work_type",
        "Residence_type","avg_glucose_level","bmi","bmi_missing","smoking_status"
    ], f"feature_order mismatch: {schema['feature_order']}"
    assert set(schema["cat_features"]) == {
        "gender","ever_married","work_type","Residence_type","smoking_status"
    }
    _ok("feature_schema_matches_training")
except Exception as e: _fail("feature_schema_matches_training", str(e))

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"  PASSED: {len(PASS)}   FAILED: {len(FAIL)}")
if FAIL:
    print(f"  Failed tests: {', '.join(FAIL)}")
print("="*60 + "\n")
sys.exit(0 if not FAIL else 1)
