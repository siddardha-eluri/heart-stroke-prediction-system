"""
StrokeGuard FastAPI backend.

Endpoints:
  GET  /api/health                              - health check + model status
  GET  /api/features                            - feature schema
  POST /api/predict                             - patient risk prediction + SHAP/LIME

  GET  /api/model-comparison                   - all 7-model results
  GET  /api/model-comparison/summary           - best-by-metric + CatBoost diffs
  GET  /api/model-comparison/{model_name}      - single model details
  GET  /api/model-comparison/{model_name}/confusion-matrix
  GET  /api/model-comparison/figures           - available figure list
  GET  /results/figures/{filename}             - serve a figure PNG

The CatBoost model is loaded ONCE at startup.
Comparison results are loaded from results/model_comparison.json (read-only).
No retraining happens during API requests.
"""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .schemas import (
    PatientInput,
    PredictionResponse,
    HealthResponse,
    ExplanationBlock,
    # comparison
    ComparisonListResponse,
    ComparisonSummaryResponse,
    ModelComparisonItem,
    TestMetrics,
    CVSummary,
    MetricStats,
    BestByMetric,
    CatBoostDiff,
    ConfusionMatrixResponse,
    FiguresResponse,
    FigureItem,
)
from .model_service import ModelService, ModelNotReady, DEFAULT_MODEL_PATH
from .explanation_service import ExplanationService

logger = logging.getLogger("strokeguard.api")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_RESULTS_DIR  = _PROJECT_ROOT / "results"
_FIGURES_DIR  = _RESULTS_DIR / "figures"
_COMPARISON_JSON = _RESULTS_DIR / "model_comparison.json"

METRIC_KEYS = [
    "accuracy", "precision", "recall", "f1", "roc_auc",
    "pr_auc", "specificity", "balanced_accuracy", "mcc", "brier_score",
]
# For brier_score lower is better; for all others higher is better
LOWER_IS_BETTER = {"brier_score"}

model_service: Optional[ModelService] = None
explanation_service: Optional[ExplanationService] = None
MODEL_NAME = "CatBoost Classifier"


# ── helpers ───────────────────────────────────────────────────────────────────
def _load_comparison_data() -> list[dict]:
    if not _COMPARISON_JSON.is_file():
        return []
    with open(_COMPARISON_JSON) as f:
        return json.load(f)


def _build_item(raw: dict) -> ModelComparisonItem:
    tm = raw["test_metrics"]
    cs = raw["cv_summary"]

    def ms(k: str) -> MetricStats:
        d = cs[k]
        return MetricStats(mean=d["mean"], std=d["std"], per_fold=d["per_fold"])

    return ModelComparisonItem(
        name=raw["name"],
        label=raw["label"],
        proposed=raw["proposed"],
        description=raw.get("description", ""),
        params=raw.get("params", ""),
        preprocessing=raw.get("preprocessing", ""),
        test_metrics=TestMetrics(
            accuracy=tm["accuracy"], precision=tm["precision"],
            recall=tm["recall"], f1=tm["f1"],
            roc_auc=tm["roc_auc"], pr_auc=tm["pr_auc"],
            specificity=tm["specificity"],
            balanced_accuracy=tm["balanced_accuracy"],
            mcc=tm["mcc"], brier_score=tm["brier_score"],
            confusion_matrix=tm["confusion_matrix"],
            tp=tm["tp"], tn=tm["tn"], fp=tm["fp"], fn=tm["fn"],
        ),
        cv_summary=CVSummary(
            accuracy=ms("accuracy"), precision=ms("precision"),
            recall=ms("recall"), f1=ms("f1"),
            roc_auc=ms("roc_auc"), pr_auc=ms("pr_auc"),
            specificity=ms("specificity"),
            balanced_accuracy=ms("balanced_accuracy"),
            mcc=ms("mcc"), brier_score=ms("brier_score"),
        ),
    )


# ── lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_service, explanation_service
    logging.basicConfig(level=logging.INFO)

    model_service = ModelService()
    try:
        model_service.load()
    except ModelNotReady:
        logger.warning("Model not ready at startup. See /api/health.")

    background_df = None
    bg_path = _PROJECT_ROOT / "models" / "lime_background.csv"
    if bg_path.is_file():
        import pandas as pd
        background_df = pd.read_csv(str(bg_path))
        logger.info(f"LIME background loaded: {len(background_df)} rows")

    explanation_service = ExplanationService(
        model=model_service.model if model_service.is_ready() else None,
        background_data=background_df,
    )
    yield


# ── app ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="StrokeGuard API",
    description="Explainable stroke risk prediction — 7-model research prototype.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve figure PNGs statically when results/figures/ exists
_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/results/figures", StaticFiles(directory=str(_FIGURES_DIR)), name="figures")


# ══════════════════════════════════════════════════════════════════════════════
# EXISTING ENDPOINTS (preserved exactly)
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model_path = str(model_service.model_path) if model_service else str(DEFAULT_MODEL_PATH)
    return HealthResponse(
        status="ok" if (model_service and model_service.is_ready()) else "model_missing",
        model_loaded=bool(model_service and model_service.is_ready()),
        model_path=model_path,
        model_name=MODEL_NAME,
    )


@app.get("/api/features")
def get_features():
    if model_service is None:
        raise HTTPException(status_code=503, detail="Model service not initialised.")
    return model_service.get_feature_schema()


@app.post("/api/predict", response_model=PredictionResponse)
def predict(payload: PatientInput) -> PredictionResponse:
    if not model_service or not model_service.is_ready():
        raise HTTPException(
            status_code=503,
            detail="Prediction model unavailable. models/strokeguard_catboost.cbm missing.",
        )
    try:
        data = payload.model_dump()
        result = model_service.predict(data)
        df = result["input_dataframe"]

        shap_block = explanation_service.shap_explain(df) if explanation_service else {
            "available": False, "message": "Explanation service unavailable.", "contributions": [],
        }
        lime_block = explanation_service.lime_explain(df) if explanation_service else {
            "available": False, "message": "Explanation service unavailable.", "contributions": [],
        }

        patient_summary = {
            "gender":            data["gender"],
            "age":               data["age"],
            "hypertension":      "Yes" if data["hypertension"] == 1 else "No",
            "heart_disease":     "Yes" if data["heart_disease"] == 1 else "No",
            "ever_married":      data["ever_married"],
            "work_type":         data["work_type"],
            "residence_type":    data["residence_type"],
            "avg_glucose_level": data["avg_glucose_level"],
            "bmi":               data["bmi"] if data["bmi"] is not None else "Not provided",
            "bmi_missing":       data["bmi_missing"],
            "smoking_status":    data["smoking_status"],
        }

        return PredictionResponse(
            prediction=result["prediction"],
            prediction_label=result["prediction_label"],
            probability=result["probability"],
            model_name=MODEL_NAME,
            timestamp=datetime.now(timezone.utc).isoformat(),
            shap_explanation=ExplanationBlock(**shap_block),
            lime_explanation=ExplanationBlock(**lime_block),
            patient_summary=patient_summary,
        )
    except ModelNotReady as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction could not be completed.")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL COMPARISON ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/model-comparison", response_model=ComparisonListResponse)
def model_comparison_all() -> ComparisonListResponse:
    """Return all 7-model comparison results."""
    data = _load_comparison_data()
    if not data:
        return ComparisonListResponse(results_available=False, models=[])
    return ComparisonListResponse(
        results_available=True,
        models=[_build_item(r) for r in data],
    )


# ── Specific literal sub-paths MUST come before /{model_name} ────────────────

@app.get("/api/model-comparison/summary", response_model=ComparisonSummaryResponse)
def model_comparison_summary() -> ComparisonSummaryResponse:
    """Best model per metric and CatBoost vs every other model."""
    data = _load_comparison_data()
    if not data:
        return ComparisonSummaryResponse(
            n_models=0, proposed_model="CatBoost",
            best_by_metric=[], catboost_vs_others=[],
            results_available=False,
        )

    best_by: list[BestByMetric] = []
    for mk in METRIC_KEYS:
        vals = [(r["name"], r["test_metrics"][mk]) for r in data]
        best_name, best_val = (min if mk in LOWER_IS_BETTER else max)(vals, key=lambda x: x[1])
        best_by.append(BestByMetric(metric=mk, model=best_name, value=best_val))

    cb = next((r for r in data if r["name"] == "CatBoost"), None)
    diffs: list[CatBoostDiff] = []
    if cb:
        for mk in METRIC_KEYS:
            cb_val = cb["test_metrics"][mk]
            for r in data:
                if r["name"] == "CatBoost":
                    continue
                ov   = r["test_metrics"][mk]
                diff = cb_val - ov
                better = (diff < 0) if mk in LOWER_IS_BETTER else (diff > 0)
                diffs.append(CatBoostDiff(
                    model=r["name"], metric=mk,
                    catboost_value=cb_val, other_value=ov,
                    difference=round(diff, 6),
                    catboost_better=better,
                ))

    return ComparisonSummaryResponse(
        n_models=len(data), proposed_model="CatBoost",
        best_by_metric=best_by, catboost_vs_others=diffs,
        results_available=True,
    )


@app.get("/api/model-comparison/figures", response_model=FiguresResponse)
def model_comparison_figures() -> FiguresResponse:
    """List available figure files."""
    if not _FIGURES_DIR.is_dir():
        return FiguresResponse(figures_available=False, figures=[])
    pngs = sorted(_FIGURES_DIR.glob("*.png"))
    if not pngs:
        return FiguresResponse(figures_available=False, figures=[])
    items = [
        FigureItem(
            name=p.stem.replace("_", " ").title(),
            filename=p.name,
            url=f"/results/figures/{p.name}",
        )
        for p in pngs
    ]
    return FiguresResponse(figures_available=True, figures=items)


# ── Parameterised routes come last ────────────────────────────────────────────

@app.get("/api/model-comparison/{model_name}/confusion-matrix",
         response_model=ConfusionMatrixResponse)
def model_confusion_matrix(model_name: str) -> ConfusionMatrixResponse:
    """Confusion matrix for one model."""
    data = _load_comparison_data()
    raw  = next((r for r in data if r["name"].lower() == model_name.lower()), None)
    if raw is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")
    tm = raw["test_metrics"]
    return ConfusionMatrixResponse(
        model=raw["name"],
        confusion_matrix=tm["confusion_matrix"],
        tp=tm["tp"], tn=tm["tn"], fp=tm["fp"], fn=tm["fn"],
    )


@app.get("/api/model-comparison/{model_name}", response_model=ModelComparisonItem)
def model_comparison_single(model_name: str) -> ModelComparisonItem:
    """Detailed metrics for one model."""
    # Guard against catching literal sub-paths that FastAPI didn't match
    _reserved = {"summary", "figures"}
    if model_name.lower() in _reserved:
        raise HTTPException(status_code=404, detail=f"Use /api/model-comparison/{model_name} directly.")
    data = _load_comparison_data()
    raw  = next((r for r in data if r["name"].lower() == model_name.lower()), None)
    if raw is None:
        available = [r["name"] for r in data]
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found. Available: {available}",
        )
    return _build_item(raw)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
