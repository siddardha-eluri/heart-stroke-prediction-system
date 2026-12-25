"""Quick import smoke-test. Run from project root."""
import sys, traceback, json
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))

results = {}

for name, stmt in [
    ("model_service",
     "from backend.app.model_service import ModelService, DEFAULT_MODEL_PATH, FEATURE_ORDER, CAT_FEATURE_NAMES"),
    ("schemas",
     "from backend.app.schemas import PatientInput, PredictionResponse; "
     "assert 'prediction' in PredictionResponse.model_fields"),
    ("main_import",
     "from backend.app.main import app; "
     "paths = [r.path for r in app.routes]; "
     "assert '/api/predict' in paths, paths; "
     "assert '/api/health' in paths, paths"),
]:
    try:
        exec(stmt)
        results[name] = "OK"
    except Exception:
        results[name] = traceback.format_exc()

out = root / "import_check.json"
with open(out, "w") as f:
    json.dump(results, f, indent=2)

all_ok = all(v == "OK" for v in results.values())
print("ALL_OK" if all_ok else "ERRORS_FOUND")
for k, v in results.items():
    print(f"  {k}: {v[:120]}")
sys.exit(0 if all_ok else 1)
