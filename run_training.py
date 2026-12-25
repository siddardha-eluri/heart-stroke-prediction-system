"""
run_training.py  —  Master training pipeline runner.
Executes every step in order and writes a summary log.
Run from project root:
    .venv\Scripts\python.exe run_training.py
"""
import subprocess, sys, time, json
from pathlib import Path

ROOT    = Path(__file__).resolve().parent
PYTHON  = sys.executable
LOG     = ROOT / "training_run.log"

STEPS = [
    ("1. Data Preprocessing",    [PYTHON, "-m", "training.data_preprocessing"]),
    ("2. CatBoost CV Training",  [PYTHON, "-m", "training.train_catboost"]),
    ("3. 7-Model Benchmarks",    [PYTHON, "-m", "training.train_benchmarks"]),
    ("4. Optuna Tuning",         [PYTHON, "-m", "training.optuna_tuning"]),
    ("5. Calibration",           [PYTHON, "-m", "training.calibration"]),
    ("6. Threshold Optimisation",[PYTHON, "-m", "training.threshold_optimization"]),
    ("7. Explainability + LIME bg",[PYTHON, "-m", "training.explainability"]),
    ("8. Export Metadata",       [PYTHON, "-m", "training.export_model"]),
]

results = {}
log_lines = []

for label, cmd in STEPS:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=False, text=True)
    elapsed = time.time() - t0
    ok = proc.returncode == 0
    status = "OK" if ok else f"FAILED (exit {proc.returncode})"
    results[label] = {"status": status, "elapsed_s": round(elapsed, 1)}
    log_lines.append(f"{label}: {status}  ({elapsed:.1f}s)")
    print(f"  → {status}  ({elapsed:.1f}s)")

print(f"\n{'='*60}")
print("  PIPELINE SUMMARY")
print(f"{'='*60}")
for line in log_lines:
    print(f"  {line}")

with open(LOG, "w") as f:
    f.write("\n".join(log_lines))
print(f"\nLog saved to: {LOG}")
