"""Safe baseline checks: never load pickle artifacts or initialize a database."""
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def probe(code):
    started = time.perf_counter()
    env = dict(os.environ, DATABASE_URL="sqlite://", RENDER="true")
    process = subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    return {"exit_code": process.returncode, "duration_seconds": time.perf_counter()-started,
            "output": process.stdout.strip(), "error": process.stderr.strip().replace(str(ROOT), "<repo>")}


if __name__ == "__main__":
    versions = {}
    for name in ("fastapi", "pandas", "numpy", "scikit-learn", "sqlalchemy", "pydantic", "httpx", "joblib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    sources = list((ROOT / "app").rglob("*.py")) + list((ROOT / "tests").glob("*.py")) + [ROOT / "train_models.py"]
    for path in sources:
        ast.parse(path.read_text(encoding="utf-8-sig"))
    report = {"audit_date": "2026-12-15", "baseline_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "python": platform.python_version(), "platform": platform.platform(), "dependencies": versions,
              "isolation": "Separate Python -I subprocesses, SQLite-only environment; no dependency installation, remote database, artifact deserialization, or training.",
              "syntax": {"files_parsed": len(sources), "status": "passed"},
              "training_preflight": probe("import pandas; import sklearn"),
              "prediction_preflight": probe("import fastapi; import sqlalchemy; import pandas; import sklearn"),
              "tests": probe("import sys,unittest; sys.path.insert(0,'.'); suite=unittest.defaultTestLoader.discover('tests'); result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(not result.wasSuccessful())"),
              "artifacts": [], "legacy_metrics": {"MAE": None, "RMSE": None, "R2": None, "training_seconds": None, "inference_seconds": None},
              "chronological_metrics": None,
              "metric_status": "Not measured: required dependencies unavailable; serialized artifacts deliberately not loaded. Preflight durations are not training or inference timings."}
    for path in sorted((ROOT / "app/persisted_models").glob("*.pkl")):
        report["artifacts"].append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "loaded": False})
    report["balance_checks"] = probe("import sys,json; sys.path.insert(0,'.'); from app.models.balance_system import SupplyDemandBalanceSystem; s=SupplyDemandBalanceSystem(None,None); results={str(r):s.calculate_balance('Rice',1,1,r*1000000)[0]['action'] for r in [0,.7,.85,.95,1.05,1.2,1.5]}; results['zero_demand_positive_supply']=s.calculate_balance('Rice',1,0,100)[0]['action']; print(json.dumps(results));\ntry: s.generate_recommendations(s.calculate_balance('Rice',1,1,100))\nexcept Exception as e: print(type(e).__name__+': '+str(e))")
    (ROOT / "reports/baseline_metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
