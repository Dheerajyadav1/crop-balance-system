"""Explicit training CLI; never imported by the web application."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.models.demand_model import DemandPredictionModel
from app.models.supply_model import CropYieldPredictionModel
from app.models.pipeline import SPECS, sha256, save_pipeline

ROOT = Path(__file__).resolve().parent


def train_models_if_needed(force=False, output_dir=None, report_path=None):
    output_dir = Path(output_dir) if output_dir else ROOT / "app/persisted_models"
    report_path = Path(report_path) if report_path else ROOT / "reports/training_run.json"
    report = {"evaluation": "Retraining/reuse only; this command does not re-evaluate the final test",
              "tasks": {}, "original_data_unchanged": True}
    selection_path = ROOT / "reports/model_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.exists() else None
    for name, filename, model_type in (("demand", "final_data.csv", DemandPredictionModel),
                                      ("yield", "production_data.csv", CropYieldPredictionModel)):
        source = ROOT / "app/data" / filename
        before = sha256(source)
        model_path = output_dir / f"{name}.pkl"
        model = model_type()
        if force or not model_path.exists():
            frame = pd.read_csv(source)
            recipe = selection["tasks"][name] if selection else None
            if recipe and recipe["data_sha256"] != before:
                raise ValueError("Data changed since selection; rerun scripts/benchmark_models.py before retraining")
            chosen = recipe["selected"] if recipe else {"algorithm":"random_forest", "parameters":{}}
            model.train_and_persist(frame, persist=False, source_path=source,
                                    algorithm=chosen["algorithm"], parameters=chosen["parameters"])
            if recipe:
                model.metadata["selection"] = {"selection_file_sha256":sha256(selection_path),
                    "candidate_id":chosen["id"], "cv_MAE":chosen["cv_MAE"], "policy":selection["policy"]}
                model.metadata["test_status"] = "Not re-evaluated by retraining; see reports/model_metrics.json for frozen benchmark"
            model.metadata = save_pipeline(model.pipeline, model.metadata, model_path)
            operation = "trained"
        else:
            model.load(model_path)
            operation = "reused"
            if model.metadata["data"]["sha256"] != before:
                raise ValueError("Dataset differs from model metadata; run with --force")
        # Reload only the freshly generated/trusted versioned artifacts and compare inference.
        sample = {"crop":"Rice", "year":2024}
        if name == "yield":
            sample["season"] = "kharif"
        sample_frame = pd.DataFrame([sample])[SPECS[name]["features"]]
        predicted = model.predict_frame(sample_frame)
        loaded = model_type()
        loaded.load(model_path)
        reloaded_prediction = loaded.predict_frame(sample_frame)
        np.testing.assert_allclose(predicted, reloaded_prediction, rtol=0, atol=0)
        if sha256(source) != before:
            raise RuntimeError("Source dataset changed during training")
        report["tasks"][name] = {"operation":operation, "metadata":loaded.metadata,
            "reload_prediction_matches":True, "sample_input":sample,
            "sample_prediction":float(reloaded_prediction[0])}
        print(f"{name}: {operation}; validation metrics: {model.metadata['validation_metrics']}", flush=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train/reuse selected pipelines through 2020; benchmark selection lives in reports/model_selection.json.")
    parser.add_argument("--force", action="store_true", help="Replace artifacts from source data without loading legacy pickle files")
    parser.add_argument("--output-dir", type=Path, help="Artifact directory (defaults to app/persisted_models)")
    parser.add_argument("--report", type=Path, help="JSON execution report path")
    args = parser.parse_args()
    train_models_if_needed(args.force, args.output_dir, args.report)
