"""Shared chronological training and versioned fitted-pipeline persistence.

Only source records from <=2020 fit either preprocessing or the regressor.
2021-2022 is validation; the separate benchmark evaluates 2023-2024 after selection.
"""
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import tempfile
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

FORMAT_VERSION = 2
TRAIN_END, VALIDATION_END, TEST_END = 2020, 2022, 2024
LIBRARIES = ("scikit-learn", "numpy", "pandas", "joblib")
SPECS = {
    "demand": {"target": "optimal_requirements", "features": ["crop", "year"],
               "categorical": ["crop"], "trees": 100, "units": "million tonnes (unverified requirement target)"},
    "yield": {"target": "yield_t_per_ha", "features": ["crop", "season", "year"],
              "categorical": ["crop", "season"], "trees": 80, "units": "tonnes per hectare"},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_frame(frame, task):
    """Deterministic validation only: no learned transforms or source mutations."""
    spec = SPECS[task]
    required = spec["features"] + [spec["target"]]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    data = frame.copy(deep=True)
    # Years determine partition membership, so they cannot be safely imputed.
    years = pd.to_numeric(data["year"], errors="raise")
    if years.isna().any() or not np.isfinite(years).all() or (years % 1 != 0).any():
        raise ValueError("Years must be finite, nonmissing integers")
    data["year"] = years.astype(int)
    if (data["year"] < 1900).any() or (data["year"] > TEST_END).any():
        raise ValueError(f"Training data years must be between 1900 and {TEST_END}")
    for col in spec["categorical"]:
        if data[col].isna().any() or not data[col].map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"{col} must contain nonmissing strings")
        data[col] = data[col].str.strip()
        if data[col].eq("").any():
            raise ValueError(f"{col} cannot be blank")
    if task == "yield":
        data["season"] = data["season"].str.lower()
    data[spec["target"]] = pd.to_numeric(data[spec["target"]], errors="raise")
    # Missing/invalid targets are excluded separately inside each partition.
    return data


def chronological_partitions(frame, task):
    data = prepare_frame(frame, task)
    target = SPECS[task]["target"]
    masks = {"train": data.year <= TRAIN_END,
             "validation": (data.year > TRAIN_END) & (data.year <= VALIDATION_END),
             "test": data.year > VALIDATION_END}
    partitions, summaries = {}, {}
    for name, mask in masks.items():
        raw = data.loc[mask].copy()
        # Remove only full-record duplicates; distinct observations sharing input features remain.
        unique = raw.drop_duplicates()
        valid = unique[target].notna() & np.isfinite(unique[target]) & (unique[target] >= 0)
        cleaned = unique.loc[valid].copy()
        if cleaned.empty:
            raise ValueError(f"{name} partition has no usable records")
        partitions[name] = cleaned
        summaries[name] = {"raw_rows": len(raw), "exact_duplicates_removed": len(raw)-len(unique),
            "invalid_targets_removed": int((~valid).sum()), "usable_rows": len(cleaned),
            "years": sorted(int(y) for y in cleaned.year.unique()),
            "crop_counts": {str(k):int(v) for k,v in cleaned.crop.value_counts().sort_index().items()}}
    return partitions, summaries


def build_pipeline(task, algorithm="random_forest", parameters=None, crop_count=None):
    spec = SPECS[task]
    # All retained inputs are required; missing predictors are rejected, not invented.
    transform = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="error", sparse_output=False), spec["categorical"]),
        ("year", "passthrough", ["year"]),
    ], remainder="drop", verbose_feature_names_out=False)
    parameters = parameters or {}
    if algorithm == "random_forest":
        config = dict(n_estimators=spec["trees"], max_depth=10, min_samples_split=5, random_state=42, n_jobs=1)
        config.update(parameters)
        regressor = RandomForestRegressor(**config)
    elif algorithm == "xgboost":
        from xgboost import XGBRegressor
        config = dict(n_estimators=150, max_depth=3, learning_rate=.05, objective="reg:squarederror",
                      tree_method="hist", random_state=42, n_jobs=1)
        config.update(parameters)
        regressor = XGBRegressor(**config)
    elif algorithm == "crop_median":
        from app.models.baseline import CropMedianRegressor
        regressor = CropMedianRegressor(crop_count)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return Pipeline([("preprocess", transform), ("regressor", regressor)])


def regression_metrics(actual, predicted):
    return {"MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(math.sqrt(mean_squared_error(actual, predicted))),
            "R2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
            "WAPE_percent": float(100*np.abs(np.asarray(actual)-predicted).sum()/np.abs(actual).sum()) if np.abs(actual).sum() else None}


def train_pipeline(frame, task, source_path=None, algorithm="random_forest", parameters=None):
    spec = SPECS[task]
    partitions, summaries = chronological_partitions(frame, task)
    train, validation = partitions["train"], partitions["validation"]
    pipeline = build_pipeline(task, algorithm, parameters, crop_count=train.crop.nunique())
    started = perf_counter()
    pipeline.fit(train[spec["features"]], train[spec["target"]])
    training_seconds = perf_counter()-started
    categories = {col: [str(value) for value in values] for col,values in zip(
        spec["categorical"], pipeline.named_steps["preprocess"].named_transformers_["categories"].categories_)}
    unseen = {col: sorted(set(validation[col])-set(categories[col])) for col in spec["categorical"]}
    if any(unseen.values()):
        raise ValueError(f"Validation contains categories unseen during training: {unseen}")
    started = perf_counter()
    predicted = pipeline.predict(validation[spec["features"]])
    prediction_seconds = perf_counter()-started
    if not np.isfinite(predicted).all() or (predicted < 0).any():
        raise ValueError("Model returned invalid validation predictions")
    metadata = {
        "format_version": FORMAT_VERSION, "task": task, "algorithm": type(pipeline.named_steps["regressor"]).__name__,
        "target": spec["target"], "target_units": spec["units"], "input_features": spec["features"],
        "categorical_features": spec["categorical"], "categories": categories,
        "transformed_features": pipeline.named_steps["preprocess"].get_feature_names_out().tolist(),
        "hyperparameters": {key: ("NaN" if isinstance(value, float) and math.isnan(value) else value)
                            for key, value in pipeline.named_steps["regressor"].get_params().items()},
        "trained_at_utc": datetime.now(timezone.utc).isoformat(), "python_version": platform.python_version(),
        "library_versions": {library: version(library) for library in (*LIBRARIES, *(["xgboost"] if algorithm == "xgboost" else []))},
        "data": {"file": Path(source_path).name if source_path else None,
                 "sha256": sha256(source_path) if source_path else None,
                 "input_frame_sha256": hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()},
        "partitions": summaries, "training_seconds": training_seconds,
        "validation_prediction_seconds": prediction_seconds,
        "validation_metrics": regression_metrics(validation[spec["target"]], predicted),
        "test_metrics": None, "test_status": "Reserved for Phase 3; not used for fitting, tuning, or prediction",
        "selection": "Fixed supplied configuration; this training call does not tune or use final test records",
        "limitations": ["Dataset provenance unverified", "Coarse crop/year estimates, not personalized agronomic forecasts",
                        "No economic, geographic or market-scope evidence", ("Historical crop median ignores year and season after grouping by crop" if algorithm == "crop_median" else "Trees cannot extrapolate a year trend beyond training years")],
    }
    return pipeline, metadata


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name+".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_pipeline(pipeline, metadata, path):
    """Sidecar hash detects corruption, not malicious artifacts; only load trusted files."""
    path = Path(path)
    atomic_write(path, lambda temporary: joblib.dump({"pipeline":pipeline, "metadata":metadata}, temporary, compress=3))
    sidecar = {**metadata, "artifact_sha256":sha256(path), "artifact_bytes":path.stat().st_size}
    atomic_write(path.with_suffix(".json"), lambda temporary: Path(temporary).write_text(
        json.dumps(sidecar, indent=2, allow_nan=False)+"\n", encoding="utf-8"))
    return sidecar


def load_pipeline(path, task):
    path = Path(path)
    sidecar_path = path.with_suffix(".json")
    if not path.exists() or not sidecar_path.exists():
        raise FileNotFoundError("Versioned model and metadata required. Run python train_models.py --force.")
    metadata = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if metadata.get("format_version") != FORMAT_VERSION or metadata.get("task") != task:
        raise ValueError("Incompatible model format/task; retrain")
    if metadata.get("input_features") != SPECS[task]["features"]:
        raise ValueError("Incompatible model feature contract; retrain")
    for library in dict.fromkeys((*LIBRARIES, *metadata.get("library_versions", {}))):
        if metadata.get("library_versions", {}).get(library) != version(library):
            raise ValueError(f"Model {library} version differs; use the recorded environment or retrain")
    if metadata.get("artifact_sha256") != sha256(path):
        raise ValueError("Model checksum differs from its metadata; retrain from trusted data")
    # Integrity checks do not make pickle safe. This caller must trust the artifact origin.
    artifact = joblib.load(path)
    pipeline = artifact["pipeline"]
    expected_metadata = {k:v for k,v in metadata.items() if k not in ("artifact_sha256", "artifact_bytes")}
    if artifact.get("metadata") != expected_metadata or not isinstance(pipeline, Pipeline):
        raise ValueError("Model and metadata do not match")
    check_is_fitted(pipeline)
    return pipeline, metadata


class FittedCropModel:
    task = None
    default_path = None

    def __init__(self):
        self.pipeline = None
        self.metadata = None
        self.feature_cols = None

    def train_and_persist(self, df_prepared, persist=True, source_path=None, model_path=None, algorithm="random_forest", parameters=None):
        pipeline, metadata = train_pipeline(df_prepared, self.task, source_path, algorithm, parameters)
        if persist:
            metadata = save_pipeline(pipeline, metadata, model_path or self.default_path)
        self.pipeline, self.metadata = pipeline, metadata
        self.feature_cols = list(SPECS[self.task]["features"])
        return pipeline

    def load(self, model_path=None):
        self.pipeline = self.metadata = self.feature_cols = None
        pipeline, metadata = load_pipeline(model_path or self.default_path, self.task)
        self.pipeline, self.metadata = pipeline, metadata
        self.feature_cols = list(metadata["input_features"])
        return pipeline

    def predict_frame(self, frame):
        if self.pipeline is None:
            raise ValueError("Model unavailable; train or load first")
        if set(frame.columns) != set(self.feature_cols):
            raise ValueError("Prediction features must match the model contract")
        if frame.isna().any().any():
            raise ValueError("Prediction inputs cannot be missing")
        years = pd.to_numeric(frame["year"], errors="raise")
        if not np.isfinite(years).all() or (years % 1 != 0).any():
            raise ValueError("Prediction years must be finite integers")
        for col, known in self.metadata["categories"].items():
            if not frame[col].isin(known).all():
                raise ValueError(f"Unsupported {col} category")
        result = self.pipeline.predict(frame[self.feature_cols])
        if not np.isfinite(result).all() or (result < 0).any():
            raise ValueError("Model returned an invalid prediction")
        return result
