"""Synthetic fixtures exercise pipeline contracts, not reportable model performance."""
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from app.models.demand_model import DemandPredictionModel
from app.models.supply_model import CropYieldPredictionModel
from app.models.pipeline import (SPECS, build_pipeline, chronological_partitions,
                                 load_pipeline, prepare_frame, save_pipeline, train_pipeline)


@pytest.fixture
def demand_frame():
    return pd.DataFrame([{"crop":crop,"year":year,"optimal_requirements":base+repetition*.1,
                          "production_million_tonnes":9999+repetition}
        for year in range(2018,2025) for crop,base in (("Rice",2),("Wheat",3)) for repetition in range(3)])


@pytest.fixture
def yield_frame(demand_frame):
    return demand_frame.rename(columns={"optimal_requirements":"yield_t_per_ha"}).assign(
        season=lambda df: df.crop.map({"Rice":"Kharif","Wheat":"Rabi"}))


@pytest.mark.parametrize("task", ["demand","yield"])
def test_no_source_mutation_and_disjoint_years(demand_frame,yield_frame,task):
    frame = demand_frame if task == "demand" else yield_frame
    before=frame.copy(deep=True)
    partitions,summary=chronological_partitions(frame,task)
    assert_frame_equal(frame,before)
    years=[set(partitions[key].year) for key in ("train","validation","test")]
    assert max(years[0]) < min(years[1]) and max(years[1]) < min(years[2])
    assert summary["train"]["years"] == [2018,2019,2020]
    assert sum(s["usable_rows"] for s in summary.values()) == len(frame)


def test_target_cleaning_is_reported_per_partition(demand_frame):
    data=pd.concat([demand_frame,demand_frame.iloc[[0]]],ignore_index=True)
    data.loc[1,"optimal_requirements"]=np.nan
    data.loc[data.year.eq(2021).idxmax(),"optimal_requirements"]=-1
    parts,summary=chronological_partitions(data,"demand")
    assert summary["train"]["exact_duplicates_removed"] == 1
    assert summary["train"]["invalid_targets_removed"] == 1
    assert summary["validation"]["invalid_targets_removed"] == 1
    assert len(parts["train"]) == 17


@pytest.mark.parametrize("column,value", [("year",np.nan),("year",2020.5),("year",2025),
    ("crop",None),("crop"," ")])
def test_invalid_partition_keys_rejected(demand_frame,column,value):
    data=demand_frame.copy()
    if column == "year":
        data[column]=data[column].astype(float)
    data.loc[0,column]=value
    with pytest.raises(ValueError):
        chronological_partitions(data,"demand")


def test_empty_validation_rejected(demand_frame):
    with pytest.raises(ValueError,match="validation"):
        chronological_partitions(demand_frame[demand_frame.year<=2020],"demand")


def test_holdout_perturbation_cannot_change_fitted_model(demand_frame):
    first,meta1=train_pipeline(demand_frame,"demand")
    changed=demand_frame.copy()
    changed.loc[changed.year>2020,"optimal_requirements"] *= 1000
    changed.loc[changed.year>2022,"crop"] = "NeverSeenTestCrop"
    second,meta2=train_pipeline(changed,"demand")
    sample=demand_frame[["crop","year"]]
    np.testing.assert_array_equal(first.predict(sample),second.predict(sample))
    assert meta1["categories"] == meta2["categories"] == {"crop":["Rice","Wheat"]}
    assert meta1["test_metrics"] is meta2["test_metrics"] is None
    assert meta1["validation_metrics"] != meta2["validation_metrics"]


def test_unseen_validation_category_fails_explicitly(demand_frame):
    data=demand_frame.copy()
    data.loc[data.year.eq(2021),"crop"]="Unseen"
    with pytest.raises(ValueError,match="unseen"):
        train_pipeline(data,"demand")


@pytest.mark.parametrize("task",["demand","yield"])
def test_complete_pipeline_roundtrip(demand_frame,yield_frame,tmp_path,task):
    model=DemandPredictionModel() if task=="demand" else CropYieldPredictionModel()
    frame=demand_frame if task=="demand" else yield_frame
    before=frame.copy(deep=True)
    path=tmp_path/f"{task}.pkl"
    model.train_and_persist(frame,model_path=path)
    loaded=type(model)()
    loaded.load(path)
    prepared=prepare_frame(frame,task)
    features=prepared[SPECS[task]["features"]]
    np.testing.assert_array_equal(model.predict_frame(features),loaded.predict_frame(features))
    assert loaded.metadata["artifact_bytes"] == path.stat().st_size
    assert loaded.metadata["input_features"] == SPECS[task]["features"]
    assert loaded.metadata["data"]["input_frame_sha256"]
    assert_frame_equal(frame,before)
    # Column order at the API boundary is normalized by the same named-column pipeline.
    np.testing.assert_array_equal(loaded.predict_frame(features),loaded.predict_frame(features.iloc[:,::-1]))


def test_inference_never_fits_preprocessing(demand_frame,monkeypatch):
    model=DemandPredictionModel()
    model.train_and_persist(demand_frame,persist=False)
    transform=model.pipeline.named_steps["preprocess"]
    monkeypatch.setattr(transform,"fit",Mock(side_effect=AssertionError("fit during inference")))
    monkeypatch.setattr(transform,"fit_transform",Mock(side_effect=AssertionError("fit_transform during inference")))
    assert np.isfinite(model.predict_row({"crop":"Rice","year":2026}))
    with pytest.raises(ValueError,match="Unsupported"):
        model.predict_row({"crop":"Other","year":2026})
    with pytest.raises(ValueError,match="missing"):
        model.predict_row({"crop":"Rice","year":None})
    with pytest.raises(ValueError,match="contract"):
        model.predict_row({"crop":"Rice","year":2026,"temp":25})


def test_no_legacy_features_enter_pipeline(demand_frame,yield_frame):
    for task,frame in (("demand",demand_frame),("yield",yield_frame)):
        model,metadata=train_pipeline(frame,task)
        assert set(model.named_steps) == {"preprocess","regressor"}
        assert set(metadata["input_features"]) <= {"crop","season","year"}
        assert not any("production" in col for col in metadata["transformed_features"])
        assert model.named_steps["regressor"].n_features_in_ == len(metadata["transformed_features"])


@pytest.mark.parametrize("damage",["version","task","features","checksum","sidecar_missing"])
def test_bad_artifacts_rejected_before_deserialization(demand_frame,tmp_path,monkeypatch,damage):
    model=DemandPredictionModel()
    path=tmp_path/"demand.pkl"
    model.train_and_persist(demand_frame,model_path=path)
    sidecar=path.with_suffix(".json")
    metadata=json.loads(sidecar.read_text())
    if damage=="version": metadata["library_versions"]["scikit-learn"]="0.0.0"
    elif damage=="task": metadata["task"]="yield"
    elif damage=="features": metadata["input_features"]=["temp"]
    elif damage=="checksum": path.write_bytes(b"corrupt")
    if damage=="sidecar_missing": sidecar.unlink()
    else: sidecar.write_text(json.dumps(metadata))
    monkeypatch.setattr("app.models.pipeline.joblib.load",Mock(side_effect=AssertionError("unsafe load")))
    with pytest.raises((ValueError,FileNotFoundError)):
        model.load(path)
    assert model.pipeline is model.metadata is model.feature_cols is None


def test_yield_defaults_not_silently_used(yield_frame):
    model=CropYieldPredictionModel()
    model.train_and_persist(yield_frame,persist=False)
    assert model.predict_yield("Rice","kharif",2026)>0
    with pytest.raises(ValueError,match="defaults"):
        model.predict_yield("Rice","kharif",2026,{"avg_rainfall_mm":900})


def test_real_pipeline_api_roundtrip(demand_frame,yield_frame,tmp_path,monkeypatch):
    # Only artifacts created from the explicit synthetic fixtures above are loaded here.
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool
    from app.main import app
    from app.routers import balance
    demand=DemandPredictionModel()
    supply=CropYieldPredictionModel()
    for model,frame in ((demand,demand_frame),(supply,yield_frame)):
        path=tmp_path/f"{model.task}.pkl"
        model.train_and_persist(frame,model_path=path)
        monkeypatch.setattr(model,"default_path",path)
    engine=create_engine("sqlite://",connect_args={"check_same_thread":False},poolclass=StaticPool)
    monkeypatch.setattr(balance,"engine",engine)
    monkeypatch.setattr(balance,"SessionLocal",sessionmaker(bind=engine))
    monkeypatch.setattr(balance,"dpm",demand)
    monkeypatch.setattr(balance,"spm",supply)
    with TestClient(app) as client:
        assert client.get("/ready").status_code==200
        payload={"crop":"Rice","season":"kharif","year":2026,"area":2}
        expected=supply.predict_yield("Rice","kharif",2026)*2
        preview=client.post("/predict",json=payload)
        assert preview.status_code==200
        assert preview.json()["total_production"]==pytest.approx(expected)
        confirmation=client.post("/confirm",json=payload,headers={"Idempotency-Key":"pipeline-smoke"})
        assert confirmation.status_code==200
        assert confirmation.json()["production"]==pytest.approx(expected)
        response=client.post("/demand",json=payload)
        assert response.json()["supply_forecast_T"]==round(expected,3)
        with balance.SessionLocal() as db:
            assert db.query(balance.Farmer).one().irrigation is None
