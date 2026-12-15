"""Selection and persistence tests use synthetic fixtures, never report fixture scores."""
import numpy as np
import pandas as pd
import pytest
from app.models.pipeline import build_pipeline, train_pipeline, save_pipeline, load_pipeline
from scripts.benchmark_models import choose_candidate, tune


def fixture_frame():
    return pd.DataFrame([{"crop":crop,"year":year,"optimal_requirements":target+offset}
        for year in range(2017,2025) for crop,target in (("Rice",1),("Wheat",3)) for offset in (0,.1,.2)])


def test_baseline_learns_training_crop_medians_only():
    data=fixture_frame()
    model=build_pipeline("demand","crop_median",crop_count=2)
    train=data[data.year<=2020]
    model.fit(train[["crop","year"]],train.optimal_requirements)
    samples=pd.DataFrame([{"crop":"Rice","year":2026},{"crop":"Wheat","year":2026}])
    np.testing.assert_allclose(model.predict(samples),[1.1,3.1])
    with pytest.raises(ValueError):
        model.predict(pd.DataFrame([{"crop":"Unseen","year":2026}]))


def test_selection_prefers_simpler_within_declared_tolerance():
    candidates=[{"id":"base","algorithm":"crop_median","cv_MAE":1.005,"test_MAE":100},
                {"id":"rf","algorithm":"random_forest","cv_MAE":1.002,"test_MAE":.1},
                {"id":"xgb","algorithm":"xgboost","cv_MAE":1.,"test_MAE":0}]
    assert choose_candidate(candidates)["id"]=="base"
    candidates[0]["cv_MAE"]=1.02
    assert choose_candidate(candidates)["id"]=="rf"
    candidates[1]["cv_MAE"]=1.02
    assert choose_candidate(candidates)["id"]=="xgb"


def test_tuning_rejects_test_period():
    with pytest.raises(ValueError,match="final test"):
        tune(fixture_frame(),"demand")


@pytest.mark.parametrize("algorithm",["crop_median","random_forest","xgboost"])
def test_each_candidate_roundtrips(algorithm,tmp_path):
    data=fixture_frame()
    parameters={"n_estimators":3} if algorithm!="crop_median" else {}
    model,meta=train_pipeline(data,"demand",algorithm=algorithm,parameters=parameters)
    path=tmp_path/f"{algorithm}.pkl"
    save_pipeline(model,meta,path)
    loaded,sidecar=load_pipeline(path,"demand")
    np.testing.assert_allclose(model.predict(data[["crop","year"]]),loaded.predict(data[["crop","year"]]),rtol=0,atol=0)
    assert sidecar["test_metrics"] is None
    if algorithm=="xgboost":
        assert "xgboost" in sidecar["library_versions"]


def test_forward_fold_counts_and_weighting(monkeypatch):
    import scripts.benchmark_models as benchmark
    monkeypatch.setattr(benchmark,"candidates",lambda task:[{"id":"base","algorithm":"crop_median","parameters":{}}])
    history=fixture_frame().query("year<=2022")
    result=tune(history,"demand")[0]
    assert [f["train_end"] for f in result["folds"]]==[2018,2020]
    assert [f["train_rows"] for f in result["folds"]]==[12,24]
    expected=sum(f["metrics"]["MAE"]*f["validation_rows"] for f in result["folds"])/sum(f["validation_rows"] for f in result["folds"])
    assert result["cv_MAE"]==pytest.approx(expected)
