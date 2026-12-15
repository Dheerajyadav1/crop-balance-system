"""Phase 1 tests never initialize the configured remote database or load artifacts."""
import math
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, local
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.models.balance_system import SupplyDemandBalanceSystem
from app.routers import balance
from app.utils.schema import Request


@pytest.fixture
def api(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    balance.Base.metadata.create_all(engine)
    monkeypatch.setattr(balance, "engine", engine)
    monkeypatch.setattr(balance, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setattr(balance, "database_initialized", True)
    monkeypatch.setattr(balance, "current_year", lambda: 2026)
    for name in ("demand_model", "scaler"):
        monkeypatch.setattr(balance.dpm, name, object())
    monkeypatch.setattr(balance.dpm, "feature_cols", ["year", "crop_encoded"])
    encoder = Mock()
    encoder.transform.return_value = [0]
    monkeypatch.setattr(balance.dpm, "crop_encoder", encoder)
    monkeypatch.setattr(balance.dpm, "predict_row", Mock(return_value=1.0))
    for name in ("model", "scaler"):
        monkeypatch.setattr(balance.spm, name, object())
    monkeypatch.setattr(balance.spm, "feature_cols", ["year"])
    monkeypatch.setattr(balance.spm, "predict_yield", Mock(return_value=4.0))
    with TestClient(app, raise_server_exceptions=True) as client:
        yield client
    engine.dispose()


@pytest.fixture(autouse=True)
def no_artifact_loading(monkeypatch):
    # Fixture lifecycle must not read existing pickle files.
    monkeypatch.setattr(balance, "initialize_resources", lambda: None)


REAL_INITIALIZE = balance.initialize_resources


PAYLOAD = {"crop": "Rice", "season": "kharif", "area": 2, "year": 2026}


@pytest.mark.parametrize("ratio,classification,urgency", [
    (0, "severe_shortage", "High"), (.6999, "severe_shortage", "High"),
    (.7, "shortage", "Medium"), (.8499, "shortage", "Medium"),
    (.85, "slightly_below", "Low"), (.9499, "slightly_below", "Low"),
    (.95, "balanced", "Low"), (1.05, "balanced", "Low"),
    (1.0501, "slightly_above", "Low"), (1.2, "slightly_above", "Low"),
    (1.2001, "surplus", "Medium"), (1.4999, "surplus", "Medium"), (1.5, "large_surplus", "High"),
])
def test_balance_thresholds(ratio, classification, urgency):
    result = SupplyDemandBalanceSystem(None, None).calculate_balance("Rice", 2, 1, ratio*1e6)[0]
    assert (result["classification"], result["urgency"]) == (classification, urgency)
    assert result["balance_ratio"] == pytest.approx(ratio)
    assert result["surplus_deficit_MT"] == round(ratio-1, 2)


@pytest.mark.parametrize("supply,action", [(0, "Maintain Current"), (100, "Change/Reduce Cultivation")])
def test_zero_demand(supply, action):
    result = SupplyDemandBalanceSystem(None, None).calculate_balance("Rice", 1, 0, supply)[0]
    assert result["balance_ratio"] is None
    assert result["action"] == action


@pytest.mark.parametrize("index,value", [(0,0), (0,-1), (1,-1), (2,-1), (0,math.inf), (1,math.nan), (2,math.inf)])
def test_invalid_balance_inputs(index, value):
    values = [1, 1, 1]
    values[index] = value
    with pytest.raises(ValueError):
        SupplyDemandBalanceSystem(None,None).calculate_balance("Rice", *values)


def test_recommendation_groups():
    system = SupplyDemandBalanceSystem(None,None)
    results = sum([system.calculate_balance("Rice",1,1,supply) for supply in (0,1e6,2e6)], [])
    grouped = system.generate_recommendations(results)
    assert all(len(grouped[key]) == 1 for key in ("increase_cultivation", "maintain_current", "reduce_cultivation"))


@pytest.mark.parametrize("changes", [{"crop":"Potato"}, {"crop":"Millets"}, {"season":"zaid"},
    {"season":"rabi"}, {"year":2009}, {"year":2028}, {"year":2026.5}, {"year":True},
    {"area":0}, {"area":-1}, {"area":"Infinity"}, {"area":"NaN"}, {"production":-1}])
def test_invalid_requests(api, changes):
    assert api.post("/predict", json={**PAYLOAD, **changes}).status_code == 422


def test_annual_sugarcane_and_explicit_year(api):
    response = api.post("/confirm", json={**PAYLOAD,"crop":"Sugarcane","season":"annual","year":2024})
    assert response.status_code == 200
    with balance.SessionLocal() as db:
        row = db.query(balance.Farmer).one()
        assert row.year == 2024 and row.season.value == "annual"


def test_empty_supply_and_preview_read_only(api):
    assert api.post("/demand", json=PAYLOAD).json()["supply_forecast_T"] == 0
    assert api.post("/predict", json=PAYLOAD).json()["total_production"] == 8
    with balance.SessionLocal() as db:
        assert db.query(balance.Farmer).count() == 0


def test_idempotent_retry_conflict_and_distinct_registration(api):
    headers={"Idempotency-Key":"registration-1"}
    first=api.post("/confirm", json=PAYLOAD, headers=headers)
    assert first.status_code == 200
    assert api.post("/confirm", json=PAYLOAD, headers=headers).json() == first.json()
    assert api.post("/confirm", json={**PAYLOAD,"area":3}, headers=headers).status_code == 409
    assert api.post("/confirm", json=PAYLOAD, headers={"Idempotency-Key":"registration-2"}).status_code == 200
    with balance.SessionLocal() as db:
        assert db.query(balance.Farmer).count() == 2
        assert db.query(balance.Confirmation).count() == 2
    assert api.post("/demand", json=PAYLOAD).json()["supply_forecast_T"] == 16


def test_retry_does_not_need_loaded_models(api, monkeypatch):
    headers={"Idempotency-Key":"retry-offline"}
    first=api.post("/confirm", json=PAYLOAD, headers=headers)
    monkeypatch.setattr(balance.spm,"model",None)
    monkeypatch.setattr(balance.dpm,"demand_model",None)
    assert api.post("/confirm", json=PAYLOAD, headers=headers).json() == first.json()


@pytest.mark.parametrize("key", ["", "  ", "x"*129])
def test_invalid_idempotency_keys(api,key):
    assert api.post("/confirm",json=PAYLOAD,headers={"Idempotency-Key":key}).status_code == 422


@pytest.mark.parametrize("value", [-1, math.nan, math.inf])
def test_invalid_predictions_are_service_errors(api, value):
    balance.spm.predict_yield.return_value=value
    assert api.post("/confirm",json=PAYLOAD).status_code == 503
    with balance.SessionLocal() as db:
        assert db.query(balance.Farmer).count() == 0
    balance.dpm.predict_row.return_value=value
    assert api.post("/demand",json=PAYLOAD).status_code == 503


def test_readiness_and_liveness(api,monkeypatch):
    assert api.get("/ready").status_code == 200
    monkeypatch.setattr(balance.dpm,"scaler",None)
    assert api.get("/ready").status_code == 503
    assert api.head("/ready").status_code == 503
    assert api.get("/health").status_code == 200
    assert api.head("/health").status_code == 200


def test_database_failure_is_sanitized(api,monkeypatch):
    def fail():
        raise OperationalError("secret-query", {}, Exception("secret-password"))
    monkeypatch.setattr(balance,"SessionLocal",fail)
    for path in ("/confirm","/predict","/demand"):
        response=api.post(path,json=PAYLOAD)
        assert response.status_code == 503
        assert "secret" not in response.text
    assert api.get("/ready").status_code == 503


def test_failed_commit_rolls_back(api,monkeypatch):
    original=balance.SessionLocal
    def failing_session():
        session=original()
        session.commit=Mock(side_effect=OperationalError("",{},Exception("secret")))
        return session
    monkeypatch.setattr(balance,"SessionLocal",failing_session)
    assert api.post("/confirm",json=PAYLOAD,headers={"Idempotency-Key":"fail"}).status_code == 503
    with original() as db:
        assert db.query(balance.Farmer).count() == 0
        assert db.query(balance.Confirmation).count() == 0


def test_concurrent_duplicate_confirmation(api,monkeypatch,tmp_path):
    engine=create_engine("sqlite:///"+str(tmp_path/"concurrency.db"),connect_args={"check_same_thread":False,"timeout":20})
    balance.Base.metadata.create_all(engine)
    monkeypatch.setattr(balance,"SessionLocal",sessionmaker(bind=engine))
    barrier=Barrier(2)
    thread_state=local()
    original=balance.replay_confirmation
    def synchronized_read(db,key_hash,payload_hash):
        result=original(db,key_hash,payload_hash)
        if not getattr(thread_state,"checked",False):
            thread_state.checked=True
            barrier.wait(timeout=10)
        return result
    monkeypatch.setattr(balance,"replay_confirmation",synchronized_read)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses=list(pool.map(lambda _: balance.confirm(Request(**PAYLOAD),"same-concurrent-key"),range(2)))
        assert responses[0] == responses[1]
        with balance.SessionLocal() as db:
            assert db.query(balance.Farmer).count() == 1
            assert db.query(balance.Confirmation).count() == 1
    finally:
        engine.dispose()


def test_startup_failure_does_not_train_or_leak_secrets(api,monkeypatch,caplog):
    monkeypatch.setattr(balance.Base.metadata,"create_all",Mock(side_effect=OperationalError("secret",{},Exception("secret-password"))))
    demand_load=Mock(side_effect=FileNotFoundError("secret-path"))
    supply_load=Mock(side_effect=ValueError("secret-artifact"))
    monkeypatch.setattr(balance.dpm,"load",demand_load)
    monkeypatch.setattr(balance.spm,"load",supply_load)
    REAL_INITIALIZE()
    assert not balance.database_initialized
    assert not balance.demand_ready() and not balance.supply_ready()
    assert demand_load.call_count == supply_load.call_count == 1
    assert "secret" not in caplog.text
    assert api.get("/health").status_code == 200
    assert api.get("/ready").status_code == 503


def test_year_filter(api):
    for year in (2024,2026):
        assert api.post("/confirm",json={**PAYLOAD,"year":year}).status_code == 200
    assert api.post("/demand",json={**PAYLOAD,"year":2024}).json()["supply_forecast_T"] == 8
    assert api.post("/demand",json={**PAYLOAD,"year":2025}).json()["supply_forecast_T"] == 0


def test_supply_model_rejects_unknown_reference_categories():
    from app.models.supply_model import CropYieldPredictionModel
    model=CropYieldPredictionModel()
    model.feature_cols=["crop_Rice","season_Kharif","year"]
    with pytest.raises(ValueError):
        model._default_feature_row("Potato","kharif",2026)
    with pytest.raises(ValueError):
        model._default_feature_row("Rice","zaid",2026)
    row=model._default_feature_row("Rice","kharif",2026)
    assert row.iloc[0]["crop_Rice"] == 1
    assert row.iloc[0]["season_Kharif"] == 1


def test_startup_success_loads_once_without_training(api,monkeypatch):
    def load_demand():
        balance.dpm.demand_model=object()
        balance.dpm.scaler=object()
        balance.dpm.feature_cols=["year"]
        balance.dpm.crop_encoder=object()
    def load_supply():
        balance.spm.model=object()
        balance.spm.scaler=object()
        balance.spm.feature_cols=["year"]
    demand_load=Mock(side_effect=load_demand)
    supply_load=Mock(side_effect=load_supply)
    monkeypatch.setattr(balance.dpm,"load",demand_load)
    monkeypatch.setattr(balance.spm,"load",supply_load)
    REAL_INITIALIZE()
    assert demand_load.call_count == supply_load.call_count == 1
    assert balance.readiness() == {"database":True,"demand_model":True,"supply_model":True}


def test_existing_farmer_table_upgrade_preserves_rows(api,monkeypatch,tmp_path):
    engine=create_engine("sqlite:///"+str(tmp_path/"legacy.db"))
    balance.Farmer.__table__.create(engine)
    sessions=sessionmaker(bind=engine)
    with sessions() as db:
        db.add(balance.Farmer(crop="Rice",season="kharif",year=2024,production=10))
        db.commit()
    try:
        balance.Base.metadata.create_all(engine)
        with sessions() as db:
            assert db.query(balance.Farmer).one().production == 10
            assert db.query(balance.Confirmation).count() == 0
    finally:
        engine.dispose()
