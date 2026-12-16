"""Additional high-value failure paths and benchmark accounting checks."""
import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.models.demand_model import DemandPredictionModel
from app.models.pipeline import sha256
from app.models.balance_system import SupplyDemandBalanceSystem
from app.services.scenarios import evaluate_scenario
from app.routers import balance
from scripts.benchmark_api import summarize, response_ok, workloads


def test_benchmark_counts_failures_and_percentiles():
    samples=[{'seconds':.01,'success':True,'status':200,'error':None},
             {'seconds':.03,'success':False,'status':503,'error':'HTTP_503'},
             {'seconds':.02,'success':False,'status':'exception','error':'ReadTimeout'}]
    report=summarize(samples,.1)
    assert (report['requests'],report['successful'],report['failed'])==(3,1,2)
    assert report['requests_per_second']==30
    assert report['error_rate_percent']==pytest.approx(200/3)
    assert report['latency_ms']['p50']==20
    assert report['latency_ms']['p95']==pytest.approx(29)
    assert report['latency_ms']['p99']==pytest.approx(29.8)
    assert report['status_counts']=={'200':1,'503':1,'exception':1}


def test_http_200_with_invalid_body_is_not_counted_successful():
    import httpx
    workload=workloads()[0]
    assert not response_ok(httpx.Response(200,json={'error':'failed'}),workload)
    assert not response_ok(httpx.Response(500,json={}),workload)
    assert not response_ok(httpx.Response(200,json={'status':[],'total_production':0}),workload)


def test_embedded_metadata_mismatch_fails_closed(tmp_path):
    data=pd.DataFrame([{'crop':'Rice','year':year,'optimal_requirements':float(n+1)}
                       for year in range(2018,2025) for n in range(3)])
    model=DemandPredictionModel()
    path=tmp_path/'model.pkl'
    model.train_and_persist(data,model_path=path)
    sidecar=path.with_suffix('.json')
    meta=json.loads(sidecar.read_text())
    meta['target_units']='tampered'
    sidecar.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='metadata do not match'):
        model.load(path)
    assert model.pipeline is None


@pytest.mark.parametrize('values',[(1,-1,2,3),(1,1,np.nan,3),(0,1,2,3),(1,1,2,-1)])
def test_pure_scenario_rejects_invalid_numeric_inputs(values):
    area,requirement,predicted_yield,supply=values
    with pytest.raises(ValueError):
        evaluate_scenario('Rice','kharif',2026,area,requirement,predicted_yield,supply,SupplyDemandBalanceSystem(None,None))


def test_orphaned_retry_record_returns_safe_error(monkeypatch):
    from fastapi import FastAPI
    engine=create_engine('sqlite://',connect_args={'check_same_thread':False},poolclass=StaticPool)
    balance.Base.metadata.create_all(engine)
    sessions=sessionmaker(bind=engine)
    monkeypatch.setattr(balance,'SessionLocal',sessions)
    import hashlib
    payload={'crop':'Rice','season':'kharif','area':2.,'production':0.,'year':2026}
    with sessions() as db:
        db.add(balance.Confirmation(key_hash=hashlib.sha256(b'orphan').hexdigest(),
            payload_hash=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),farmer_id=999))
        db.commit()
    app=FastAPI(); app.include_router(balance.router)
    try:
        with TestClient(app) as client:
            response=client.post('/confirm',json=payload,headers={'Idempotency-Key':'orphan'})
            assert response.status_code==503
            assert response.json()['detail']=='Saved confirmation is unavailable.'
    finally:
        engine.dispose()


@pytest.mark.parametrize('which',['demand','yield'])
def test_inference_exceptions_are_sanitized(which,monkeypatch):
    if which=='demand':
        monkeypatch.setattr(balance,'demand_features',lambda crop,year:{'crop':crop,'year':year})
        monkeypatch.setattr(balance.dpm,'predict_row',Mock(side_effect=RuntimeError('private-model-path')))
        call=lambda:balance.demand_estimate('Rice',2026)
    else:
        monkeypatch.setattr(balance,'require_supply_model',lambda:None)
        monkeypatch.setattr(balance.spm,'predict_yield',Mock(side_effect=RuntimeError('private-model-path')))
        from app.utils.schema import SeasonEnum
        call=lambda:balance.yield_estimate('Rice',SeasonEnum.kharif,2026)
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as error:
        call()
    assert error.value.status_code==503
    assert 'private' not in error.value.detail


def test_database_snapshot_releases_windows_file_handle(tmp_path):
    from contextlib import closing
    import sqlite3
    from scripts.benchmark_api import seed_database, database_snapshot
    path=tmp_path/'benchmark.db'
    seed_database(path)
    with closing(sqlite3.connect(path)) as db:
        db.execute('CREATE TABLE confirmation_requests (key_hash VARCHAR PRIMARY KEY)')
        db.commit()
    state=database_snapshot(path)
    assert len(state['farmers'])==1000 and state['confirmations']==[]
    path.unlink()  # Windows refuses this if snapshot still owns an open connection.
    assert not path.exists()
