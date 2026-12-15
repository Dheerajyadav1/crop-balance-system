"""Simulation contract and read-only integration checks on isolated SQLite."""
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.routers import balance
from app.models.balance_system import SupplyDemandBalanceSystem
from app.services.scenarios import evaluate_scenario
from app.utils.schema import SUPPORTED_SEASONS


PAYLOAD = {"area":10,"year":2026,"scenarios":[
    {"crop":"Wheat","season":"rabi"}, {"crop":"Maize","season":"kharif"},
    {"crop":"Rice","season":"kharif"}]}


@pytest.fixture
def simulation_api(monkeypatch):
    engine=create_engine("sqlite://",connect_args={"check_same_thread":False},poolclass=StaticPool)
    balance.Base.metadata.create_all(engine)
    sessions=sessionmaker(bind=engine)
    monkeypatch.setattr(balance,"engine",engine)
    monkeypatch.setattr(balance,"SessionLocal",sessions)
    monkeypatch.setattr(balance,"initialize_resources",lambda:None)
    monkeypatch.setattr(balance,"current_year",Mock(return_value=2026))
    for model in (balance.dpm,balance.spm):
        monkeypatch.setattr(model,"pipeline",object())
        monkeypatch.setattr(model,"metadata",{"categories":{"crop":list(SUPPORTED_SEASONS)}})
        monkeypatch.setattr(model,"feature_cols",["crop","year"])
    monkeypatch.setattr(balance.dpm,"predict_row",Mock(side_effect=lambda row:{"Rice":1.,"Maize":2.,"Wheat":3.}.get(row['crop'],1.)))
    monkeypatch.setattr(balance.spm,"predict_yield",Mock(side_effect=lambda crop,season,year:{"Rice":4.,"Maize":3.,"Wheat":5.}.get(crop,2.)))
    with sessions() as db:
        db.add_all([
            balance.Farmer(crop="Rice",season="kharif",year=2026,production=7.),
            balance.Farmer(crop="Rice",season="kharif",year=2026,production=3.),
            balance.Farmer(crop="Rice",season="rabi",year=2026,production=999.),
            balance.Farmer(crop="Rice",season="kharif",year=2025,production=888.),
            balance.Farmer(crop="Cotton",season="kharif",year=2026,production=777.),
        ])
        db.commit()
    with TestClient(app) as client:
        yield client
    engine.dispose()


def snapshot():
    with balance.SessionLocal() as db:
        farmers=[tuple(getattr(row,col.name) for col in balance.Farmer.__table__.columns)
                 for row in db.query(balance.Farmer).order_by(balance.Farmer.id)]
        confirmations=[(row.key_hash,row.payload_hash,row.farmer_id) for row in db.query(balance.Confirmation)]
        return farmers,confirmations


def test_mixed_season_comparison_consistent_with_preview(simulation_api):
    before=snapshot()
    response=simulation_api.post("/simulate",json=PAYLOAD)
    assert response.status_code==200,response.text
    body=response.json()
    assert [row['crop'] for row in body['scenarios']]==['Wheat','Maize','Rice']
    assert body['ranked'] is False and body['comparison_mode']=='independent_alternatives'
    assert 'unknown' in body['supply_scope']
    assert body['scenarios'][2]['existing_registered_supply_T']==10
    assert body['scenarios'][2]['predicted_yield_T_per_ha']==4
    assert body['scenarios'][2]['estimated_production_T']==40
    assert body['scenarios'][2]['projected_total_supply_T']==50
    for scenario in body['scenarios']:
        assert scenario['area_hectares']==10
        single=simulation_api.post('/predict',json={'area':10,'year':2026,'crop':scenario['crop'],'season':scenario['season']}).json()
        assert single['total_production']==scenario['projected_total_supply_T']
        assert single['status'][0]['balance_ratio']==scenario['supply_demand_ratio']
        assert single['status'][0]['classification']==scenario['classification']
        assert single['status'][0]['action']==scenario['recommendation']
        assert scenario['supply_demand_ratio']==pytest.approx(scenario['projected_total_supply_T']/1e6/scenario['requirement_forecast_MT'])
    assert snapshot()==before


def test_simulation_issues_one_select_and_no_writes(simulation_api):
    statements=[]
    def read_only(conn,cursor,statement,parameters,context,executemany):
        statements.append(statement)
        assert statement.lstrip().upper().startswith('SELECT'),statement
    def forbid_commit(session):
        raise AssertionError('Simulation must not commit')
    event.listen(balance.engine,'before_cursor_execute',read_only)
    event.listen(balance.SessionLocal.class_,'before_commit',forbid_commit)
    try:
        assert simulation_api.post('/simulate',json=PAYLOAD).status_code==200
    finally:
        event.remove(balance.engine,'before_cursor_execute',read_only)
        event.remove(balance.SessionLocal.class_,'before_commit',forbid_commit)
    assert len(statements)==1


@pytest.mark.parametrize('changes',[
    {'area':0},{'area':-1},{'area':'NaN'},{'area':'Infinity'}, {'year':2009},{'year':2028},{'year':True},
    {'scenarios':[]},{'scenarios':[{'crop':'Potato','season':'kharif'}]},
    {'scenarios':[{'crop':'Wheat','season':'kharif'}]},
    {'scenarios':[{'crop':'Rice','season':'zaid'}]},
    {'scenarios':[{'crop':'Rice','season':'kharif'},{'crop':' Rice ','season':'kharif'}]},
    {'scenarios':[{'crop':'Rice','season':'kharif'}]*11},
    {'scenarios':[{'crop':'Rice','season':'kharif','year':2024}]},
    {'weather':{'temperature':25}},{'region':'Haryana'},
])
def test_invalid_simulations_rejected_without_model_work(simulation_api,changes):
    response=simulation_api.post('/simulate',json={**PAYLOAD,**changes})
    assert response.status_code==422
    balance.dpm.predict_row.assert_not_called()
    balance.spm.predict_yield.assert_not_called()


def test_all_supported_crops_and_default_year(simulation_api):
    response=simulation_api.post('/simulate',json={'area':1,'scenarios':[{'crop':crop,'season':season} for crop,season in SUPPORTED_SEASONS.items()]})
    assert response.status_code==200
    assert len(response.json()['scenarios'])==10
    assert all(row['year']==2026 for row in response.json()['scenarios'])
    balance.current_year.assert_called_once()


def test_explicit_year_and_empty_supply(simulation_api):
    response=simulation_api.post('/simulate',json={**PAYLOAD,'year':2024})
    assert response.status_code==200
    assert all(row['existing_registered_supply_T']==0 for row in response.json()['scenarios'])
    balance.current_year.assert_not_called()


def test_zero_requirement_explained_without_infinite_ratio(simulation_api):
    balance.dpm.predict_row.side_effect=None
    balance.dpm.predict_row.return_value=0.
    response=simulation_api.post('/simulate',json=PAYLOAD)
    assert response.status_code==200
    assert all(row['supply_demand_ratio'] is None and row['classification']=='supply_without_requirement' for row in response.json()['scenarios'])


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-1.])
def test_invalid_model_output_produces_no_partial_result_or_write(simulation_api,value):
    before=snapshot()
    balance.spm.predict_yield.side_effect=[4.,value,3.]
    response=simulation_api.post('/simulate',json=PAYLOAD)
    assert response.status_code==503
    assert 'scenarios' not in response.json()
    assert snapshot()==before


def test_missing_model(simulation_api,monkeypatch):
    monkeypatch.setattr(balance.spm,'pipeline',None)
    assert simulation_api.post('/simulate',json=PAYLOAD).status_code==503


def test_database_failure_sanitized(simulation_api,monkeypatch):
    monkeypatch.setattr(balance,'SessionLocal',Mock(side_effect=OperationalError('secret-query',{},Exception('secret-password'))))
    response=simulation_api.post('/simulate',json=PAYLOAD)
    assert response.status_code==503 and 'secret' not in response.text


def test_production_overflow_is_rejected(simulation_api):
    assert simulation_api.post('/simulate',json={**PAYLOAD,'area':1e308}).status_code==503


def test_openapi_documents_request_and_response(simulation_api):
    schema=simulation_api.get('/openapi.json').json()
    ids=[operation['operationId'] for path in schema['paths'].values() for operation in path.values()]
    assert len(ids)==len(set(ids))
    route=schema['paths']['/simulate']['post']
    assert route['requestBody']['content']['application/json']['schema']['$ref'].endswith('SimulationRequest')
    assert route['responses']['200']['content']['application/json']['schema']['$ref'].endswith('SimulationResponse')


def test_service_preserves_full_precision_and_reuses_balance():
    system=SupplyDemandBalanceSystem(None,None)
    details,legacy=evaluate_scenario('Rice','kharif',2026,3,0.00001,2.5,1.25,system)
    assert details['projected_total_supply_T']==8.75
    assert details['supply_demand_ratio']==pytest.approx(.875)
    assert details['requirement_forecast_MT']==.00001
    assert legacy[0]['demand_forecast_MT']==0.0  # Legacy display rounding is unchanged.
    assert details['classification']=='slightly_below'
