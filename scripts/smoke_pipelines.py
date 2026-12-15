"""Opt-in smoke check of trusted versioned artifacts against an isolated SQLite API."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DATABASE_URL"] = "sqlite://"

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from app.main import app
from app.routers import balance
from app.utils.schema import SUPPORTED_SEASONS


def main(report_path=None):
    balance.engine = create_engine("sqlite://", connect_args={"check_same_thread":False}, poolclass=StaticPool)
    balance.SessionLocal = sessionmaker(bind=balance.engine)
    report = {"database":"isolated in-memory SQLite", "remote_database_accessed":False,
              "models":"Locally generated version-2 pipelines; hashes and versions verified by loader",
              "prediction_year":2026, "scenarios":[], "performance_benchmark":False}
    with TestClient(app) as client:
        readiness=client.get("/ready")
        assert readiness.status_code == 200, readiness.text
        report["readiness"]=readiness.json()
        for crop,season in SUPPORTED_SEASONS.items():
            payload={"crop":crop,"season":season,"year":2026,"area":2}
            preview=client.post("/predict",json=payload)
            demand=client.post("/demand",json=payload)
            assert preview.status_code == demand.status_code == 200
            assert demand.json()["supply_forecast_T"] == 0
            report["scenarios"].append({"input":payload,"production_tonnes":preview.json()["total_production"],
                "requirement_MT":demand.json()["demand_forecast_MT"],"status":preview.status_code})
        with balance.SessionLocal() as db:
            assert db.query(balance.Farmer).count()==0
        simulation_payload={"area":10,"year":2026,"scenarios":[
            {"crop":crop,"season":season} for crop,season in SUPPORTED_SEASONS.items()]}
        simulation=client.post("/simulate",json=simulation_payload)
        assert simulation.status_code==200,simulation.text
        assert len(simulation.json()["scenarios"])==len(SUPPORTED_SEASONS)
        with balance.SessionLocal() as db:
            assert db.query(balance.Farmer).count()==0
            assert db.query(balance.Confirmation).count()==0
        example_payload={"area":10,"year":2026,"scenarios":[
            {"crop":"Wheat","season":"rabi"},{"crop":"Maize","season":"kharif"},
            {"crop":"Rice","season":"kharif"}]}
        example=client.post("/simulate",json=example_payload)
        assert example.status_code==200
        report["simulation_scenarios_verified"]=len(simulation.json()["scenarios"])
        report["simulation_did_not_create_records"]=True
        report["simulation_example"]={"request":example_payload,"response":example.json()}
        payload={"crop":"Rice","season":"kharif","year":2026,"area":2}
        headers={"Idempotency-Key":"phase2-local-smoke"}
        first=client.post("/confirm",json=payload,headers=headers)
        second=client.post("/confirm",json=payload,headers=headers)
        assert first.status_code==second.status_code==200
        assert first.json()==second.json()
        with balance.SessionLocal() as db:
            assert db.query(balance.Farmer).count()==1
        report["read_only_previews_verified"]=True
        report["confirmation_retry_verified"]=True
    destination=Path(report_path) if report_path else ROOT/"reports/api_smoke.json"
    destination.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(f"Verified readiness, {len(report['scenarios'])} crop scenarios, simulation without writes, and confirmation retry on isolated SQLite.")


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--report",type=Path)
    main(parser.parse_args().report)
