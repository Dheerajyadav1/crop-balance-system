import os
import unittest
from unittest.mock import patch

os.environ["DATABASE_URL"] = "sqlite://"

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sklearn.preprocessing import LabelEncoder

from app.routers import balance


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        balance.Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        self.addCleanup(self.engine.dispose)
        patches = [
            patch.object(balance, "SessionLocal", self.sessions),
            patch.object(balance, "current_year", return_value=2026),
            patch.object(balance.dpm, "demand_model", object()),
            patch.object(balance.dpm, "scaler", object()),
            patch.object(balance.spm, "model", object()),
            patch.object(balance.spm, "scaler", object()),
            patch.object(balance.dpm, "feature_cols", ["year", "crop_encoded", "temp", "population_growth"]),
            patch.object(balance.dpm, "crop_encoder", LabelEncoder().fit(["Rice", "Wheat"])),
            patch.object(balance.dpm, "predict_row", return_value=1.0),
            patch.object(balance.spm, "feature_cols", ["year"]),
            patch.object(balance.spm, "predict_yield", return_value=4.0),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        app = FastAPI()
        app.include_router(balance.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.payload = {"crop": "Rice", "season": "kharif", "area": 2}

    def test_confirmation_and_current_year_totals(self):
        with self.sessions() as db:
            db.add_all([
                balance.Farmer(crop="Rice", season="kharif", year=2025, production=100),
                balance.Farmer(crop="Rice", season="rabi", year=2026, production=200),
                balance.Farmer(crop="Wheat", season="kharif", year=2026, production=300),
            ])
            db.commit()
        response = self.client.post("/confirm", json=self.payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["production"], 8)
        response = self.client.post("/demand", json=self.payload)
        self.assertEqual(response.json()["supply_forecast_T"], 8)
        response = self.client.post("/predict", json=self.payload)
        self.assertEqual(response.json()["total_production"], 16)
        with self.sessions() as db:
            self.assertEqual(db.query(balance.Farmer).count(), 4)

    def test_demand_features_consistent_between_routes(self):
        self.client.post("/demand", json=self.payload)
        demand_features = balance.dpm.predict_row.call_args.args[0]
        self.client.post("/predict", json=self.payload)
        self.assertEqual(demand_features, balance.dpm.predict_row.call_args.args[0])
        self.assertEqual(demand_features["temp"], 25)
        self.assertAlmostEqual(demand_features["population_growth"], 0.204)

    def test_invalid_inputs_and_unknown_crop(self):
        for changes in ({"area": 0}, {"area": -1}, {"crop": " "}, {"crop": "Unknown"}, {"season": "winter"}):
            with self.subTest(changes=changes):
                self.assertEqual(self.client.post("/predict", json={**self.payload, **changes}).status_code, 422)
        self.assertEqual(self.client.post("/confirm", json={**self.payload, "crop": "Unknown"}).status_code, 422)

    def test_unavailable_supply_is_service_unavailable(self):
        with patch.object(balance.spm, "feature_cols", None):
            for route in ("/predict", "/confirm"):
                self.assertEqual(self.client.post(route, json=self.payload).status_code, 503)


if __name__ == "__main__":
    unittest.main()
