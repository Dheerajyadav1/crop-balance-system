from fastapi import APIRouter, HTTPException
from app.utils.schema import Request, SeasonEnum, DemandRequest
from app.models.demand_model import DemandPredictionModel
from app.models.supply_model import CropYieldPredictionModel
from app.models.balance_system import SupplyDemandBalanceSystem
from sqlalchemy import create_engine, Column, Integer, String, Float, Enum, func
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime

router = APIRouter()

# ----------------------------------------------------------------------
# 🗄️ Database Configuration
# ----------------------------------------------------------------------
import os
import logging

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./crop_balance.db")
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite:") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# ----------------------------------------------------------------------
# 📅 Current Year
# ----------------------------------------------------------------------
def current_year():
    return datetime.date.today().year

# ----------------------------------------------------------------------
# 👨‍🌾 Farmer Table
# ----------------------------------------------------------------------
class Farmer(Base):
    __tablename__ = "farmers"

    id = Column(Integer, primary_key=True, index=True)
    year = Column(Integer, index=True)
    area = Column(Float)
    production = Column(Float)  # in tonnes
    yield_per_ha = Column(Float)
    irrigation = Column(Float)
    crop = Column(String, index=True)
    season = Column(Enum(SeasonEnum), index=True)




# ----------------------------------------------------------------------
# 🌾 Default values for supply model
# ----------------------------------------------------------------------
custom_defaults = {
    "avg_rainfall_mm": 900,
    "avg_temp_C": 27,
    "soil_ph": 6.5,
    "nitrogen_kg_ha": 150,
    "phosphorus_kg_ha": 50,
    "potassium_kg_ha": 80,
    "fertilizer_used_kg_ha": 120,
    "irrigation_pct": 60,
    "rainy_days": 55,
}

# ----------------------------------------------------------------------
# 🤖 Load models once
# ----------------------------------------------------------------------
dpm = DemandPredictionModel()
spm = CropYieldPredictionModel()
sdbs = SupplyDemandBalanceSystem(demand_model=dpm, supply_model=spm)

def initialize_resources():
    """Initialize storage and load models after optional startup training."""
    Base.metadata.create_all(bind=engine)
    for model in (dpm, spm):
        try:
            model.load()
        except Exception:
            logging.getLogger(__name__).exception("Could not load %s", type(model).__name__)


def demand_features(crop, year):
    if dpm.feature_cols is None or dpm.crop_encoder is None:
        raise HTTPException(status_code=503, detail="Demand model unavailable. Train models first.")
    try:
        encoded = int(dpm.crop_encoder.transform([crop])[0])
    except ValueError:
        raise HTTPException(status_code=422, detail="Unsupported crop for demand prediction.")
    defaults = {
        "year": year, "temp": 25.0, "rainfall": 800.0, "irrigation": 52.3,
        "population_growth": (year - 2009) * 0.012,
        "urbanization_rate": 35 + (year - 2009) * 0.5,
        "gdp_per_capita": 1500 + (year - 2009) * 120,
        "inflation_rate": 5.0, "export_demand": 1.1,
        "season_kharif": int(crop in ["Rice", "Maize", "Cotton", "Sugarcane"]),
        "season_rabi": int(crop in ["Wheat", "Gram", "Rapeseed & Mustard"]),
        "crop_encoded": encoded,
    }
    return {col: defaults[col] for col in dpm.feature_cols}


def require_supply_model():
    if spm.feature_cols is None:
        raise HTTPException(status_code=503, detail="Supply model unavailable. Train models first.")


def existing_supply(crop, season, year):
    with SessionLocal() as db:
        return db.query(func.coalesce(func.sum(Farmer.production), 0.0)).filter(
            Farmer.crop == crop, Farmer.season == season, Farmer.year == year
        ).scalar()

# ----------------------------------------------------------------------
# 🔮 /predict — Predict demand & supply, save to DB, return balance
# ----------------------------------------------------------------------
@router.post("/predict")
def predict(payload: Request):
    """
    Predicts demand (in million tonnes) and supply (in tonnes).
    Schema remains unchanged.
    """
    year = current_year()
    demand_pred_MT = dpm.predict_row(demand_features(payload.crop, year))
    require_supply_model()
    pred_supply_tonnes = spm.predict_yield(payload.crop, payload.season.value, year, custom_defaults) * payload.area
    existing_supply_tonnes = existing_supply(payload.crop, payload.season, year)

    # Total supply in tonnes
    total_supply_tonnes = existing_supply_tonnes + pred_supply_tonnes

    # Balance system (uses MT internally)
    balance_result = sdbs.calculate_balance(payload.crop, payload.area, demand_pred_MT, total_supply_tonnes)

    # ✅ Keep schema unchanged
    return {
        "status": balance_result,
        "total_production": total_supply_tonnes  # in tonnes
    }


# ----------------------------------------------------------------------
# 📊 /demand — Predict Demand Only
# ----------------------------------------------------------------------
@router.post("/demand")
def demand(payload: DemandRequest):
    """
    Predict demand (MT) and fetch existing supply (tonnes).
    Schema unchanged.
    """
    year = current_year()
    demand_pred_MT = dpm.predict_row(demand_features(payload.crop, year))
    supply_pred_tonnes = existing_supply(payload.crop, payload.season, year)

    # ✅ Schema unchanged
    return {
        "crop": payload.crop,
        "season": payload.season.value,
        "demand_forecast_MT": round(demand_pred_MT, 3),
        "supply_forecast_T": round(supply_pred_tonnes, 3)  # display in tonnes
    }


# ----------------------------------------------------------------------
# ✅ /confirm — Confirm Farmer Entry (store in tonnes)
# ----------------------------------------------------------------------
@router.post("/confirm")
def confirm(payload: Request):
    """
    Confirms a farmer’s record and saves supply prediction in tonnes.
    Schema unchanged.
    """
    # Predict yield × area = tonnes
    year = current_year()
    require_supply_model()
    demand_features(payload.crop, year)
    supply_pred_tonnes = spm.predict_yield(payload.crop, payload.season.value, year, custom_defaults) * payload.area

    db = SessionLocal()
    try:
        new_farmer = Farmer(
            year=year,
            area=payload.area,
            production=supply_pred_tonnes,  # stored in tonnes
            yield_per_ha=supply_pred_tonnes / payload.area if payload.area else 0.0,
            irrigation=custom_defaults.get("irrigation_pct", 0.0),
            crop=payload.crop,
            season=payload.season,
        )
        db.add(new_farmer)
        db.commit()
        db.refresh(new_farmer)

        # ✅ Schema unchanged
        return {
            "message": "Farmer confirmed and saved!",
            "farmer_id": new_farmer.id,
            "production": supply_pred_tonnes  # in tonnes
        }
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
