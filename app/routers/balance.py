from fastapi import APIRouter, HTTPException
from app.utils.schema import Request, SeasonEnum, DemandRequest
from app.models.demand_model import DemandPredictionModel
from app.models.supply_model import CropYieldPredictionModel
from app.models.balance_system import SupplyDemandBalanceSystem
from sqlalchemy import create_engine, Column, Integer, String, Float, Enum, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime

router = APIRouter()

# ----------------------------------------------------------------------
# 🗄️ Database Configuration
# ----------------------------------------------------------------------
DATABASE_URL = (
    "postgresql+psycopg2://neondb_owner:"
    "npg_nyYXfN5qaMG0@ep-bold-morning-adlow3e3-pooler.c-2.us-east-1.aws.neon.tech/"
    "kisanmitra?sslmode=require"
)

engine = create_engine(DATABASE_URL, echo=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# ----------------------------------------------------------------------
# 📅 Current Year
# ----------------------------------------------------------------------
now = datetime.datetime.now()
year = now.year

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


Base.metadata.create_all(bind=engine)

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

try:
    dpm.load()
except Exception:
    pass

try:
    spm.load()
except Exception:
    pass

# ----------------------------------------------------------------------
# 🔮 /predict — Predict demand & supply, save to DB, return balance
# ----------------------------------------------------------------------
@router.post("/predict")
def predict(payload: Request):
    """
    Predicts demand (in MT) and supply (in tonnes).
    Schema remains unchanged.
    """
    # --- Demand ---
    if dpm.feature_cols is None:
        raise HTTPException(status_code=500, detail="Demand model not loaded. Train first.")

    features = {}
    for col in dpm.feature_cols:
        if col == "crop_encoded":
            try:
                features[col] = int(dpm.crop_encoder.transform([payload.crop])[0])  # type: ignore
            except Exception:
                features[col] = 0
        else:
            val = getattr(payload, col, None)
            if val is None:
                defaults = {
                    "temp": 25.0,
                    "rainfall": 800.0,
                    "irrigation": 52.3,
                    "year": year,
                    "season": payload.season,
                }
                val = defaults.get(col, 0.0)
            features[col] = val

    # Demand in million tonnes (MT)
    demand_pred_MT = dpm.predict_row(features)

    # --- Supply ---
    if spm.feature_cols is None:
        raise HTTPException(status_code=500, detail="Supply model not loaded. Train first.")

    # Supply in tonnes (yield × area)
    pred_supply_tonnes = spm.predict_yield(payload.crop, payload.season.value, year, custom_defaults) * payload.area

    # Get existing supply in tonnes from DB
    db = SessionLocal()
    existing_supply_tonnes = db.execute(
        text("SELECT SUM(production) FROM farmers WHERE crop = :crop AND season = :season"),
        {"crop": payload.crop, "season": payload.season.value},
    ).scalar() or 0.0
    db.close()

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
    if dpm.feature_cols is None:
        raise HTTPException(status_code=500, detail="Demand model not loaded. Train first.")

    features = {}
    for col in dpm.feature_cols:
        if col == "crop_encoded":
            try:
                features[col] = int(dpm.crop_encoder.transform([payload.crop])[0])  # type: ignore
            except Exception:
                features[col] = 0
        elif col == "year":
            features[col] = year
        else:
            features[col] = 0.0

    demand_pred_MT = dpm.predict_row(features)

    db = SessionLocal()
    supply_pred_tonnes = db.execute(
        text("SELECT SUM(production) FROM farmers WHERE crop = :crop AND season = :season"),
        {"crop": payload.crop, "season": payload.season.value},
    ).scalar() or 0.0
    db.close()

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
    finally:
        db.close()
