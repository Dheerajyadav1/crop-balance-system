"""Crop endpoints and local/PostgreSQL persistence."""
import datetime
import hashlib
import json
import logging
import math
import os

from fastapi import APIRouter, Header, HTTPException
from sqlalchemy import Column, Enum, Float, ForeignKey, Integer, String, create_engine, func, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import declarative_base, sessionmaker

from app.models.balance_system import SupplyDemandBalanceSystem
from app.models.demand_model import DemandPredictionModel
from app.models.supply_model import CropYieldPredictionModel
from app.utils.schema import DemandRequest, Request, SeasonEnum

router = APIRouter()
logger = logging.getLogger(__name__)
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./crop_balance.db")
engine = create_engine(DATABASE_URL, pool_pre_ping=True, hide_parameters=True,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite:") else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
database_initialized = False


class Farmer(Base):
    __tablename__ = "farmers"
    id = Column(Integer, primary_key=True, index=True)
    year = Column(Integer, index=True)
    area = Column(Float)
    production = Column(Float)
    yield_per_ha = Column(Float)
    irrigation = Column(Float)
    crop = Column(String, index=True)
    season = Column(Enum(SeasonEnum), index=True)


class Confirmation(Base):
    """Separate table avoids modifying existing farmer rows; insert is atomic with farmer."""
    __tablename__ = "confirmation_requests"
    key_hash = Column(String(64), primary_key=True)
    payload_hash = Column(String(64), nullable=False)
    farmer_id = Column(Integer, ForeignKey("farmers.id"), nullable=False, unique=True)


custom_defaults = {"avg_rainfall_mm": 900, "avg_temp_C": 27, "soil_ph": 6.5,
    "nitrogen_kg_ha": 150, "phosphorus_kg_ha": 50, "potassium_kg_ha": 80,
    "fertilizer_used_kg_ha": 120, "irrigation_pct": 60, "rainy_days": 55}
dpm = DemandPredictionModel()
spm = CropYieldPredictionModel()
sdbs = SupplyDemandBalanceSystem(dpm, spm)


def current_year():
    return datetime.date.today().year


def demand_ready():
    return all(getattr(dpm, key, None) is not None for key in
               ("demand_model", "scaler", "feature_cols", "crop_encoder"))


def supply_ready():
    return all(getattr(spm, key, None) is not None for key in ("model", "scaler", "feature_cols"))


def initialize_resources():
    """Never train on startup. Fail closed on missing/corrupt model artifacts."""
    global database_initialized
    database_initialized = False
    try:
        Base.metadata.create_all(bind=engine)
        database_initialized = True
    except SQLAlchemyError:
        logger.error("Database initialization failed; check configuration and schema migrations.")
    for model, fields in ((dpm, ("demand_model", "scaler", "feature_cols", "crop_encoder")),
                          (spm, ("model", "scaler", "feature_cols", "feature_means"))):
        for field in fields:
            setattr(model, field, None)
        try:
            model.load()
        except Exception:
            for field in fields:
                setattr(model, field, None)
            # Do not include exception text, connection URLs, or serialized values in logs.
            logger.error("%s unavailable; run python train_models.py with trusted data/artifacts.", type(model).__name__)


def readiness():
    database_ok = False
    if database_initialized:
        try:
            with SessionLocal() as db:
                db.execute(text("SELECT 1"))
            database_ok = True
        except SQLAlchemyError:
            pass
    return {"database": database_ok, "demand_model": demand_ready(), "supply_model": supply_ready()}


def demand_features(crop, year):
    if not demand_ready():
        raise HTTPException(503, "Demand model unavailable. Run python train_models.py and restart.")
    try:
        encoded = int(dpm.crop_encoder.transform([crop])[0])
    except ValueError:
        raise HTTPException(422, "Crop unsupported by the loaded demand model.") from None
    defaults = {"year": year, "temp": 25.0, "rainfall": 800.0, "irrigation": 52.3,
        "population_growth": (year - 2009) * .012, "urbanization_rate": 35 + (year - 2009) * .5,
        "gdp_per_capita": 1500 + (year - 2009) * 120, "inflation_rate": 5.0, "export_demand": 1.1,
        "season_kharif": int(crop in ["Rice", "Maize", "Cotton", "Sugarcane"]),
        "season_rabi": int(crop in ["Wheat", "Gram", "Rapeseed & Mustard"]), "crop_encoded": encoded}
    try:
        return {col: defaults[col] for col in dpm.feature_cols}
    except KeyError:
        raise HTTPException(503, "Demand model feature contract is incompatible. Retrain the model.") from None


def require_supply_model():
    if not supply_ready():
        raise HTTPException(503, "Supply model unavailable. Run python train_models.py and restart.")


def checked_estimate(value):
    if not math.isfinite(value) or value < 0:
        raise HTTPException(503, "Prediction or stored production is not finite and nonnegative.")
    return value


def demand_estimate(crop, year):
    features = demand_features(crop, year)
    try:
        return checked_estimate(dpm.predict_row(features))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, "Demand inference failed. Check model compatibility.") from None


def production_estimate(payload, year):
    require_supply_model()
    try:
        predicted_yield = checked_estimate(spm.predict_yield(payload.crop, payload.season.value, year, custom_defaults))
        return checked_estimate(predicted_yield * payload.area)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, "Yield inference failed. Check model compatibility.") from None


def existing_supply(crop, season, year):
    try:
        with SessionLocal() as db:
            return checked_estimate(db.query(func.coalesce(func.sum(Farmer.production), 0.0)).filter(
                Farmer.crop == crop, Farmer.season == season, Farmer.year == year).scalar())
    except SQLAlchemyError:
        raise HTTPException(503, "Database unavailable. Please retry later.") from None


@router.post("/predict")
def predict(payload: Request):
    """Read-only preview; requirement MT versus registered production tonnes."""
    year = payload.year if payload.year is not None else current_year()
    requirement = demand_estimate(payload.crop, year)
    production = production_estimate(payload, year)
    total = checked_estimate(existing_supply(payload.crop, payload.season, year) + production)
    try:
        status = sdbs.calculate_balance(payload.crop, payload.area, requirement, total)
    except ValueError:
        raise HTTPException(503, "Balance inputs are outside the supported numerical range.") from None
    return {"status": status, "total_production": total}


@router.post("/demand")
def demand(payload: DemandRequest):
    """Estimate requirement and registered supply within the selected year/season."""
    year = payload.year if payload.year is not None else current_year()
    requirement = demand_estimate(payload.crop, year)
    supply = existing_supply(payload.crop, payload.season, year)
    return {"crop": payload.crop, "season": payload.season.value,
            "demand_forecast_MT": round(requirement, 3), "supply_forecast_T": round(supply, 3)}


def confirmation_response(farmer):
    return {"message": "Farmer confirmed and saved!", "farmer_id": farmer.id, "production": farmer.production}


def replay_confirmation(db, key_hash, payload_hash):
    saved = db.get(Confirmation, key_hash)
    if saved is None:
        return None
    if saved.payload_hash != payload_hash:
        raise HTTPException(409, "Idempotency-Key was already used for a different request.")
    farmer = db.get(Farmer, saved.farmer_id)
    if farmer is None:
        raise HTTPException(503, "Saved confirmation is unavailable.")
    return confirmation_response(farmer)


@router.post("/confirm")
def confirm(payload: Request, idempotency_key: str | None = Header(default=None, min_length=1, max_length=128)):
    """Use the same Idempotency-Key for retries; distinct keys mean distinct registrations."""
    year = payload.year if payload.year is not None else current_year()
    normalized = payload.model_dump(mode="json")
    normalized["year"] = year
    payload_hash = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
    key_hash = None
    if idempotency_key is not None:
        if not idempotency_key.strip():
            raise HTTPException(422, "Idempotency-Key must not be blank.")
        key_hash = hashlib.sha256(idempotency_key.encode()).hexdigest()
    try:
        with SessionLocal() as db:
            if key_hash:
                saved = replay_confirmation(db, key_hash, payload_hash)
                if saved is not None:
                    return saved
            demand_features(payload.crop, year)
            production = production_estimate(payload, year)
            farmer = Farmer(year=year, area=payload.area, production=production,
                yield_per_ha=production / payload.area, irrigation=custom_defaults["irrigation_pct"],
                crop=payload.crop, season=payload.season)
            try:
                db.add(farmer)
                db.flush()
                if key_hash:
                    db.add(Confirmation(key_hash=key_hash, payload_hash=payload_hash, farmer_id=farmer.id))
                result = confirmation_response(farmer)
                db.commit()
                return result
            except IntegrityError:
                db.rollback()  # Also removes the losing concurrent farmer insert.
                if key_hash:
                    saved = replay_confirmation(db, key_hash, payload_hash)
                    if saved is not None:
                        return saved
                raise
            except Exception:
                db.rollback()
                raise
    except SQLAlchemyError:
        raise HTTPException(503, "Database unavailable. Please retry with the same Idempotency-Key.") from None
