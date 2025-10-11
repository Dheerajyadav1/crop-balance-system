import os
import sys
import pandas as pd

# Adjust import path so we can import from app/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "app")))

from app.models.demand_model import DemandPredictionModel
from app.models.supply_model import CropYieldPredictionModel

# Define data paths (inside app/data)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "app"))
DATA_PATH = os.path.join(BASE_DIR, "data", "final_data.csv")
DATA_PATH_SUPPLY = os.path.join(BASE_DIR, "data", "production_data.csv")

# Define model paths (inside app/persisted_models)
DEMAND_MODEL_PATH = os.path.join(BASE_DIR, "persisted_models", "demand.pkl")
SUPPLY_MODEL_PATH = os.path.join(BASE_DIR, "persisted_models", "yield.pkl")


def train_models_if_needed():
    """
    Train demand and supply models only if they are missing.
    This avoids retraining on every startup.
    """
    print("🔍 Checking existing persisted models...")

    dpm = DemandPredictionModel()
    spm = CropYieldPredictionModel()

    # --- Demand Model ---
    if not os.path.exists(DEMAND_MODEL_PATH):
        if not os.path.exists(DATA_PATH):
            print(f"⚠️ Data file not found at {DATA_PATH}. Skipping demand model training.")
        else:
            print("⚙️ Training Demand Prediction Model...")
            df_demand = pd.read_csv(DATA_PATH)
            df_prepared = dpm.prepare_demand_features(df_demand)
            dpm.train_and_persist(df_prepared, persist=True)
    else:
        try:
            dpm.load()
            print("✅ Demand model already exists — skipping training.")
        except Exception as e:
            print(f"⚠️ Error loading demand model: {e}")

    # --- Supply (Yield) Model ---
    if not os.path.exists(SUPPLY_MODEL_PATH):
        if not os.path.exists(DATA_PATH_SUPPLY):
            print(f"⚠️ Data file not found at {DATA_PATH_SUPPLY}. Skipping supply model training.")
        else:
            print("⚙️ Training Crop Yield Prediction Model...")
            df_supply = pd.read_csv(DATA_PATH_SUPPLY)
            df_prepared = spm.prepare_yield_features(df_supply)
            spm.train_and_persist(df_prepared, persist=True)
    else:
        try:
            spm.load()
            print("✅ Yield model already exists — skipping training.")
        except Exception as e:
            print(f"⚠️ Error loading yield model: {e}")


if __name__ == "__main__":
    print("🚀 Starting model check/training...")
    train_models_if_needed()
