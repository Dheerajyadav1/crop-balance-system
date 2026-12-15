"""Estimated requirement, not verified market demand."""
from pathlib import Path
import pandas as pd
from app.models.pipeline import FittedCropModel, prepare_frame

MODEL_PATH = Path(__file__).resolve().parents[1] / "persisted_models" / "demand.pkl"


class DemandPredictionModel(FittedCropModel):
    task = "demand"
    default_path = MODEL_PATH

    def prepare_demand_features(self, df):
        return prepare_frame(df, self.task)

    def predict_row(self, row):
        return float(self.predict_frame(pd.DataFrame([row]))[0])
