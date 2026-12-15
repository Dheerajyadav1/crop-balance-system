"""Yield estimates using only inputs available through the current API."""
from pathlib import Path
import pandas as pd
from app.models.pipeline import FittedCropModel, prepare_frame
from app.utils.schema import SUPPORTED_SEASONS

MODEL_PATH = Path(__file__).resolve().parents[1] / "persisted_models" / "yield.pkl"


class CropYieldPredictionModel(FittedCropModel):
    task = "yield"
    default_path = MODEL_PATH

    def prepare_yield_features(self, df):
        return prepare_frame(df, self.task)

    def _default_feature_row(self, crop, season, year, custom_defaults=None):
        if crop not in SUPPORTED_SEASONS or season.lower() != SUPPORTED_SEASONS[crop]:
            raise ValueError("Unsupported crop/season combination")
        if custom_defaults:
            raise ValueError("Environmental defaults are not inputs to the current pipeline")
        return pd.DataFrame([{"crop":crop, "season":season.lower(), "year":year}])

    def predict_yield(self, crop, season, year, custom_defaults=None):
        row = self._default_feature_row(crop, season, year, custom_defaults)
        return float(self.predict_frame(row)[0])
