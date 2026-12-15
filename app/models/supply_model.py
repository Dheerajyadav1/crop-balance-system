import os
import math
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "persisted_models", "yield.pkl")

class CropYieldPredictionModel:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_cols = None
        self.feature_means = None  # store average of features for default filling

    def prepare_yield_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepares dataset for yield prediction — cleans data, encodes categories,
        and computes defaults for missing values.
        """
        data = df.copy()

        # Drop non-numeric identifiers
        data = data.drop(columns=["state"], errors="ignore")

        # One-hot encode categorical features
        data = pd.get_dummies(data, columns=["crop", "season"], drop_first=True)

        # Fill missing with median values
        data = data.fillna(data.median(numeric_only=True))

        # Store feature means for future use in default predictions
        self.feature_means = data.mean(numeric_only=True).to_dict()

        return data

    def train_and_persist(self, df_prepared: pd.DataFrame, persist=True):
        """
        Train and persist the crop yield prediction model.
        """
        print("🌾 Training Crop Yield Prediction Model...")

        X = df_prepared.drop(columns=["yield_t_per_ha"])
        y = df_prepared["yield_t_per_ha"]
        self.feature_cols = X.columns.tolist()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scaler = scaler

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=80, max_depth=10, min_samples_split=5,
            random_state=42, n_jobs=-1
        )
        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        print(f"Train MAE: {mean_absolute_error(y_train, y_train_pred):.3f}")
        print(f"Test MAE: {mean_absolute_error(y_test, y_test_pred):.3f}")
        print(f"Test R²: {r2_score(y_test, y_test_pred):.3f}")

        self.model = model

        if persist:
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            joblib.dump({
                "model": self.model,
                "scaler": self.scaler,
                "feature_cols": self.feature_cols,
                "feature_means": self.feature_means
            }, MODEL_PATH)
            print(f"✅ Model saved to {MODEL_PATH}")

        return self.model

    def load(self):
        print(f"🔍 Looking for yield.pkl at: {MODEL_PATH}")
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Yield model not found at {MODEL_PATH}")
        obj = joblib.load(MODEL_PATH)
        self.model = obj["model"]
        self.scaler = obj["scaler"]
        self.feature_cols = obj["feature_cols"]
        self.feature_means = obj.get("feature_means", {})
        print("✅ Yield model loaded successfully.")
        return self.model


    def _default_feature_row(
        self, crop: str, season: str, year: int, custom_defaults: dict | None = None
    ) -> pd.DataFrame:
        """
        Creates a feature vector with user inputs and default averages for other parameters.
        Allows overriding defaults manually via custom_defaults.
        """
        from app.utils.schema import SUPPORTED_SEASONS
        if crop not in SUPPORTED_SEASONS or season.lower() != SUPPORTED_SEASONS[crop]:
            raise ValueError("Unsupported crop/season combination")
        # Start with average feature values (computed during training)
        row = self.feature_means.copy() if self.feature_means else {}

        # Apply manual overrides
        if custom_defaults:
            for k, v in custom_defaults.items():
                row[k] = v

        # Update year
        row["year"] = year

        # Handle one-hot encoding for crop and season
        for col in self.feature_cols:  # type: ignore
            if col.startswith("crop_"):
                row[col] = 1 if crop.casefold() == col[len("crop_"):].casefold() else 0
            elif col.startswith("season_"):
                row[col] = 1 if season.casefold() == col[len("season_"):].casefold() else 0

        # Ensure all columns exist
        missing_cols = [c for c in self.feature_cols if c not in row]  # type: ignore
        for col in missing_cols:
            row[col] = 0

        return pd.DataFrame([row], columns=self.feature_cols)


    def predict_yield(self, crop: str, season: str, year: int, custom_defaults: dict) -> float:
        """
        Predict yield (tonnes per hectare) using user-provided crop, season, and year.
        Other factors are filled with average values.
        """
        if self.model is None:
            raise ValueError("Yield model not loaded. Call load() first.")

        row_df = self._default_feature_row(crop, season, year, custom_defaults)
        X_scaled = self.scaler.transform(row_df) # type: ignore
        pred = self.model.predict(X_scaled)[0]
        if not math.isfinite(float(pred)) or pred < 0:
            raise ValueError("Model returned an invalid prediction")
        return float(pred)
