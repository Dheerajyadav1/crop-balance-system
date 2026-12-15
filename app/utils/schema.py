"""Dataset-backed API vocabulary and an explicit demonstration forecast horizon."""
from datetime import date
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Intersection of both datasets; seasons observed in production_data.csv.
SUPPORTED_SEASONS = {
    "Barley": "rabi", "Cotton": "kharif", "Groundnut": "kharif",
    "Maize": "kharif", "Mustard": "rabi", "Pulses": "rabi",
    "Rice": "kharif", "Soybean": "kharif", "Sugarcane": "annual", "Wheat": "rabi",
}
MIN_YEAR = 2010
MAX_YEAR = 2027  # Latest training year (2024) plus a three-year demo horizon.


class SeasonEnum(str, Enum):
    kharif = "kharif"
    rabi = "rabi"
    zaid = "zaid"  # Retained enum label; no dataset-backed combinations yet.
    annual = "annual"


class DemandRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False)

    crop: str = Field(min_length=1, max_length=100)
    season: SeasonEnum
    year: int | None = Field(default=None, ge=MIN_YEAR, le=MAX_YEAR, strict=True)

    @model_validator(mode="after")
    def supported_scenario(self):
        if self.crop not in SUPPORTED_SEASONS:
            raise ValueError("Unsupported crop. Supported crops: " + ", ".join(SUPPORTED_SEASONS))
        if self.season.value != SUPPORTED_SEASONS[self.crop]:
            raise ValueError(f"{self.crop} supports season {SUPPORTED_SEASONS[self.crop]} in the available datasets")
        if self.year is None and not MIN_YEAR <= date.today().year <= MAX_YEAR:
            raise ValueError(f"Provide an explicit year between {MIN_YEAR} and {MAX_YEAR}")
        return self


class Request(DemandRequest):
    area: float = Field(gt=0)
    production: float = Field(default=0.0, ge=0)  # Legacy compatibility; yield determines production.
