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


class CropSeason(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False)

    crop: str = Field(min_length=1, max_length=100)
    season: SeasonEnum

    @model_validator(mode="after")
    def supported_scenario(self):
        if self.crop not in SUPPORTED_SEASONS:
            raise ValueError("Unsupported crop. Supported crops: " + ", ".join(SUPPORTED_SEASONS))
        if self.season.value != SUPPORTED_SEASONS[self.crop]:
            raise ValueError(f"{self.crop} supports season {SUPPORTED_SEASONS[self.crop]} in the available datasets")
        return self


class DemandRequest(CropSeason):
    year: int | None = Field(default=None, ge=MIN_YEAR, le=MAX_YEAR, strict=True)

    @model_validator(mode="after")
    def supported_year(self):
        if self.year is None and not MIN_YEAR <= date.today().year <= MAX_YEAR:
            raise ValueError(f"Provide an explicit year between {MIN_YEAR} and {MAX_YEAR}")
        return self


class Request(DemandRequest):
    area: float = Field(gt=0)
    production: float = Field(default=0.0, ge=0)  # Legacy compatibility; yield determines production.


class SimulationCandidate(CropSeason):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False, extra="forbid")


class SimulationRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    area: float = Field(gt=0, description="Hectares available to each independent alternative; not divided between crops.")
    year: int | None = Field(default=None, ge=MIN_YEAR, le=MAX_YEAR, strict=True)
    scenarios: list[SimulationCandidate] = Field(min_length=1, max_length=len(SUPPORTED_SEASONS))

    @model_validator(mode="after")
    def valid_comparison(self):
        pairs = [(candidate.crop, candidate.season) for candidate in self.scenarios]
        if len(pairs) != len(set(pairs)):
            raise ValueError("Duplicate crop/season scenarios are not allowed")
        if self.year is None and not MIN_YEAR <= date.today().year <= MAX_YEAR:
            raise ValueError(f"Provide an explicit year between {MIN_YEAR} and {MAX_YEAR}")
        return self


class SimulationResult(BaseModel):
    crop: str
    season: SeasonEnum
    year: int
    area_hectares: float
    predicted_yield_T_per_ha: float
    estimated_production_T: float
    requirement_forecast_MT: float
    existing_registered_supply_T: float
    projected_total_supply_T: float
    supply_demand_ratio: float | None
    surplus_deficit_MT: float
    classification: str
    recommendation: str
    urgency: str
    explanation: str


class SimulationResponse(BaseModel):
    year: int
    area_hectares: float
    comparison_mode: str
    ranked: bool
    supply_scope: str
    limitations: list[str]
    scenarios: list[SimulationResult]
