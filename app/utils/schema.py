from enum import Enum

from pydantic import BaseModel, Field, ConfigDict


class SeasonEnum(str, Enum):
    kharif = "kharif"
    rabi = "rabi"
    zaid = "zaid"


class DemandRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False)

    crop: str = Field(min_length=1, max_length=100)
    season: SeasonEnum


class Request(DemandRequest):
    area: float = Field(gt=0)
    production: float = Field(default=0.0, ge=0)
