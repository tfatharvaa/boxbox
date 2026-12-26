from typing import Literal

from pydantic import BaseModel, Field


class RaceRequest(BaseModel):
    year: int
    event: str


class SingleModelRequest(BaseModel):
    year: int
    event: str
    model: Literal["logreg", "hgb", "xgboost"]


class S1PitStopRequest(BaseModel):
    driver_id: str
    lap: int = Field(ge=1)
    loss_s: float = Field(gt=0)
    compound: str | None = None
    pace_delta_s: float | None = None
    degradation_s_per_lap: float | None = Field(default=None, ge=0)


class S1SimulationRequest(BaseModel):
    year: int
    event: str
    lap: int = Field(ge=1)
    round_number: int | None = None
    seed: int = 0
    field_scope: Literal["strict", "current_only"] = "strict"
    samples: int = Field(default=1_000, ge=100, le=10_000)
    pit_stops: list[S1PitStopRequest] = Field(default_factory=list)
    profile_adjustments: dict[str, dict[str, float]] = Field(default_factory=dict)
