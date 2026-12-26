import logging
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from api.services.predictor import (
    ModelCompatibilityError,
    RaceNotFoundError,
    get_available_races,
    run_ensemble_prediction,
    run_single_model_prediction,
)
from api.services.race_replay import (
    ReplayDataUnavailable,
    ReplayNotFoundError,
    get_replay_races,
    get_replay_state,
)
from api.services.s1_simulation import (
    PitStop,
    SimulationInputError,
    simulate_replay_s1,
)

logger = logging.getLogger(__name__)
app = FastAPI(title="F1 Race Winner Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "http://127.0.0.1:3001",
        "http://localhost:3001",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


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


@app.exception_handler(RaceNotFoundError)
@app.exception_handler(ReplayNotFoundError)
async def race_not_found(request: Request, error: ValueError):
    return JSONResponse(status_code=404, content={"detail": str(error)})


@app.exception_handler(FileNotFoundError)
@app.exception_handler(ModelCompatibilityError)
@app.exception_handler(ReplayDataUnavailable)
async def artifact_unavailable(request: Request, error: Exception):
    logger.error("Prediction artifact unavailable for %s", request.url.path, exc_info=error)
    return JSONResponse(status_code=503, content={"detail": "Required race data or models are unavailable."})


@app.exception_handler(SimulationInputError)
async def simulation_input_invalid(request: Request, error: SimulationInputError):
    return JSONResponse(status_code=422, content={"detail": str(error)})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/races")
def races():
    return {"races": get_available_races()}


@app.get("/replay/races")
def replay_races():
    return {"races": get_replay_races()}


@app.get("/replay/state")
def replay_state(
    year: int,
    event: str,
    lap: int,
    round_number: int | None = None,
):
    return get_replay_state(year, event, lap, round_number)


@app.post("/simulate/s1")
def simulate_s1_route(payload: S1SimulationRequest):
    pit_plan: dict[str, list[PitStop]] = {}
    for stop in payload.pit_stops:
        pit_plan.setdefault(stop.driver_id, []).append(PitStop(
            lap=stop.lap,
            loss_s=stop.loss_s,
            compound=stop.compound,
            pace_delta_s=stop.pace_delta_s,
            degradation_s_per_lap=stop.degradation_s_per_lap,
        ))
    return simulate_replay_s1(
        year=payload.year,
        event=payload.event,
        lap=payload.lap,
        round_number=payload.round_number,
        seed=payload.seed,
        samples=payload.samples,
        stale_state_policy="current_only" if payload.field_scope == "current_only" else "reject",
        pit_plan=pit_plan,
        profile_adjustments=payload.profile_adjustments,
    )


@app.post("/predict/ensemble")
def predict_ensemble(payload: RaceRequest):
    return run_ensemble_prediction(payload.year, payload.event)


@app.post("/predict/single-model")
def predict_single_model(payload: SingleModelRequest):
    return run_single_model_prediction(payload.year, payload.event, payload.model)
