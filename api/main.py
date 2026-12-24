import logging
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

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


@app.post("/predict/ensemble")
def predict_ensemble(payload: RaceRequest):
    return run_ensemble_prediction(payload.year, payload.event)


@app.post("/predict/single-model")
def predict_single_model(payload: SingleModelRequest):
    return run_single_model_prediction(payload.year, payload.event, payload.model)
