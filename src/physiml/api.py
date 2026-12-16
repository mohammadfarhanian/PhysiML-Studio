"""Research-only prediction HTTP interface; no trained model at import-time."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from physiml.artifacts import expected_model_sha256
from physiml.features import InputError
from physiml.predictor import StrengthPredictor

app = FastAPI(title="PhysiML Studio", version="0.1.0",
              description="Research estimates only; not structural certification.")


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Never echo NaN/Infinity in a JSON error: Starlette's default error body
    # can otherwise raise a serialization error for non-standard JSON input.
    errors = [{"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
              for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


class Mix(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    cement_kg_m3: float = Field(ge=0)
    slag_kg_m3: float = Field(ge=0)
    fly_ash_kg_m3: float = Field(ge=0)
    water_kg_m3: float = Field(ge=0)
    superplasticizer_kg_m3: float = Field(ge=0)
    coarse_aggregate_kg_m3: float = Field(ge=0)
    fine_aggregate_kg_m3: float = Field(ge=0)
    age_days: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_binder(self) -> "Mix":
        if self.cement_kg_m3 + self.slag_kg_m3 + self.fly_ash_kg_m3 <= 0:
            raise ValueError("Binder must be greater than zero")
        return self


@lru_cache(maxsize=4)
def load_predictor(
    path: str,
    checksum: str,
) -> StrengthPredictor:
    return StrengthPredictor.load(
        Path(path), expected_sha256=checksum
    )


def configured_predictor(path: str) -> StrengthPredictor:
    checksum = expected_model_sha256(
        Path(path),
        root=Path.cwd(),
        explicit=os.getenv("PHYSIML_MODEL_SHA256"),
    )
    return load_predictor(path, checksum)


def get_predictor() -> StrengthPredictor:
    path = os.getenv("PHYSIML_MODEL_PATH", "models/strength.joblib")
    try:
        return configured_predictor(path)
    except (OSError, ValueError, EOFError) as exc:
        raise HTTPException(status_code=503, detail=f"Model unavailable: {type(exc).__name__}") from exc


@app.get("/health")
def health() -> dict:
    path = os.getenv("PHYSIML_MODEL_PATH", "models/strength.joblib")
    try:
        predictor = configured_predictor(path)
    except (OSError, ValueError, EOFError):
        return {"status": "not_ready", "model_ready": False}
    return {"status": "ready", "model_ready": True, "version": predictor.payload["version"]}


@app.post("/predict")
def predict(mix: Mix, predictor: StrengthPredictor = Depends(get_predictor)) -> dict:
    try:
        return predictor.predict(mix.model_dump())
    except (InputError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
