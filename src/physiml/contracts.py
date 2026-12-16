"""One strict request contract for HTTP, UI and direct inference."""

from __future__ import annotations

import math
from numbers import Real

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from physiml.features import InputError, features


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

    @field_validator("*", mode="before")
    @classmethod
    def finite_numeric(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("Inputs must be real numbers, not strings or booleans")
        try:
            number = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Inputs must be finite representable numbers") from exc
        if not math.isfinite(number):
            raise ValueError("Inputs must be finite representable numbers")
        return number

    @model_validator(mode="after")
    def validate_physical_features(self) -> Mix:
        # Validate all descriptors even for a raw-only estimator: applicability
        # uses the augmented schema in either feature mode.
        features(pd.DataFrame([self.model_dump()]), augmented=True)
        return self


def validate_mix(mix: dict) -> dict:
    if not isinstance(mix, dict):
        raise InputError("Expected a mixture dictionary with named units")
    try:
        return Mix.model_validate(mix).model_dump()
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_context=False)[0]
        field = ".".join(map(str, error["loc"])) or "mixture"
        raise InputError(f"{field}: {error['msg']}") from exc
