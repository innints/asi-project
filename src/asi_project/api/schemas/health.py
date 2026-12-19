from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response schema for the public healthcheck endpoint."""

    status: str = Field(..., examples=["ok"])
    model_version: str = Field(..., examples=["unknown"])
    persistence_mode: Literal["sql", "disabled"] = Field(..., examples=["disabled"])
