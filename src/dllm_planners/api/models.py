"""Response models of the trace API (pydantic; part of the OpenAPI document, ADR-0012)."""

from pydantic import BaseModel, ConfigDict, Field

API_VERSION = "1"


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Health(ApiModel):
    api_version: str
    schema_version: str
    gpu_available: bool
    loaded_model: str | None = Field(
        default=None, description="Always null in stage 1: the API loads no model (ADR-0012)."
    )
