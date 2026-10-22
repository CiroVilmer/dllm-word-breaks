"""Response models of the trace API (pydantic; part of the OpenAPI document, ADR-0012)."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from dllm_planners.trace.schema import Manifest, SampleResult, StepRow, Totals

API_VERSION = "1"


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorBody(ApiModel):
    """Body of every error the API itself raises (not FastAPI's 422 validation shape)."""

    detail: str


class Health(ApiModel):
    api_version: str
    schema_version: str
    gpu_available: bool
    loaded_model: str | None = Field(
        default=None, description="Always null in stage 1: the API loads no model (ADR-0012)."
    )


class Summary(ApiModel):
    forced_reveals: int = Field(
        description=(
            "Reveals the adapter forced (why starts with 'forced:'), counted over every forward "
            "of the decode, including positions past the first stop. Planner reasons such as "
            "forced_min are not counted."
        )
    )
    mean_chosen_conf: float | None = Field(
        description=(
            "Mean confidence of the content tokens (output tokens minus stop ids). Null when "
            "there are no content tokens."
        )
    )
    content_tokens: int = Field(
        description="Output tokens whose id is not a stop id (manifest.model.stop_ids)."
    )


class RunSummary(ApiModel):
    run_id: str
    created_at: str
    model_key: str
    revision: str
    planner_name: str
    planner_params: dict[str, Any] = Field(
        description="Parameters of the count rule (for example k, tau, steps)."
    )
    regime: dict[str, Any]
    prompt_preview: str
    group_key: str = Field(
        description="model_key@revision#prompt_sha256: same key means same prompt and weights."
    )
    sample_ids: list[str]
    totals: Totals = Field(description="Totals of the first sample.")
    git_dirty: bool | None


class GroupSummary(ApiModel):
    group_key: str
    model_key: str
    revision: str
    prompt_sha256: str
    prompt_preview: str
    runs: list[RunSummary] = Field(description="Newest first.")


class CompareRow(ApiModel):
    run_id: str
    sample_id: str
    group_key: str
    planner_name: str
    planner_params: dict[str, Any]
    regime: dict[str, Any]
    totals: Totals
    summary: Summary


class CompareResponse(ApiModel):
    runs: list[CompareRow]
    differing: list[str] = Field(
        description="Dotted config fields whose values differ between the runs."
    )


class PromptView(ApiModel):
    ids: list[int]
    pieces: list[str]
    display: list[str]
    is_special: list[bool]
    rendered: str


class SampleBundle(ApiModel):
    manifest: Manifest
    result: SampleResult = Field(
        description=(
            "Includes id_pieces and id_display, filled for traces written before those fields "
            "existed."
        )
    )
    steps: list[StepRow]
    prompt: PromptView
    summary: Summary
