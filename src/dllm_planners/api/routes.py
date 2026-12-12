"""Route table of the trace API. Handlers are thin: they validate ids, call the service, and
return models. Every route is GET."""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query

from dllm_planners.api.bench import BenchRoots, ExperimentStore
from dllm_planners.api.models import (
    API_VERSION,
    CompareResponse,
    ErrorBody,
    ExperimentReport,
    ExperimentSummary,
    GroupSummary,
    Health,
    PromptCompare,
    PromptEntry,
    RunSummary,
    SampleBundle,
)
from dllm_planners.api.paths import run_dir_of
from dllm_planners.api.service import compare, list_groups, list_runs, load_manifest, load_sample
from dllm_planners.api.tokenizers import TokenizerCache
from dllm_planners.trace.manifest import SCHEMA_VERSION
from dllm_planners.trace.schema import Manifest


def _gpu_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def _errors(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI `responses` for the JSON error bodies a route can return."""
    return {status: {"model": ErrorBody} for status in statuses}


BAD_REQUEST, NOT_FOUND, CONFLICT, CORRUPT, UNAVAILABLE = 400, 404, 409, 500, 503


def build_router(runs_dir: Path, tokenizers: TokenizerCache, bench_roots: BenchRoots) -> APIRouter:
    router = APIRouter()
    experiments = ExperimentStore(bench_roots)

    @router.get("/api/health", response_model=Health)
    def health() -> Health:
        return Health(
            api_version=API_VERSION,
            schema_version=SCHEMA_VERSION,
            gpu_available=_gpu_available(),
            loaded_model=None,
        )

    @router.get("/api/runs", response_model=list[RunSummary])
    def runs(model: str | None = None, group: str | None = None) -> list[RunSummary]:
        return [
            run
            for run in list_runs(runs_dir)
            if (model is None or run.model_key == model)
            and (group is None or run.group_key == group)
        ]

    @router.get("/api/groups", response_model=list[GroupSummary])
    def groups() -> list[GroupSummary]:
        return list_groups(list_runs(runs_dir))

    @router.get(
        "/api/runs/{run_id}",
        response_model=Manifest,
        responses=_errors(BAD_REQUEST, NOT_FOUND, CORRUPT),
    )
    def run_manifest(run_id: str) -> Manifest:
        return load_manifest(run_dir_of(runs_dir, run_id))

    @router.get(
        "/api/runs/{run_id}/samples/{sample_id}",
        response_model=SampleBundle,
        responses=_errors(BAD_REQUEST, NOT_FOUND, CONFLICT, CORRUPT, UNAVAILABLE),
    )
    def sample(run_id: str, sample_id: str) -> SampleBundle:
        run_dir = run_dir_of(runs_dir, run_id)
        return load_sample(run_dir, sample_id, load_manifest(run_dir), tokenizers)

    @router.get(
        "/api/compare",
        response_model=CompareResponse,
        responses=_errors(BAD_REQUEST, NOT_FOUND, CONFLICT, CORRUPT),
    )
    def compare_runs(
        run_ids: str, sample_id: str | None = Query(None, alias="sample")
    ) -> CompareResponse:
        """Compare 2 to 4 runs (comma-separated `run_ids`) on one sample: `sample` in every run,
        else each run's first sample. The runs must share the base weights (hf_id and revision,
        so a base model, its LoRA adapters and its AR mode compare) and the sample's prompt.
        400 for a malformed sample id, 404 when a run lacks the sample, 409 for different base
        weights or prompts."""
        ids = [part.strip() for part in run_ids.split(",") if part.strip()]
        return compare(runs_dir, ids, sample_id=sample_id)

    @router.get("/api/experiments", response_model=list[ExperimentSummary])
    def experiment_list() -> list[ExperimentSummary]:
        return experiments.summaries()

    @router.get(
        "/api/experiments/{exp}",
        response_model=ExperimentReport,
        responses=_errors(BAD_REQUEST, NOT_FOUND),
    )
    def experiment_report(exp: str) -> ExperimentReport:
        return experiments.report(exp)

    @router.get(
        "/api/experiments/{exp}/prompts",
        response_model=list[PromptEntry],
        responses=_errors(BAD_REQUEST, NOT_FOUND, CONFLICT),
    )
    def experiment_prompts(exp: str) -> list[PromptEntry]:
        """The items of the current spec's dataset. 404 for an orphan (no spec, no dataset),
        409 for an invalid spec."""
        return experiments.prompts(exp)

    @router.get(
        "/api/experiments/{exp}/prompts/{sample_id}",
        response_model=PromptCompare,
        responses=_errors(BAD_REQUEST, NOT_FOUND, CONFLICT),
    )
    def experiment_prompt(exp: str, sample_id: str) -> PromptCompare:
        """One item across every cell of the current spec, with the scorer's word rows."""
        return experiments.prompt(exp, sample_id)

    return router
