"""Run setup shared by the CLI and the bench: model profiles, `RunConfig` and its validation,
and the planner, windows, prompt ids and manifest built from them."""

from dllm_planners.runs.config import (
    RunConfig,
    build_planner_for,
    build_windows,
    build_windows_for,
    encode_prompt,
    make_manifest,
    prompt_encoder,
    prompt_manifest,
    resolve_defaults,
    resolve_dtype,
    run_slug,
    validate_config,
)
from dllm_planners.runs.profiles import PROFILES, ModelProfile, check_dream_context

__all__ = [
    "PROFILES",
    "ModelProfile",
    "RunConfig",
    "build_planner_for",
    "build_windows",
    "build_windows_for",
    "check_dream_context",
    "encode_prompt",
    "make_manifest",
    "prompt_encoder",
    "prompt_manifest",
    "resolve_defaults",
    "resolve_dtype",
    "run_slug",
    "validate_config",
]
