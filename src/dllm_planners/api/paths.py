"""Validation of run and sample ids, and the paths they resolve to. A request can never reach a
file outside runs/ [sourced: pattern check plus resolved-path containment]."""

import re
from pathlib import Path

from dllm_planners.api.errors import InvalidRequest, NotFound

# Starts alphanumeric and never ends with a dot (Windows strips trailing dots, so "a." would
# name the directory "a").
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,198}[A-Za-z0-9_-])?")
SAMPLE_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


def check_run_id(run_id: str) -> str:
    if not RUN_ID_PATTERN.fullmatch(run_id) or ".." in run_id:
        raise InvalidRequest(f"invalid run id {run_id!r}")
    return run_id


def is_inside(root: Path, path: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def run_dir_of(runs_dir: Path, run_id: str) -> Path:
    check_run_id(run_id)
    run_dir = runs_dir / run_id
    if not is_inside(runs_dir, run_dir) or not (run_dir / "manifest.json").is_file():
        raise NotFound(f"run {run_id!r} not found")
    return run_dir


def sample_dir_of(run_dir: Path, sample_id: str) -> Path:
    if not SAMPLE_ID_PATTERN.fullmatch(sample_id):
        raise InvalidRequest(f"invalid sample id {sample_id!r}")
    sample_dir = run_dir / "samples" / sample_id
    if not is_inside(run_dir, sample_dir) or not (sample_dir / "result.json").is_file():
        raise NotFound(f"sample {sample_id!r} not found in run {run_dir.name!r}")
    return sample_dir
