"""Validation of run ids, sample ids and experiment names, and the paths they resolve to. A
request cannot name a run, sample or experiment directory outside runs/ or results/ [sourced:
pattern check plus resolved-path containment of the DIRECTORY]. Not checked per file: report.json,
summary.csv, paired.csv, a run's manifest.json and result.json are opened without `is_inside`, so
a file symlink inside an allowed directory is followed (local, read only; a follow-up).
Must not import from `bench` (bench imports this module)."""

import re
from pathlib import Path

from dllm_planners.api.errors import InvalidRequest, NotFound
from dllm_planners.ids import SAMPLE_ID_PATTERN

# Starts alphanumeric and never ends with a dot (Windows strips trailing dots, so "a." would
# name the directory "a").
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,198}[A-Za-z0-9_-])?")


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


def check_experiment_name(name: str) -> str:
    """Experiment names follow the run id rule (`bench.spec.load_spec` enforces it on specs)."""
    if not RUN_ID_PATTERN.fullmatch(name) or ".." in name:
        raise InvalidRequest(f"invalid experiment name {name!r}")
    return name


def experiment_dir_of(results_dir: Path, name: str) -> Path:
    """`results_dir/<name>`, which need not exist (a spec with no results yet). 404 only when the
    resolved path leaves results_dir (a link pointing outside)."""
    check_experiment_name(name)
    path = results_dir / name
    if not is_inside(results_dir, path):
        raise NotFound(f"experiment {name!r} not found")
    return path


def sample_dir_of(run_dir: Path, sample_id: str) -> Path:
    if not SAMPLE_ID_PATTERN.fullmatch(sample_id):
        raise InvalidRequest(f"invalid sample id {sample_id!r}")
    sample_dir = run_dir / "samples" / sample_id
    if not is_inside(run_dir, sample_dir) or not (sample_dir / "result.json").is_file():
        raise NotFound(f"sample {sample_id!r} not found in run {run_dir.name!r}")
    return sample_dir
