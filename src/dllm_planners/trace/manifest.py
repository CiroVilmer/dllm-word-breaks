"""Run manifest (schema trace/0, design note section 4.1)."""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from dllm_planners.decoding.types import ModelSpec

SCHEMA_VERSION = "trace/0"
TRACE_LEVEL = 2  # the only level implemented: full (candidates, conf, entropy, top-k)
TOPK = 5
ROOT = Path(__file__).resolve().parents[3]


def make_run_id(slug: str, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    clean = re.sub(r"[^a-z0-9.]+", "-", slug.lower()).strip("-")
    return f"{now:%Y%m%d-%H%M%S}-{clean}"


def unique_run_id(runs_dir: Path, run_id: str) -> str:
    """Return run_id, or run_id-2, run_id-3, ... if that directory already exists."""
    candidate, n = run_id, 1
    while (runs_dir / candidate).exists():
        n += 1
        candidate = f"{run_id}-{n}"
    return candidate


def _git(*args: str, root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_info(root: Path = ROOT) -> dict[str, Any]:
    """`dirty` means tracked files differ from HEAD (modified, staged, deleted). Untracked files
    (output folders such as `results/`, `runs/`) do not count: they do not change the code that
    produced a run."""
    status = _git("status", "--porcelain", "--untracked-files=no", root=root)
    return {
        "sha": _git("rev-parse", "HEAD", root=root),
        "dirty": None if status is None else bool(status),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD", root=root),
    }


def _nvidia_driver() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = out.stdout.strip().splitlines()
    return lines[0] if lines else None


def hardware_info() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {
            "gpu": None,
            "vram_gib": None,
            "compute_capability": None,
            "driver": None,
            "gpu_exclusive": None,
        }
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu": props.name,
        "vram_gib": round(props.total_memory / 1024**3, 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "driver": _nvidia_driver(),
        "gpu_exclusive": None,  # the 4090 is shared; declare by hand if it matters
    }


def version_info() -> dict[str, Any]:
    import torch
    import transformers

    try:
        harness = metadata.version("dllm-planners")
    except metadata.PackageNotFoundError:
        harness = None
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "harness": harness,
    }


def build_manifest(
    *,
    run_id: str,
    model_key: str,
    model_entry: dict[str, Any],
    spec: ModelSpec,
    vocab_size: int | None,
    mask_token: str | None,
    dtype: dict[str, Any],
    regime: dict[str, Any],
    planner: dict[str, Any],
    sampling: dict[str, Any],
    dataset: dict[str, Any],
    prompt: dict[str, Any] | None = None,
    experiment: dict[str, Any] | None = None,
    adapter: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """`dataset` may carry an optional `sha256`. `experiment` ({name, cell_id, spec_sha}) marks a
    bench cell; it is emitted only when given, so CLI manifests keep their key set. `adapter`
    ({path, fingerprint, scope, step}, `nemotron_lora.adapter_info`) goes to `model.adapter`, also
    only when given: manifests of models without an adapter keep their model block."""
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": (now or datetime.now(UTC)).isoformat(),
        "git": git_info(),
        "model": {
            "key": model_key,
            "hf_id": model_entry["hf_id"],
            "revision": model_entry["revision"],
            "paradigm": model_entry["paradigm"],
            "mask_id": spec.mask_id,
            "mask_token": mask_token,
            "stop_ids": list(spec.stop_ids),
            "vocab_size": vocab_size,
        },
        "dtype": dtype,
        "regime": regime,
        "planner": planner,
        "sampling": sampling,
        "trace_level": TRACE_LEVEL,
        "topk": TOPK,
        "hardware": hardware_info(),
        "versions": version_info(),
        "dataset": dataset,
        "prompt": prompt,
        "oracle": {"checked": False, "against": None},
    }
    if adapter is not None:
        manifest["model"]["adapter"] = adapter
    if experiment is not None:
        manifest["experiment"] = experiment
    return manifest
