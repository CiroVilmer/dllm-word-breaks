"""Decode samples and write run directories: manifest.json plus samples/<sid>/{steps.jsonl,
result.json}.

`run_and_write` is the CLI path: one sample, a fresh run directory. `RunWriter` is the bench path:
one run directory per grid cell holding many samples, resumable by sample.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pydantic
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.protocols import ModelAdapter, Planner, WindowPolicy
from dllm_planners.decoding.records import DecodeResult, StepRecord
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.ids import SAMPLE_ID_PATTERN
from dllm_planners.trace import io as trace_io
from dllm_planners.trace.sample import TokenizerLike, build_result
from dllm_planners.trace.schema import Manifest

TMP_SUFFIX = ".tmp"


def decode_one(
    *,
    adapter: ModelAdapter,
    tokenizer: TokenizerLike,
    planner: Planner,
    windows: WindowPolicy,
    stop: StopPolicy,
    prompt_ids: torch.Tensor,
    prompt_text: str,
    max_new_tokens: int,
    sample_id: str,
) -> tuple[DecodeResult, dict[str, Any]]:
    """Decode one prompt and build its result.json dict. Writes nothing."""
    # The loop takes its device from the prompt, and adapters refuse tokens on another device.
    model_device = getattr(getattr(adapter, "model", None), "device", None)
    if model_device is not None:
        prompt_ids = prompt_ids.to(model_device)
    result = decode(adapter, planner, windows, stop, prompt_ids, max_new_tokens)
    sample = build_result(
        result,
        tokenizer=tokenizer,
        sample_id=sample_id,
        prompt_text=prompt_text,
        special_ids=frozenset(adapter.spec.stop_ids),
    )
    return result, sample


def run_and_write(
    *,
    adapter: ModelAdapter,
    tokenizer: TokenizerLike,
    planner: Planner,
    windows: WindowPolicy,
    stop: StopPolicy,
    prompt_ids: torch.Tensor,
    prompt_text: str,
    max_new_tokens: int,
    manifest: dict[str, Any],
    runs_root: Path,
    sample_id: str = "s0",
) -> tuple[Path, DecodeResult]:
    run_dir = Path(runs_root) / manifest["run_id"]
    if run_dir.exists():  # refuse before decoding: a finished decode must not be lost
        raise FileExistsError(f"run directory already exists: {run_dir}")
    result, sample = decode_one(
        adapter=adapter,
        tokenizer=tokenizer,
        planner=planner,
        windows=windows,
        stop=stop,
        prompt_ids=prompt_ids,
        prompt_text=prompt_text,
        max_new_tokens=max_new_tokens,
        sample_id=sample_id,
    )
    trace_io.write_manifest(run_dir, manifest)
    trace_io.write_sample(run_dir, sample_id, result.steps, sample)
    return run_dir, result


def _check_sample_id(sample_id: str) -> str:
    if not SAMPLE_ID_PATTERN.fullmatch(sample_id):
        raise ValueError(f"invalid sample id {sample_id!r}")
    return sample_id


def _cell_id(manifest: dict[str, Any], where: str) -> str:
    experiment = manifest.get("experiment")
    if not isinstance(experiment, dict) or "cell_id" not in experiment:
        raise ValueError(f"{where} has no experiment block with a cell_id")
    return experiment["cell_id"]


class ProvenanceChanged(ValueError):
    """A resume would run with another git sha, dirty flag, dtype, GPU or torch/transformers
    version than the run's latest session, and nobody allowed it."""


def _dig(manifest: dict[str, Any], *path: str) -> Any:
    value: Any = manifest
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def session_record(manifest: dict[str, Any], started_at: str | None = None) -> dict[str, Any]:
    """The provenance of the process that built `manifest`, as a `sessions` entry."""
    return {
        "started_at": started_at or manifest["created_at"],
        "git_sha": _dig(manifest, "git", "sha"),
        "dirty": _dig(manifest, "git", "dirty"),
        "dtype": _dig(manifest, "dtype", "effective"),
        "gpu": _dig(manifest, "hardware", "gpu"),
        "versions": manifest["versions"],
    }


def _compared(session: dict[str, Any]) -> dict[str, Any]:
    """What a resume must not change silently, by label."""
    versions = session.get("versions") or {}
    return {
        "git sha": session.get("git_sha"),
        "git dirty flag": session.get("dirty"),
        "effective dtype": session.get("dtype"),
        "GPU name": session.get("gpu"),
        "torch version": versions.get("torch"),
        "transformers version": versions.get("transformers"),
    }


def current_session(manifest: dict[str, Any]) -> dict[str, Any]:
    """The latest session of a run: the last of `sessions`, or (a run written before sessions
    existed) the one the manifest itself describes."""
    sessions = manifest.get("sessions")
    return sessions[-1] if sessions else session_record(manifest)


def provenance_changes(existing: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Differences between the run's latest session and the new manifest's, as readable text."""
    before = _compared(current_session(existing))
    after = _compared(session_record(new))
    return [
        f"{label}: {before[label]!r} -> {after[label]!r}"
        for label in before
        if before[label] != after[label]
    ]


class RunWriter:
    """Writer of one bench cell's run directory. A sample counts as done iff
    `samples/<sid>/result.json` exists (the same rule the trace API lists by)."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.samples_dir = self.run_dir / "samples"

    @classmethod
    def open(
        cls, run_dir: Path, manifest: dict[str, Any], *, allow_provenance_change: bool = False
    ) -> RunWriter:
        """Create the run (writing the manifest, with its first session) or reopen it to resume.
        Reopening requires the existing manifest to belong to the same cell, and the new
        manifest's git sha, dirty flag, effective dtype, GPU name and torch / transformers
        versions to equal those of the run's latest session; otherwise it raises
        `ProvenanceChanged`, unless `allow_provenance_change`, which appends a session record to
        the manifest's `sessions` and continues (the top-level fields stay those of the run
        start). Leftover partial samples are removed. A new manifest is validated against the
        trace schema first, so a malformed one fails before any decode instead of leaving a run
        the API cannot read."""
        run_dir = Path(run_dir)
        cell_id = _cell_id(manifest, "the given manifest")
        if not run_dir.exists():
            manifest = {**manifest, "sessions": [session_record(manifest)]}
            try:
                Manifest.model_validate(manifest)
            except pydantic.ValidationError as err:
                raise ValueError(f"invalid manifest for {run_dir}: {err}") from err
            trace_io.write_manifest(run_dir, manifest)
            return cls(run_dir)
        if not (run_dir / "manifest.json").is_file():
            raise FileExistsError(f"directory exists but has no manifest.json: {run_dir}")
        existing = trace_io.read_manifest(run_dir)
        existing_cell = _cell_id(existing, f"existing run {run_dir}")
        if existing_cell != cell_id:
            raise ValueError(f"run {run_dir} belongs to cell_id {existing_cell!r}, not {cell_id!r}")
        changes = provenance_changes(existing, manifest)
        if changes:
            if not allow_provenance_change:
                raise ProvenanceChanged(
                    f"run {run_dir} was last run with a different setup ("
                    + "; ".join(changes)
                    + "). Resuming would mix samples decoded under different conditions: restore "
                    "the setup, or pass --allow-provenance-change to record a new session in the "
                    "manifest and continue."
                )
            sessions = existing.get("sessions") or [session_record(existing)]
            updated = {**existing, "sessions": [*sessions, session_record(manifest)]}
            try:
                Manifest.model_validate(updated)
            except pydantic.ValidationError as err:
                raise ValueError(f"invalid manifest for {run_dir}: {err}") from err
            trace_io.rewrite_manifest(run_dir, updated)
        writer = cls(run_dir)
        writer._clean_partial_samples()
        return writer

    def _clean_partial_samples(self) -> None:
        if not self.samples_dir.is_dir():
            return
        for path in self.samples_dir.iterdir():
            if not path.is_dir() or path.is_symlink():
                continue
            # A .tmp directory is removed even if it already holds result.json: its rename
            # never happened, so the sample is not done.
            if path.name.endswith(TMP_SUFFIX) or not (path / "result.json").is_file():
                shutil.rmtree(path)

    def has_sample(self, sample_id: str) -> bool:
        return (self.samples_dir / _check_sample_id(sample_id) / "result.json").is_file()

    def write_sample(
        self, sample_id: str, steps: Sequence[StepRecord], result: dict[str, Any]
    ) -> Path:
        """Write into samples/<sid>.tmp/ and rename it to samples/<sid>/, so a sample is either
        complete or absent. Refuses an existing target: a rename onto a directory fails on
        Windows, and `has_sample` is the caller's guard."""
        target = self.samples_dir / _check_sample_id(sample_id)
        if target.exists():
            raise FileExistsError(f"sample already exists: {target}")
        tmp_name = sample_id + TMP_SUFFIX
        tmp = self.samples_dir / tmp_name
        if tmp.exists():
            shutil.rmtree(tmp)
        trace_io.write_sample(self.run_dir, tmp_name, steps, result)
        tmp.rename(target)
        return target
