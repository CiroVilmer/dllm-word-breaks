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


class RunWriter:
    """Writer of one bench cell's run directory. A sample counts as done iff
    `samples/<sid>/result.json` exists (the same rule the trace API lists by)."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.samples_dir = self.run_dir / "samples"

    @classmethod
    def open(cls, run_dir: Path, manifest: dict[str, Any]) -> RunWriter:
        """Create the run (writing the manifest) or reopen it to resume. Reopening requires the
        existing manifest to belong to the same cell; leftover partial samples are removed. A new
        manifest is validated against the trace schema first, so a malformed one fails before any
        decode instead of leaving a run the API cannot read."""
        run_dir = Path(run_dir)
        cell_id = _cell_id(manifest, "the given manifest")
        if not run_dir.exists():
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
