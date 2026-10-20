"""Decode one sample and write its run directory: manifest.json, steps.jsonl, result.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.protocols import ModelAdapter, Planner, WindowPolicy
from dllm_planners.decoding.records import DecodeResult
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.trace.io import write_manifest, write_sample
from dllm_planners.trace.sample import TokenizerLike, build_result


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
    write_manifest(run_dir, manifest)
    write_sample(run_dir, sample_id, result.steps, sample)
    return run_dir, result
