"""Tiny random-weight models built from a registry model's REAL remote code (config and modeling
files of the pinned revision, `code_revision` pinned too), on CPU, for the analytic-cost tests.
Skips the calling test when the files are not in the local HF cache (no weights are needed)."""

from __future__ import annotations

import contextlib
from typing import Any

import pytest
import torch

from dllm_planners.models.registry import get_entry


def tiny_remote_model(key: str, loader: str, shrink: dict[str, Any], *, context: Any = None) -> Any:
    """`loader` is the transformers auto class name; `shrink` the config fields to override;
    `context` an optional context manager around config and model building (Qwen3 MDLM needs
    `ignoring_remote_imports()`)."""
    transformers = pytest.importorskip("transformers")
    entry = get_entry(key)
    pinned = {"revision": entry["revision"], "trust_remote_code": True}
    with context if context is not None else contextlib.nullcontext():
        try:
            config = transformers.AutoConfig.from_pretrained(
                entry["hf_id"], local_files_only=True, **pinned
            )
        except OSError as err:
            pytest.skip(f"{key} config not in the local HF cache: {err}")
        for name, value in shrink.items():
            setattr(config, name, value)
        if getattr(config, "layer_types", None):
            config.layer_types = config.layer_types[: shrink.get("num_hidden_layers", 2)]
        torch.manual_seed(0)
        try:
            model = getattr(transformers, loader).from_config(
                config,
                trust_remote_code=True,
                code_revision=entry["revision"],
                dtype=torch.float32,
            )
        except OSError as err:
            pytest.skip(f"{key} remote code not in the local HF cache: {err}")
    return model.eval()
