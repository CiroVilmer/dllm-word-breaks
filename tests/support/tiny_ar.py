"""Tiny random autoregressive models for CPU parity tests (no weights, built with `from_config`)."""

from __future__ import annotations

import torch
import transformers

VOCAB = 96
FAMILIES = ("qwen2", "qwen3", "llama")


def tiny_ar_model(
    family: str,
    seed: int = 0,
    vocab: int = VOCAB,
    *,
    attn_implementation: str | None = None,
    **overrides: int,
) -> transformers.PreTrainedModel:
    """A 2-layer fp32 random model of the given family, in eval mode, with the default
    (leaky-looking) `generation_config` of a freshly built model. `overrides` replace config
    fields (e.g. `num_key_value_heads=4` for MHA, `head_dim=16` for Qwen3); `attn_implementation`
    (e.g. "eager") is passed to `from_config` (None: the transformers default)."""
    common = dict(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    if family == "qwen3":
        common["head_dim"] = 8
    common.update(overrides)
    if family == "qwen2":
        config = transformers.Qwen2Config(**common)
    elif family == "qwen3":
        config = transformers.Qwen3Config(**common)
    elif family == "llama":
        config = transformers.LlamaConfig(**common)
    else:
        raise ValueError(f"unknown family {family!r}; known: {', '.join(FAMILIES)}")
    torch.manual_seed(seed)
    extra = {} if attn_implementation is None else {"attn_implementation": attn_implementation}
    return transformers.AutoModelForCausalLM.from_config(
        config, dtype=torch.float32, **extra
    ).eval()


def prompt_ids(n: int = 7, seed: int = 0) -> torch.Tensor:
    """Deterministic 1-D prompt of ids in [1, VOCAB - 2]."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(1, VOCAB - 1, (n,), generator=gen)
