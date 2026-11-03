"""A small made-up architecture for the analytic cost tests (same shape as `tiny_ar.py`'s Llama)."""

from __future__ import annotations

from dllm_planners.speed.arch import ArchDims

TINY_DIMS = ArchDims(
    family="llama",
    n_layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ff=64,
    mlp_gated=True,
    vocab_size=96,
    embedding_rows=96,
    tied_embeddings=False,
    qkv_bias=False,
    o_bias=False,
    mlp_bias=False,
    qk_norm=False,
)
