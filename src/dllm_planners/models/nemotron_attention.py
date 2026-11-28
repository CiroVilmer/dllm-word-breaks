"""A key-padding attention function for left-padded Nemotron-Labs-Diffusion batches.

Why it is needed [sourced: modeling_ministral.py of nvidia/Nemotron-Labs-Diffusion-3B at revision
0d51902d, read 2026-11-27]: in diffusion mode `Ministral3Attention.forward` calls the attention
function with mask `None` and `is_causal=False` (L168-178), so a padding mask passed to the model
never reaches attention there. In the causal branch (L181-192) the mask is what the encoder built
with `create_causal_mask` (L421-438), and the AR path (`ar_generate`) builds none. The function is
looked up by name in `ALL_ATTENTION_FUNCTIONS[config._attn_implementation]` (L164-166), so a
function registered with `transformers.AttentionInterface.register` (present in transformers
4.57.6, `utils/generic.py` `GeneralInterface.register`) is picked up without touching the remote
code.

`padded_sdpa_attention` reads a key-padding mask `[B, L]` (True on real tokens, indexed by the
position in the canvas, which is also the position in the KV cache) from the attention module
(`KEY_PADDING_ATTR`), set for the current forward by `padded_attention`. With that mask:
- bidirectional branch (`is_causal=False`): every query sees the real keys;
- causal branch: every query sees the real keys at or before its own position, where the
  queries are the last `Q` of the `K` keys (true for a prefill, a commit over the cache and an AR
  step); a 4D mask the caller passes is combined (AND). Under this implementation name
  `create_causal_mask` returns None (the name has no entry in `ALL_MASK_ATTENTION_FUNCTIONS`, so
  `_preprocess_mask_arguments` exits early, masking_utils.py L718), so the causal mask is built
  here;
- a pad query also sees its own key, so a pad query of a causal prefill (no real key at or before
  it) gets a finite softmax; its output is never read and its keys are masked for every other
  query.
Without a mask on the module (no padding in the batch) the call is the stock `sdpa` function
unchanged, except for a causal pass with more keys than queries (a commit over the cache): SDPA's
own `is_causal` aligns its mask top-left, so the stock name relies on `create_causal_mask` there,
which returns None under this name; the bottom-right causal mask is built here instead (found by
the batch-of-one parity test, whose commit seed differed before this).

The query scale `_get_llama_4_attn_scale(cache_position, ...)` (L148-152) uses the cache
position, shared by the rows, not the per-row position: it equals 1 while every cache position is
below `original_max_position_embeddings` (16384 in the pinned config), and the batch decoder
refuses longer canvases.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

PADDED_ATTENTION = "dllm_padded_sdpa"
KEY_PADDING_ATTR = "dllm_key_padding"


def _allowed(
    keep: torch.Tensor,
    q_len: int,
    k_len: int,
    causal: bool,
    passed: torch.Tensor | None,
) -> torch.Tensor:
    """`[B, 1, Q, K]` bool: which keys each query may attend to."""
    device = keep.device
    allowed = keep[:, None, None, :k_len].expand(-1, 1, q_len, k_len)
    q_pos = torch.arange(k_len - q_len, k_len, device=device)[:, None]  # [Q, 1] key index
    k_pos = torch.arange(k_len, device=device)[None, :]  # [1, K]
    if causal:
        allowed = allowed & (k_pos <= q_pos)
    if passed is not None:
        if passed.dtype != torch.bool:  # an additive float mask: 0 where allowed
            passed = passed == 0
        allowed = allowed & passed[:, :, :, :k_len].to(device)
    # a pad query sees its own key, so no softmax row is all masked; real queries are unchanged
    pad_query = ~keep[:, k_len - q_len : k_len][:, None, :, None]  # [B, 1, Q, 1]
    return allowed | (pad_query & (k_pos == q_pos))


def padded_sdpa_attention(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """transformers' `sdpa_attention_forward` with the module's key-padding mask applied (see the
    module doc). `query` is `[B, H, Q, D]`, `key` and `value` `[B, H_kv, K, D]`."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    keep = getattr(module, KEY_PADDING_ATTR, None)
    causal = is_causal is not False  # the diffusion branch passes is_causal=False explicitly
    q_len, k_len = query.shape[-2], key.shape[-2]
    # SDPA's own `is_causal` aligns the causal mask top-left, which is right only when Q == K;
    # under this name no caller builds the mask, so a cached causal pass needs ours
    stock = attention_mask is None and (not causal or q_len == 1 or q_len == k_len)
    if keep is None and stock:
        return sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )
    if keep is None:
        keep = torch.ones(query.shape[0], k_len, dtype=torch.bool, device=query.device)
    if keep.shape[0] != query.shape[0] or keep.shape[1] < k_len:
        raise ValueError(
            f"key padding mask {tuple(keep.shape)} does not cover batch {query.shape[0]} and "
            f"{k_len} keys"
        )
    mask = _allowed(keep, q_len, k_len, causal, attention_mask)
    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        mask,
        dropout=dropout,
        scaling=scaling,
        is_causal=False,
        **kwargs,
    )


def register_padded_attention() -> str:
    """Register `padded_sdpa_attention` in transformers' global attention registry (idempotent)
    and return the name to set on `config._attn_implementation`."""
    from transformers import AttentionInterface

    AttentionInterface.register(PADDED_ATTENTION, padded_sdpa_attention)
    return PADDED_ATTENTION


def _configs_and_attns(model: Any) -> tuple[list[Any], list[Any]]:
    """The configs the attention lookup can read (the model's, the encoder's deep copy, and each
    attention module's own) and the attention modules."""
    attns = [layer.self_attn for layer in model.encoder.layers]
    configs: dict[int, Any] = {}
    for config in [model.config, getattr(model.encoder, "config", None)] + [
        getattr(a, "config", None) for a in attns
    ]:
        if config is not None:
            configs[id(config)] = config
    return list(configs.values()), attns


@contextmanager
def padded_attention(model: Any) -> Iterator[Callable[[torch.Tensor | None], None]]:
    """Switch `model` to the padded attention function for the body and yield a setter for the
    key-padding mask (`[B, L]` bool, True on real tokens; None or all True: no mask, the stock
    path). On exit every config's previous implementation is restored and the mask removed, also
    when the body raises."""
    name = register_padded_attention()
    configs, attns = _configs_and_attns(model)
    previous = [c._attn_implementation for c in configs]

    def set_keep(keep: torch.Tensor | None) -> None:
        value = None if keep is None or bool(keep.all()) else keep
        for attn in attns:
            setattr(attn, KEY_PADDING_ATTR, value)

    for config in configs:
        config._attn_implementation = name
    try:
        set_keep(None)
        yield set_keep
    finally:
        for config, value in zip(configs, previous, strict=True):
            config._attn_implementation = value
        for attn in attns:
            if hasattr(attn, KEY_PADDING_ATTR):
                delattr(attn, KEY_PADDING_ATTR)
