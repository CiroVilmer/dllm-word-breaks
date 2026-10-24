"""Qwen3-0.6B-diffusion-mdlm: loader, ids and chat settings around the generic MDLM adapter
(`models/mdlm.py`; full diffusion, no cache, no prefill, no commit).

How the adapter mirrors the dLLM `MDLMSampler` (with sources) is in `models/mdlm.py`. Model:
dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1 at revision c8d24a3f4adaeef46881b450e1bf7d1005203bd7
(bidirectional attention, no logit shift).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

from dllm_planners.models.mdlm import MDLMAdapter

MASK_TOKEN = "<|mask|>"
STOP_TOKEN = "<|im_end|>"
STOP_TOKEN_ID = 151645
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}  # model card: stable, reproducible behaviour
# Modules that transformers' static import scan wrongly demands from the remote code. The repo's
# `modeling_qwen3.py` does `import dllm` only inside `if __name__ == "__main__":`, never on load
# [sourced: modeling_qwen3.py L153-159, __main__ block at revision c8d24a3f]. `check_imports`
# (transformers 4.57.6 dynamic_module_utils) scans every top-level import statically and raises.
IGNORED_REMOTE_IMPORTS = ("dllm",)


@contextmanager
def ignoring_remote_imports(names: tuple[str, ...] = IGNORED_REMOTE_IMPORTS) -> Iterator[None]:
    """Temporarily drop `names` from transformers' remote-code import scan, then restore it."""
    from transformers import dynamic_module_utils

    original = dynamic_module_utils.get_imports

    def filtered(filename: Any) -> list[str]:
        return [name for name in original(filename) if name not in names]

    dynamic_module_utils.get_imports = filtered
    try:
        yield
    finally:
        dynamic_module_utils.get_imports = original


class Qwen3MDLMAdapter(MDLMAdapter):
    """The generic MDLM adapter with Qwen3-0.6B MDLM's ids. `exclude_mask_logit` is the sampler's
    `suppress_tokens=[mask_id]`."""

    def __init__(
        self,
        model: Any,
        *,
        mask_id: int = 151669,
        stop_id: int = STOP_TOKEN_ID,
        softmax_dtype: torch.dtype | None = None,
        top_k: int = 5,
        exclude_mask_logit: bool = False,
    ) -> None:
        super().__init__(
            model,
            name="qwen3-0.6b-mdlm",
            mask_id=mask_id,
            stop_ids=(stop_id,),
            suppress_ids=(mask_id,) if exclude_mask_logit else (),
            softmax_dtype=softmax_dtype,
            top_k=top_k,
        )
        self.exclude_mask_logit = exclude_mask_logit


def load_qwen3_mdlm(
    entry: dict[str, Any],
    dtype: torch.dtype,
    *,
    device: str = "cuda",
    **adapter_kwargs: Any,
) -> tuple[Qwen3MDLMAdapter, Any]:
    """Load tokenizer and weights pinned by the registry entry and wrap them in the adapter.

    Verifies the mask and stop ids against the tokenizer instead of assuming them. The loader is
    `AutoModelForMaskedLM` (the repo's auto_map has no causal-LM entry)."""
    import transformers

    common = {"revision": entry["revision"], "trust_remote_code": entry["trust_remote_code"]}
    with ignoring_remote_imports():
        tokenizer = transformers.AutoTokenizer.from_pretrained(entry["hf_id"], **common)
    mask_id = entry["mask_token_id"]
    if tokenizer.convert_ids_to_tokens(mask_id) != MASK_TOKEN or tokenizer.mask_token_id != mask_id:
        raise ValueError(f"id {mask_id} is not the tokenizer's mask token {MASK_TOKEN!r}")
    if tokenizer.convert_tokens_to_ids(STOP_TOKEN) != STOP_TOKEN_ID:
        raise ValueError(f"{STOP_TOKEN!r} is not id {STOP_TOKEN_ID} in this tokenizer")
    loader = getattr(transformers, entry["loader"])
    with ignoring_remote_imports():
        model = loader.from_pretrained(entry["hf_id"], dtype=dtype, **common).to(device).eval()
    return Qwen3MDLMAdapter(model, mask_id=mask_id, **adapter_kwargs), tokenizer
