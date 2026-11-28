"""Nemotron-Labs-Diffusion-3B: constants, loader and the diffusion / AR mode switch.

The remote code (pinned by the registry revision) lets one set of weights run as a block-diffusion
model or as an autoregressive model; the switch is the `diffusion_lm` flag on each layer's
`self_attn` [sourced: modeling_nemotron_labs_diffusion.py of nvidia/Nemotron-Labs-Diffusion-3B at
revision 0d51902d, read 2026-11-27: `generate` sets it False for the causal prefill and True for
the block, `ar_generate` sets it False, both through
`for layer in self.encoder.layers: if hasattr(layer.self_attn, "diffusion_lm")`]. MASK_ID, STOP_ID
and BOS_ID are `mask_token_id`, `eos_token_id` and `bos_token_id` and BLOCK is `block_size` of the
pinned config.json [sourced: same revision]; PAD_ID = 0 is not checked here (hypothesis until the
tokenizer is read).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

BLOCK = 32
MASK_ID = 100
STOP_ID = 11
BOS_ID = 1
PAD_ID = 0


def load_nemotron(
    entry: dict[str, Any], dtype: torch.dtype, *, device: str = "cuda"
) -> tuple[Any, PreTrainedTokenizerBase]:
    """Load tokenizer and weights pinned by the registry entry; the model is in eval mode."""
    import transformers

    common = {"revision": entry["revision"], "trust_remote_code": entry["trust_remote_code"]}
    tokenizer = transformers.AutoTokenizer.from_pretrained(entry["hf_id"], **common)
    loader = getattr(transformers, entry["loader"])
    model = loader.from_pretrained(entry["hf_id"], dtype=dtype, **common).to(device).eval()
    return model, tokenizer


@contextmanager
def diffusion_mode(model: Any, on: bool) -> Iterator[None]:
    """Set `self_attn.diffusion_lm = on` on every encoder layer that has the attribute, and
    restore each layer's previous value on exit, also when the body raises."""
    attns = [
        layer.self_attn
        for layer in model.encoder.layers
        if hasattr(layer.self_attn, "diffusion_lm")
    ]
    previous = [attn.diffusion_lm for attn in attns]
    for attn in attns:
        attn.diffusion_lm = on
    try:
        yield
    finally:
        for attn, value in zip(attns, previous, strict=True):
            attn.diffusion_lm = value
