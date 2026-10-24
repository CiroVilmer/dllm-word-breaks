"""LLaDA-8B-Instruct: loader, ids and EOS handling around the generic MDLM adapter
(`models/mdlm.py`).

LLaDA's `generate()` [ML-GSAI/LLaDA generate.py @ 9182493720ed723ef8031210d85959364e51cbe0] is the
algorithm the dLLM `MDLMSampler` ports: full canvas of `<|mdm_mask|>`, bidirectional forward
without logit shift, argmax, softmax confidence in the model dtype, `torch.topk` inside the current
block. Both give the same canvas and forwards when `steps` splits every block evenly; LLaDA's own
code (no license) is never copied into this repo
[vault/10-research/investigations/2026-10-24-large-model-adapters.md]. Model:
GSAI-ML/LLaDA-8B-Instruct at revision 08b83a6feb34df1a6011b80c3c00c7563e963b07 (no KV cache).

EOS of the Instruct model: with `confidence_eos_eot_inf` the authors give `<|endoftext|>` and
`<|eot_id|>` confidence 0 after the argmax, so they are revealed last [sourced: generate.py
L171-L178; paper App. B.4]. That is `begin_suppress_ids`, on by default here.
"""

from __future__ import annotations

from typing import Any

import torch

from dllm_planners.models.mdlm import MDLMAdapter

NAME = "llada-8b-instruct"
MASK_TOKEN = "<|mdm_mask|>"
MASK_ID = 126336
EOS_TOKEN = "<|endoftext|>"
EOS_ID = 126081
EOT_TOKEN = "<|eot_id|>"
EOT_ID = 126348
STOP_IDS = (EOT_ID, EOS_ID)  # the chat turn ends with <|eot_id|>; EOS pads the SFT answers
DEFAULT_BEGIN_SUPPRESS = (EOS_ID, EOT_ID)


def check_tokenizer(tokenizer: Any, mask_id: int) -> None:
    """Verify the ids the adapter relies on. The tokenizer's `mask_token_id` is None for LLaDA, so
    the mask is checked by its token string."""
    if tokenizer.convert_tokens_to_ids(MASK_TOKEN) != mask_id:
        raise ValueError(f"{MASK_TOKEN!r} is not id {mask_id} in this tokenizer")
    for token, token_id in ((EOS_TOKEN, EOS_ID), (EOT_TOKEN, EOT_ID)):
        if tokenizer.convert_tokens_to_ids(token) != token_id:
            raise ValueError(f"{token!r} is not id {token_id} in this tokenizer")


def load_llada(
    entry: dict[str, Any],
    dtype: torch.dtype,
    *,
    device: str = "cuda",
    eos_suppress: bool = True,
    **adapter_kwargs: Any,
) -> tuple[MDLMAdapter, Any]:
    """Load tokenizer and weights pinned by the registry entry and wrap them in the adapter."""
    import transformers

    common = {"revision": entry["revision"], "trust_remote_code": entry["trust_remote_code"]}
    tokenizer = transformers.AutoTokenizer.from_pretrained(entry["hf_id"], **common)
    mask_id = entry["mask_token_id"]
    check_tokenizer(tokenizer, mask_id)
    loader = getattr(transformers, entry["loader"])
    model = loader.from_pretrained(entry["hf_id"], dtype=dtype, **common).to(device).eval()
    adapter = MDLMAdapter(
        model,
        name=NAME,
        mask_id=mask_id,
        stop_ids=STOP_IDS,
        begin_suppress_ids=DEFAULT_BEGIN_SUPPRESS if eos_suppress else (),
        **adapter_kwargs,
    )
    return adapter, tokenizer
