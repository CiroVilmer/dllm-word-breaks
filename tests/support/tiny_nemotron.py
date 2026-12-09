"""A tiny random-weight Nemotron-Labs-Diffusion built from the REAL remote code of the pinned
revision (CPU, fp32, no weights), with or without a nonzero PEFT LoRA on the 7 linears. Shared by
the tiny LoRA oracle (tests/oracle/test_nemotron_tiny_lora.py) and the bench test with adapters
(tests/integration/test_bench_ft_adapter_tiny.py). Skips the calling test when the config and code
files of the pinned revision are not in the local HF cache (`tiny_remote_model`)."""

from __future__ import annotations

from typing import Any

import torch

from dllm_planners.models.nemotron import MASK_ID
from dllm_planners.models.nemotron_lora import LORA_TARGETS, import_peft
from tests.support.tiny_remote import tiny_remote_model

VOCAB = 512
SHRINK = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": VOCAB,
}
N_LAYERS = SHRINK["num_hidden_layers"]


def tiny_base() -> Any:
    """A fresh tiny model (same weights every call: tiny_remote_model seeds 0)."""
    model = tiny_remote_model("nemotron-labs-diffusion-3b", "AutoModel", SHRINK)
    with torch.no_grad():  # as test_nemotron_tiny_batch.py: spread confidences, never reveal mask
        model.diffusion_head.weight.mul_(40.0)
        model.diffusion_head.weight[MASK_ID].zero_()
    return model


def with_lora(alpha: int = 32) -> tuple[Any, Any]:
    """(PEFT wrapper, bare model) of a tiny model with a nonzero LoRA on the 7 targets (r = 4,
    `init_lora_weights=False`: B is random, so an active adapter moves the logits; `lora_alpha` =
    `alpha`, so the scaling is alpha / 4: 8 by default, a power of two)."""
    peft = import_peft()
    torch.manual_seed(1)
    cfg = peft.LoraConfig(
        r=4,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=list(LORA_TARGETS),
        init_lora_weights=False,
    )
    wrapper = peft.get_peft_model(tiny_base(), cfg)
    wrapper.eval()
    return wrapper, wrapper.get_base_model()
