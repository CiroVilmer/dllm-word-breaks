"""Load fast tokenizers from the model registry as `TokenizerSpec`s (no weights, no GPU)."""

from __future__ import annotations

from collections.abc import Mapping

from dllm_planners.models.registry import get_entry
from dllm_planners.tokenization.fertility import TokenizerSpec

# (registry key, models label) of the qwen2.5 tokenizer, shared by the tokenization scripts
QWEN25 = ("fast-dllm-v2-7b", "Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct")


def load_tokenizer_specs(models: Mapping[str, tuple[str, str]]) -> dict[str, TokenizerSpec]:
    """`models[tokenizer_id] = (registry model key, models label)`. Whole text, no special
    tokens. Fast tokenizers only (offset mapping); `trust_remote_code` comes from the registry."""
    from transformers import AutoTokenizer

    specs = {}
    for key, (model_key, label) in models.items():
        entry = get_entry(model_key)
        tok = AutoTokenizer.from_pretrained(
            entry["hf_id"],
            revision=entry["revision"],
            trust_remote_code=bool(entry.get("trust_remote_code", False)),
        )
        if not tok.is_fast:
            raise RuntimeError(f"{entry['hf_id']} tokenizer is not fast: no offset mapping")

        def offsets(text, tok=tok):
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            return [tuple(o) for o in enc["offset_mapping"]]

        specs[key] = TokenizerSpec(key, entry["revision"], label, offsets)
    return specs
