"""Nemotron-Labs-Diffusion-3B run as an autoregressive model (same weights, AR mode), B = 1.

The remote code's own AR path, `ar_generate`, sets every layer's `self_attn.diffusion_lm = False`
and calls `self.encoder(input_ids, position_ids, past_key_values, use_cache=True,
cache_position)` over a `DynamicCache`, then `self.diffusion_head` on the last hidden state; it
picks `argmax` of those logits [sourced: modeling_nemotron_labs_diffusion.py of
nvidia/Nemotron-Labs-Diffusion-3B at revision 0d51902d, `ar_generate` L534-623, call sites
L563-575 and L609-619, read 2026-11-27]. This adapter makes the same calls, one per token, driven
by the single decode loop as `models/ar.ARAdapter` is: the prefill is one forward over the prompt
and forces the first token, each later token is one forward that feeds only the previous token,
and `OneSlotWindow` supplies one sentinel slot per token (`vocab_size`, outside the logit range).

Unlike `ar_generate`, every forward runs inside `diffusion_mode(model, on=False)`, which restores
each layer's previous flag afterwards (also when the forward raises), so a diffusion call on the
same weights later is not silently run in AR mode.
"""

from __future__ import annotations

from typing import Any

import torch

from dllm_planners.models.ar import ARAdapter, ar_pair
from dllm_planners.models.nemotron import PAD_ID, STOP_ID, diffusion_mode, load_nemotron


class NemotronARAdapter(ARAdapter):
    """`ARAdapter` (spec, sentinel, device and cache checks, prefill and step logic) with only its
    forward hook `_last_logits` replaced: the remote encoder and diffusion head in AR mode instead
    of an HF causal LM's `forward`, the argmax over the raw logits, and its own decoding record."""

    def __init__(
        self,
        model: Any,
        *,
        top_k: int = 5,
        name: str = "nemotron-labs-diffusion-3b-ar",
        stop_ids: tuple[int, ...] = (STOP_ID,),
        pad_id: int = PAD_ID,
    ) -> None:
        super().__init__(model, name=name, stop_ids=stop_ids, pad_id=pad_id, top_k=top_k)

    def decoding_record(self, max_new_tokens: int) -> dict[str, Any]:
        """The effective decoding parameters, for `manifest.regime.decoding`."""
        return {
            "do_sample": False,
            "num_beams": 1,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "repetition_penalty": 1.0,
            "eos_token_id": list(self.spec.stop_ids),
            "pad_token_id": self.pad_id,
            "max_new_tokens": max_new_tokens,
            "attn_implementation": self.attn_implementation,
            "cache": "DynamicCache",
            "diffusion_lm": False,
            "call_path": "model.encoder + model.diffusion_head, explicit position_ids and "
            "cache_position (as the remote ar_generate); argmax of the logits",
        }

    # ar_generate picks `argmax` of the raw logits (model dtype), not of a float32 softmax
    argmax_over = "logits"

    def _last_logits(self, input_ids: torch.Tensor, start: int, cache: Any) -> tuple[Any, Any]:
        """One encoder forward in AR mode feeding `input_ids` [1, n] at positions
        `start .. start + n - 1` over `cache` (a new `DynamicCache` for the prefill, None); returns
        the logits of the last position [vocab] and the cache (mutated in place)."""
        if cache is None:
            from transformers import DynamicCache

            cache = DynamicCache()
        cache_position = torch.arange(start, start + input_ids.shape[1], device=input_ids.device)
        with diffusion_mode(self.model, on=False):
            out = self.model.encoder(
                input_ids=input_ids,
                position_ids=cache_position.unsqueeze(0),
                past_key_values=cache,
                use_cache=True,
                cache_position=cache_position,
            )
            logits = self.model.diffusion_head(out.last_hidden_state[:, -1:, :])[0, -1]
        return logits, cache


def load_nemotron_ar(
    entry: dict[str, Any],
    dtype: torch.dtype,
    *,
    device: str = "cuda",
    pair: str,
    **adapter_kwargs: Any,
) -> tuple[NemotronARAdapter, Any]:
    """Load the pinned weights with `load_nemotron` (never `models/ar.load_ar`: the remote model is
    not an HF causal LM) and wrap them for the pair's stop set."""
    stop_ids = ar_pair(entry, pair).stop_ids
    model, tokenizer = load_nemotron(entry, dtype, device=device)
    adapter = NemotronARAdapter(model, name=entry["hf_id"], stop_ids=stop_ids, **adapter_kwargs)
    return adapter, tokenizer
