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

from dllm_planners.decoding.types import (
    REASON_PREFILL_ARGMAX,
    DecodeState,
    Forced,
    ForwardCost,
    Prefill,
    StepView,
    Window,
)
from dllm_planners.models.ar import ARAdapter, ar_pair
from dllm_planners.models.nemotron import PAD_ID, STOP_ID, diffusion_mode, load_nemotron


class NemotronARAdapter(ARAdapter):
    """`ARAdapter`'s contract (spec, sentinel, device and cache checks) over the remote encoder
    and diffusion head in AR mode, instead of an HF causal LM's `forward`."""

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

    def _logits(self, input_ids: torch.Tensor, start: int, cache: Any) -> torch.Tensor:
        """One encoder forward in AR mode feeding `input_ids` [1, n] at positions
        `start .. start + n - 1`; returns the logits of the last position, [vocab]."""
        cache_position = torch.arange(start, start + input_ids.shape[1], device=input_ids.device)
        with diffusion_mode(self.model, on=False):
            out = self.model.encoder(
                input_ids=input_ids,
                position_ids=cache_position.unsqueeze(0),
                past_key_values=cache,
                use_cache=True,
                cache_position=cache_position,
            )
            return self.model.diffusion_head(out.last_hidden_state[:, -1:, :])[0, -1]

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        from transformers import DynamicCache

        self._check_device(prompt_ids)
        n = int(prompt_ids.numel())
        cache = DynamicCache()
        logits = self._logits(prompt_ids.unsqueeze(0), 0, cache)
        tok = int(torch.argmax(logits))  # ar_generate: argmax of the logits (ties: first index)
        conf = float(torch.softmax(logits.float(), dim=-1)[tok])
        forced = Forced(pos=n, token=tok, conf=conf, reason=REASON_PREFILL_ARGMAX)
        return Prefill(cache=cache, cost=ForwardCost(n, n, 1), forced=(forced,))

    @torch.no_grad()
    def forward_window(self, state: DecodeState, window: Window) -> StepView:
        self._check_device(state.tokens)
        slot = window.start
        if window.end != slot + 1:
            raise ValueError(f"AR windows hold one slot, got [{window.start}, {window.end})")
        fed = state.tokens[slot - 1 : slot]
        if int(fed[0]) == self.spec.mask_id:
            raise ValueError(f"slot {slot - 1} still holds the sentinel; it must never be fed")
        cache_len = int(state.cache.get_seq_length())
        if cache_len != slot - 1:
            raise ValueError(f"cache holds {cache_len} tokens but slot {slot} needs {slot - 1}")
        logits = self._logits(fed.unsqueeze(0), slot - 1, state.cache)  # slot-1 predicts slot
        probs = torch.softmax(logits.float(), dim=-1)
        top_p, top_ids = torch.topk(probs, min(self.top_k, probs.shape[-1]))
        tok = logits.argmax().reshape(1)  # as ar_generate (ties: first index)
        entropy = -(probs * torch.log(probs.clamp_min(1e-30))).sum()
        return StepView(
            pos=torch.tensor([slot], device=state.tokens.device),
            tok=tok,
            conf=probs[tok],
            entropy=entropy.reshape(1),
            top_ids=top_ids.unsqueeze(0),
            top_p=top_p.unsqueeze(0),
            cost=ForwardCost(1, cache_len + 1, 1),
        )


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
