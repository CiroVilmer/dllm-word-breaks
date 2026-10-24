"""Adapter for masked diffusion LMs decoded like the dLLM library's `MDLMSampler` (full diffusion,
no cache, no prefill, no commit). Used by Qwen3-0.6B MDLM and LLaDA-8B-Instruct.

Mirrors one forward-and-score step of `MDLMSampler.sample()` for batch size 1, temperature 0 and
`remasking="low_confidence"`, so that the generic loop with `SingleWindow` or `GenerationBlocks`
reproduces its canvas and its number of forwards [sourced: dllm/core/samplers/mdlm.py at
https://github.com/ZHZisZZ/dllm commit ca176752fbceec49c6b4777a2c18ae88e4eb10ed: canvas
L107-L117, forward L175-L177, `suppress_tokens` L179-L181, argmax L187-L190,
`begin_suppress_tokens` L192-L194, confidence L196-L201, masked candidates L214-L217].

Per step the model sees the whole canvas (prompt plus every generated slot) with an all-ones
attention mask, exactly like the sampler (`self.model(x, attention_mask=attention_mask)`). The
token is the argmax of the logits (not of the softmax) and the confidence is the softmax
probability of that token, both over the full sequence and in the model dtype, as in the sampler.

Suppressed ids: `suppress_ids` get `-inf` before the argmax (never chosen); `begin_suppress_ids`
get `-inf` after the argmax and before the softmax, so they can still be chosen but with
confidence 0, i.e. last. LLaDA's `logits_eos_inf` and `confidence_eos_eot_inf` are these two at
temperature 0 [vault/10-research/investigations/2026-10-24-large-model-adapters.md].
"""

from __future__ import annotations

from typing import Any

import torch

from dllm_planners.decoding.types import (
    DecodeState,
    ForwardCost,
    ModelSpec,
    Prefill,
    StepView,
    Window,
)


class MDLMAdapter:
    def __init__(
        self,
        model: Any,
        *,
        name: str,
        mask_id: int,
        stop_ids: tuple[int, ...],
        suppress_ids: tuple[int, ...] = (),
        begin_suppress_ids: tuple[int, ...] = (),
        softmax_dtype: torch.dtype | None = None,
        top_k: int = 5,
    ) -> None:
        if not stop_ids:
            raise ValueError("stop_ids must not be empty")
        self.model = model
        self.suppress_ids = tuple(suppress_ids)
        self.begin_suppress_ids = tuple(begin_suppress_ids)
        self.softmax_dtype = softmax_dtype
        self.top_k = top_k
        self.spec = ModelSpec(
            name=name,
            mask_id=mask_id,
            stop_ids=tuple(stop_ids),
            native_block=None,
            logit_shift=False,
        )

    def _check_device(self, tokens: torch.Tensor) -> None:
        """Raise if the loop's tokens live on another device than the model (see the v2 adapter)."""
        model_device = getattr(self.model, "device", None)
        if model_device is None:
            return
        model_device = torch.device(model_device)
        same_index = (
            model_device.index is None
            or tokens.device.index is None
            or model_device.index == tokens.device.index
        )
        if model_device.type != tokens.device.type or not same_index:
            raise ValueError(
                f"tokens are on {tokens.device} but the model is on {model_device}; "
                "place the prompt on the model's device before decode()"
            )

    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        """No prefill: every step reprocesses the whole sequence."""
        self._check_device(prompt_ids)
        return Prefill(cache=None, cost=None)

    @torch.no_grad()
    def forward_window(self, state: DecodeState, window: Window) -> StepView:
        self._check_device(state.tokens)
        seq_len = int(state.tokens.numel())
        if window.block_end != seq_len:
            raise ValueError(
                f"the model is fed the whole canvas, so the window must end it: block_end="
                f"{window.block_end}, canvas length {seq_len} (use SingleWindow)"
            )
        canvas = state.tokens.unsqueeze(0)
        attention_mask = torch.ones_like(canvas)  # sample(): all ones for batch size 1
        logits = self.model(canvas, attention_mask=attention_mask).logits  # [1, T, V]
        for token_id in self.suppress_ids:  # sample(): suppress_tokens, before the argmax
            logits[:, :, token_id] = -torch.inf
        x0 = torch.argmax(logits, dim=-1)  # temperature 0: the Gumbel step returns the logits
        for token_id in self.begin_suppress_ids:  # sample(): begin_suppress_tokens, after it
            logits[:, :, token_id] = -torch.inf
        probs_in = logits if self.softmax_dtype is None else logits.to(self.softmax_dtype)
        probs = torch.softmax(probs_in, dim=-1)
        x0_p = torch.gather(probs, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
        cand = torch.nonzero(state.tokens[window.start : window.end] == self.spec.mask_id)
        pos = cand.flatten() + window.start
        cand_probs = probs[0, pos].float()
        top_p, top_ids = torch.topk(cand_probs, min(self.top_k, cand_probs.shape[-1]), dim=-1)
        entropy = -(cand_probs * torch.log(cand_probs.clamp_min(1e-30))).sum(dim=-1)
        return StepView(
            pos=pos,
            tok=x0[0, pos],
            conf=x0_p[0, pos],
            entropy=entropy,
            top_ids=top_ids,
            top_p=top_p,
            cost=ForwardCost(seq_len, seq_len, seq_len),
        )

    def after_window(self, state: DecodeState, window: Window) -> None:
        """Nothing to commit: there is no cache and no forced reveal."""
        return None
