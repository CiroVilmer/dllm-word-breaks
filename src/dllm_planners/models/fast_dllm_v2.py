"""Fast-dLLM v2 adapter (block diffusion), use_block_cache=False only.

Primitives mirror Fast_dLLM_QwenForCausalLM.generate() [sourced: modeling.py of
Efficient-Large-Model/Fast_dLLM_v2_1.5B at revision 25093b6f63300adfd57f72145083c8a528fe4f16,
L653-822] so that the generic loop reproduces its output under greedy decoding. Details and the
line-by-line mapping are in docs/plans/2026-10-19-harness-core.md (Task 8).

The softmax runs in the model dtype by default (what the official code does); pass
`softmax_dtype=torch.float32` for a production run that does not need bit parity.
"""

from __future__ import annotations

from typing import Any

import torch

from dllm_planners.decoding.types import (
    REASON_COMMIT_ARGMAX,
    REASON_PREFILL_ARGMAX,
    Commit,
    DecodeState,
    Forced,
    ForwardCost,
    ModelSpec,
    Prefill,
    StepView,
    Window,
)

BLOCK = 32
MASK_TOKEN = "|<MASK>|"
STOP_TOKEN = "<|im_end|>"
STOP_TOKEN_ID = 151645


class FastDLLMv2Adapter:
    def __init__(
        self,
        model: Any,
        *,
        mask_id: int = 151665,
        stop_id: int = STOP_TOKEN_ID,
        softmax_dtype: torch.dtype | None = None,
        top_k: int = 5,
        exclude_mask_logit: bool = False,
    ) -> None:
        self.model = model
        self.softmax_dtype = softmax_dtype
        self.top_k = top_k
        self.exclude_mask_logit = exclude_mask_logit
        self.spec = ModelSpec(
            name="fast-dllm-v2",
            mask_id=mask_id,
            stop_ids=(stop_id,),
            native_block=BLOCK,
            logit_shift=True,
        )

    @staticmethod
    def _cache_len(cache: Any) -> int:
        return 0 if cache is None else int(cache.get_seq_length())

    def _check_device(self, tokens: torch.Tensor) -> None:
        """Raise if the loop's tokens live on another device than the model.

        The loop owns `state.tokens` (candidate indexing, reveals, CUDA-synced timing all use its
        device), so the adapter refuses a mismatch instead of silently moving a copy. The runner
        places the prompt on the model's device. Models without a `device` attribute are skipped."""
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

    def _check_aligned(self, state: DecodeState, window: Window) -> int:
        """Return the cache length, raising if it differs from the window's block start.

        The official attention mask and RoPE positions assume the fed block starts exactly where
        the cache ends [sourced: modeling.py forward, past_key_values_length].

        One official quirk is kept for parity: a prompt of exactly BLOCK tokens gets no prefill
        (modeling.py L684, `n <= BLOCK`) yet its first block starts at BLOCK, so the prompt never
        enters the cache and every later block sits BLOCK positions ahead of it [derived from the
        oracle transcription tests/support/official_v2.py, not run on the real model]."""
        n_ctx = self._cache_len(state.cache)
        expected = window.block_start - (BLOCK if state.prompt_len == BLOCK else 0)
        if n_ctx != expected:
            raise ValueError(
                f"cache holds {n_ctx} tokens but the window's block starts at "
                f"{window.block_start}; they must agree"
            )
        return n_ctx

    def _probs(self, logits: torch.Tensor) -> torch.Tensor:
        if self.exclude_mask_logit:
            logits = logits.clone()
            logits[..., self.spec.mask_id] = float("-inf")
        if self.softmax_dtype is not None:
            logits = logits.to(self.softmax_dtype)
        return torch.softmax(logits, dim=-1)

    def _forced(self, last_logits: torch.Tensor, pos: int, reason: str) -> Forced:
        """argmax of the last logit (no shift, no threshold) [sourced: modeling.py L698, L745]."""
        logits = last_logits[0]
        if self.exclude_mask_logit:
            logits = logits.clone()
            logits[self.spec.mask_id] = float("-inf")
        tok = int(torch.argmax(logits))
        conf = float(torch.softmax(logits.float(), dim=-1)[tok])
        return Forced(pos=pos, token=tok, conf=conf, reason=reason)

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        self._check_device(prompt_ids)
        n = int(prompt_ids.numel())
        if n <= BLOCK:  # modeling.py L684: no prefill for short prompts, cache stays None
            return Prefill(cache=None, cost=None)
        usable = n // BLOCK * BLOCK
        out = self.model(
            input_ids=prompt_ids[:usable].unsqueeze(0),
            use_cache=True,
            update_past_key_values=True,
            block_size=BLOCK,
        )
        forced: tuple[Forced, ...] = ()
        if n % BLOCK == 0:  # modeling.py L698-699
            forced = (self._forced(out.logits[:, -1], n, REASON_PREFILL_ARGMAX),)
        return Prefill(
            cache=out.past_key_values, cost=ForwardCost(usable, usable, usable), forced=forced
        )

    @torch.no_grad()
    def forward_window(self, state: DecodeState, window: Window) -> StepView:
        self._check_device(state.tokens)
        n_ctx = self._check_aligned(state, window)
        block_ids = state.tokens[window.block_start : window.block_end].unsqueeze(0)
        out = self.model(
            input_ids=block_ids,
            use_cache=True,
            past_key_values=state.cache,
            update_past_key_values=False,
        )
        logits = torch.cat([out.logits[:, :1, :], out.logits[:, :-1, :]], dim=1)  # L795
        lo = window.start - window.block_start
        hi = window.end - window.block_start
        probs = self._probs(logits[:, lo:hi])  # sliced first, then softmax (L798, L839-841)
        x1 = probs.argmax(dim=-1)
        x1_p = torch.gather(probs, -1, x1.unsqueeze(-1)).squeeze(-1)
        cand = torch.nonzero(state.tokens[window.start : window.end] == self.spec.mask_id)
        cand = cand.flatten()
        cand_probs = probs[0, cand].float()
        top_p, top_ids = torch.topk(cand_probs, min(self.top_k, cand_probs.shape[-1]), dim=-1)
        entropy = -(cand_probs * torch.log(cand_probs.clamp_min(1e-30))).sum(dim=-1)
        q = int(block_ids.shape[1])
        return StepView(
            pos=cand + window.start,
            tok=x1[0, cand],
            conf=x1_p[0, cand],
            entropy=entropy,
            top_ids=top_ids,
            top_p=top_p,
            cost=ForwardCost(q, n_ctx + q, q),
        )

    @torch.no_grad()
    def after_window(self, state: DecodeState, window: Window) -> Commit | None:
        """Commit forward. `Commit.cache` is the same object the model mutated in place, not a
        snapshot: do not rely on an earlier reference keeping its old contents."""
        self._check_device(state.tokens)
        n_ctx_before = self._check_aligned(state, window)
        block_ids = state.tokens[window.block_start : window.block_end].unsqueeze(0)
        out = self.model(
            input_ids=block_ids,
            use_cache=True,
            past_key_values=state.cache,
            update_past_key_values=True,
            block_size=BLOCK,
        )
        forced = self._forced(out.logits[:, -1], window.block_end, REASON_COMMIT_ARGMAX)
        q = int(block_ids.shape[1])
        return Commit(
            cache=out.past_key_values,
            cost=ForwardCost(q, n_ctx_before + q, q),
            forced=(forced,),
        )


def load_fast_dllm_v2(
    entry: dict[str, Any],
    dtype: torch.dtype,
    *,
    device: str = "cuda",
    **adapter_kwargs: Any,
) -> tuple[FastDLLMv2Adapter, Any]:
    """Load tokenizer and weights pinned by the registry entry and wrap them in the adapter.

    Verifies the mask and stop ids against the tokenizer instead of assuming them. `dtype` is
    chosen by the caller (the registry's `default_dtype: auto` is resolved by
    `dllm_planners.runs.resolve_dtype`)."""
    import transformers

    common = {"revision": entry["revision"], "trust_remote_code": entry["trust_remote_code"]}
    tokenizer = transformers.AutoTokenizer.from_pretrained(entry["hf_id"], **common)
    mask_id = entry["mask_token_id"]
    if tokenizer.convert_ids_to_tokens(mask_id) != MASK_TOKEN:
        raise ValueError(f"id {mask_id} is not {MASK_TOKEN!r} in this tokenizer")
    if tokenizer.convert_tokens_to_ids(STOP_TOKEN) != STOP_TOKEN_ID:
        raise ValueError(f"{STOP_TOKEN!r} is not id {STOP_TOKEN_ID} in this tokenizer")
    loader = getattr(transformers, entry["loader"])
    model = loader.from_pretrained(entry["hf_id"], dtype=dtype, **common).to(device).eval()
    return FastDLLMv2Adapter(model, mask_id=mask_id, **adapter_kwargs), tokenizer
