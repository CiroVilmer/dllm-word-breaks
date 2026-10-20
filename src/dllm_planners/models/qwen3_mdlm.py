"""Qwen3-0.6B-diffusion-mdlm adapter (full diffusion, no cache, no prefill, no commit).

Mirrors one forward-and-score step of the dLLM library's `MDLMSampler.sample()` for batch size 1,
temperature 0, `remasking="low_confidence"` and a single block, so that the generic loop with
`SingleWindow` reproduces its canvas and its number of forwards [sourced: dllm/core/samplers/mdlm.py
at https://github.com/ZHZisZZ/dllm commit ca176752fbceec49c6b4777a2c18ae88e4eb10ed: canvas
L107-L117, forward L175-L177, `suppress_tokens` L179-L181, argmax L187-L190, confidence L196-L201,
masked candidates L214-L217]. Model: dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1 at revision
c8d24a3f4adaeef46881b450e1bf7d1005203bd7 (bidirectional attention, no logit shift).

Per step the model sees the whole canvas (prompt plus every generated slot) with an all-ones
attention mask, exactly like the sampler (`self.model(x, attention_mask=attention_mask)`). The
token is the argmax of the logits (not of the softmax) and the confidence is the softmax
probability of that token, both over the full sequence and in the model dtype, as in the sampler.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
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


class Qwen3MDLMAdapter:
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
        self.model = model
        self.softmax_dtype = softmax_dtype
        self.top_k = top_k
        self.exclude_mask_logit = exclude_mask_logit
        self.spec = ModelSpec(
            name="qwen3-0.6b-mdlm",
            mask_id=mask_id,
            stop_ids=(stop_id,),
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
        if self.exclude_mask_logit:  # sample(): suppress_tokens=[mask_id], before argmax/softmax
            logits[:, :, self.spec.mask_id] = -torch.inf
        x0 = torch.argmax(logits, dim=-1)  # temperature 0: the Gumbel step returns the logits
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
