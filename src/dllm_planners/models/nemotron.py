"""Nemotron-Labs-Diffusion-3B: constants, loader and the diffusion / AR mode switch.

The remote code (pinned by the registry revision) lets one set of weights run as a block-diffusion
model or as an autoregressive model; the switch is the `diffusion_lm` flag on each layer's
`self_attn` [sourced: modeling_nemotron_labs_diffusion.py of nvidia/Nemotron-Labs-Diffusion-3B at
revision 0d51902d, read 2026-11-27: `generate` sets it False for the causal prefill and True for
the block, `ar_generate` sets it False, both through
`for layer in self.encoder.layers: if hasattr(layer.self_attn, "diffusion_lm")`]. MASK_ID, STOP_ID
and BOS_ID are `mask_token_id`, `eos_token_id` and `bos_token_id` and BLOCK is `block_size` of the
pinned config.json [sourced: same revision]; PAD_ID = 0 is the tokenizer's `<unk>` token
[sourced: tokenizer of the same revision, read 2026-11-27].
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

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
from dllm_planners.models.nemotron_lora import apply_adapter_mode, attach_adapter, requires_step
from dllm_planners.models.registry import ROOT

BLOCK = 32
MASK_ID = 100
STOP_ID = 11
BOS_ID = 1
PAD_ID = 0


def load_nemotron(
    entry: dict[str, Any], dtype: torch.dtype, *, device: str = "cuda"
) -> tuple[Any, PreTrainedTokenizerBase]:
    """Load tokenizer and weights pinned by the registry entry; the model is in eval mode. An
    adapter entry (`adapter_of`, resolved by the registry) also gets its PEFT adapter attached
    (`models/nemotron_lora.py`): fingerprint checked, `step.json` required for `*-ft-*` keys."""
    import transformers

    common = {"revision": entry["revision"], "trust_remote_code": entry["trust_remote_code"]}
    tokenizer = transformers.AutoTokenizer.from_pretrained(entry["hf_id"], **common)
    loader = getattr(transformers, entry["loader"])
    model = loader.from_pretrained(entry["hf_id"], dtype=dtype, **common).to(device)
    if "adapter_of" in entry:
        model = attach_adapter(
            model,
            entry.get("adapter"),
            root=ROOT,
            require_step=requires_step(entry["adapter_key"]),
        )
    return model.eval(), tokenizer


@contextmanager
def diffusion_mode(model: Any, on: bool) -> Iterator[None]:
    """Set `self_attn.diffusion_lm = on` on every encoder layer that has the attribute, and
    restore each layer's previous value on exit, also when the body raises.

    A model holding PEFT LoRA layers (an attached adapter, or a fresh LoRA a trainer made) also
    gets its adapter enabled iff `on`, unless `adapter_forced_off` is active, and restored on exit
    (`nemotron_lora.apply_adapter_mode`): the adapter runs only in bidirectional forwards. Takes
    the bare model or its PEFT wrapper. Models without LoRA layers are untouched."""
    attns = [
        layer.self_attn
        for layer in model.encoder.layers
        if hasattr(layer.self_attn, "diffusion_lm")
    ]
    previous = [attn.diffusion_lm for attn in attns]
    for attn in attns:
        attn.diffusion_lm = on
    try:
        with apply_adapter_mode(model, on):
            yield
    finally:
        for attn, value in zip(attns, previous, strict=True):
            attn.diffusion_lm = value


# Token strings of MASK_ID and STOP_ID [sourced: tokenizer.json `added_tokens` at the pinned
# revision, read 2026-11-27]; the adapter loader checks them against the loaded tokenizer.
MASK_TOKEN = "<SPECIAL_100>"
STOP_TOKEN = "<|im_end|>"


def check_conf_scale(conf_scale: float) -> None:
    """Raise ValueError unless `conf_scale` is a finite number > 0 (a bool is refused)."""
    ok = isinstance(conf_scale, int | float) and not isinstance(conf_scale, bool)
    if not ok or not math.isfinite(conf_scale) or conf_scale <= 0:
        raise ValueError(f"conf_scale must be a finite number > 0, got {conf_scale!r}")


def block_view(
    logits: torch.Tensor,
    block: torch.Tensor,
    start: int,
    n_ctx: int,
    *,
    mask_id: int,
    softmax_dtype: torch.dtype | None,
    top_k: int,
    conf_scale: float = 1.0,
) -> StepView:
    """The `StepView` of one denoise forward from the block's logits `[q, vocab]`: argmax over
    the logits, not the probabilities (L841-842); `conf` is the softmax probability of the argmax
    (L845-846) in the softmax dtype (the model dtype unless `softmax_dtype` is given); entropy and
    top-k over the masked candidates in float32. `start` is the absolute position of the block's
    first slot and `n_ctx` the cache length it is fed against. Shared by `NemotronAdapter` and the
    batched decoder (`models/nemotron_batch.py`), so both build reveals the same way.

    `conf_scale` s (the D2 diagnostic of the Spanish fine-tune design): `conf`, `top_p` and
    `entropy` come from softmax(s * logits), the product taken in the softmax dtype; the token
    stays the argmax of the raw logits (s > 0 does not move it). 1.0, the default, is the official
    softmax: the logits are not multiplied at all. Forced reveals (prefill, commit) never see it."""
    check_conf_scale(conf_scale)
    x0 = logits.argmax(dim=-1)
    if softmax_dtype is not None:
        logits = logits.to(softmax_dtype)
    if conf_scale != 1.0:
        logits = logits * conf_scale
    probs = torch.softmax(logits, dim=-1)
    x0_p = torch.gather(probs, -1, x0.unsqueeze(-1)).squeeze(-1)
    cand = torch.nonzero(block == mask_id).flatten()
    cand_probs = probs[cand].float()
    top_p, top_ids = torch.topk(cand_probs, min(top_k, cand_probs.shape[-1]), dim=-1)
    entropy = -(cand_probs * torch.log(cand_probs.clamp_min(1e-30))).sum(dim=-1)
    q = int(block.numel())
    return StepView(
        pos=cand + start,
        tok=x0[cand],
        conf=x0_p[cand],
        entropy=entropy,
        top_ids=top_ids,
        top_p=top_p,
        cost=ForwardCost(q, n_ctx + q, q),
    )


class NemotronAdapter:
    """Block-diffusion adapter for the single-sample loop (B = 1), greedy, `causal_context=True`.

    Primitives mirror `generate` of the pinned remote code [sourced:
    modeling_nemotron_labs_diffusion.py of nvidia/Nemotron-Labs-Diffusion-3B at revision 0d51902d,
    L380-529] so the loop with `PromptAlignedBlocks` reproduces it:
    - `prefill`: causal pass over the prompt with diffusion off, KV cache kept (L422-427); the
      argmax of the last logit is forced at position n, the first position of block 0 (L429-442).
    - `forward_window`: diffusion on, the block's 32 positions against the cache with
      `use_cache=False`, so the cache is not updated (L477-481). No logit shift: the logit at i
      predicts position i. `conf` is the softmax probability of the argmax (L845-846), in the
      softmax dtype (the model dtype unless `softmax_dtype` is given), of softmax(s * logits)
      when `conf_scale` s is given (`block_view`; 1.0 is the official softmax).
    - `after_window`: causal pass over the committed block with diffusion off, cache updated
      (L502-511); the argmax of its last logit is forced at the next block's first position
      (L513-519). After the final block (block end at `prompt_len + max_new_tokens`) the
      commit forward still runs and counts as a commit, as in the official generate (L511), but
      no token is forced: the official code discards that seed, and a decode never writes past
      `prompt_len + max_new_tokens`. That is why the adapter needs `max_new_tokens`.

    Every forward sets the mode flag with `diffusion_mode` and restores each layer's previous
    value afterwards, also when the forward raises (the remote `generate` leaves it True).

    NFE vs the official `generate` at a stop token: the loop does no work once the stop is
    settled, so our NFE can be below the official `nfe` in two edge cases, with identical tokens
    up to the first stop:
    (1) a block that ends settled by the stop, a gap of 1: the official code still runs its
    commit forward (L501-511), the loop skips it (decoding/loop.py L286-287) [derived from the
    code];
    (2) a block whose first (forced) token is the stop, a gap of 2: the official code still runs
    one denoise forward in it (L472-481) and then its commit forward, the loop runs neither (the
    block is already settled, or `any_stop` ends the run at the block head) [derived from the
    code; reproduced on CPU with a head biased towards the stop].
    On the real weights in bf16 our NFE was also 1 ABOVE the official one on 1 of 4 MGSM prompts,
    with identical tokens [measured: tests/gpu/test_nemotron_gpu.py on the L4, 2026-11-28];
    attributed to numeric shifts of the reveal schedule near the threshold, the two runs taking
    slightly different logits [hypothesis, not isolated]."""

    def __init__(
        self,
        model: Any,
        *,
        max_new_tokens: int,
        top_k: int = 5,
        mask_id: int = MASK_ID,
        stop_id: int = STOP_ID,
        softmax_dtype: torch.dtype | None = None,
        conf_scale: float = 1.0,
    ) -> None:
        check_conf_scale(conf_scale)
        if max_new_tokens < BLOCK or max_new_tokens % BLOCK != 0:
            raise ValueError(
                f"max_new_tokens must be a positive multiple of {BLOCK}, got {max_new_tokens}"
            )
        self.max_new_tokens = max_new_tokens
        self.model = model
        self.top_k = top_k
        self.softmax_dtype = softmax_dtype
        self.conf_scale = conf_scale
        self.spec = ModelSpec(
            name="nemotron-labs-diffusion",
            mask_id=mask_id,
            stop_ids=(stop_id,),
            native_block=BLOCK,
            logit_shift=False,
        )

    @staticmethod
    def _cache_len(cache: Any) -> int:
        return 0 if cache is None else int(cache.get_seq_length())

    def _check_device(self, tokens: torch.Tensor) -> None:
        """Raise if the loop's tokens live on another device than the model (as the v2 adapter)."""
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

    def _check_window(self, state: DecodeState, window: Window) -> int:
        """Return the cache length, raising if it differs from the block start or if the window
        is not one whole block (RoPE positions come from the cache length)."""
        whole = (window.start, window.end) == (window.block_start, window.block_end)
        if not whole or window.block_end - window.block_start != BLOCK:
            raise ValueError(f"window {window} is not one whole block of {BLOCK} positions")
        n_ctx = self._cache_len(state.cache)
        if n_ctx != window.block_start:
            raise ValueError(
                f"cache holds {n_ctx} tokens but the window's block starts at "
                f"{window.block_start}; they must agree"
            )
        return n_ctx

    @staticmethod
    def _forced(last_logits: torch.Tensor, pos: int, reason: str) -> Forced:
        """Greedy seed: argmax of the last logit (L435, L519)."""
        logits = last_logits[0]
        tok = int(torch.argmax(logits))
        conf = float(torch.softmax(logits.float(), dim=-1)[tok])
        return Forced(pos=pos, token=tok, conf=conf, reason=reason)

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        self._check_device(prompt_ids)
        n = int(prompt_ids.numel())
        with diffusion_mode(self.model, on=False):
            out = self.model(prompt_ids.unsqueeze(0), use_cache=True, use_causal_mask=True)
        forced = self._forced(out.logits[:, -1], n, REASON_PREFILL_ARGMAX)
        return Prefill(cache=out.past_key_values, cost=ForwardCost(n, n, n), forced=(forced,))

    @torch.no_grad()
    def forward_window(self, state: DecodeState, window: Window) -> StepView:
        self._check_device(state.tokens)
        n_ctx = self._check_window(state, window)
        block = state.tokens[window.block_start : window.block_end]
        with diffusion_mode(self.model, on=True):
            out = self.model(block.unsqueeze(0), past_key_values=state.cache, use_cache=False)
        return block_view(
            out.logits[0],
            block,
            window.start,
            n_ctx,
            mask_id=self.spec.mask_id,
            softmax_dtype=self.softmax_dtype,
            top_k=self.top_k,
            conf_scale=self.conf_scale,
        )

    @torch.no_grad()
    def after_window(self, state: DecodeState, window: Window) -> Commit:
        """Commit forward. `Commit.cache` is the cache object the model updated in place."""
        self._check_device(state.tokens)
        n_ctx = self._check_window(state, window)
        block = state.tokens[window.block_start : window.block_end]
        with diffusion_mode(self.model, on=False):
            out = self.model(
                block.unsqueeze(0),
                past_key_values=state.cache,
                use_cache=True,
                use_causal_mask=True,
            )
        q = int(block.numel())
        cost = ForwardCost(q, n_ctx + q, q)
        if window.block_end >= state.prompt_len + self.max_new_tokens:  # final block: no seed
            return Commit(cache=out.past_key_values, cost=cost)
        forced = self._forced(out.logits[:, -1], window.block_end, REASON_COMMIT_ARGMAX)
        return Commit(cache=out.past_key_values, cost=cost, forced=(forced,))


def load_nemotron_adapter(
    entry: dict[str, Any],
    dtype: torch.dtype,
    *,
    device: str = "cuda",
    **adapter_kwargs: Any,
) -> tuple[NemotronAdapter, PreTrainedTokenizerBase]:
    """`load_nemotron` wrapped in the adapter; the mask and stop ids are checked against the
    registry entry and the tokenizer instead of assumed."""
    model, tokenizer = load_nemotron(entry, dtype, device=device)
    if entry["mask_token_id"] != MASK_ID:
        raise ValueError(f"registry mask_token_id {entry['mask_token_id']} is not {MASK_ID}")
    if tokenizer.convert_ids_to_tokens(MASK_ID) != MASK_TOKEN:
        raise ValueError(f"id {MASK_ID} is not {MASK_TOKEN!r} in this tokenizer")
    if tokenizer.convert_tokens_to_ids(STOP_TOKEN) != STOP_ID:
        raise ValueError(f"{STOP_TOKEN!r} is not id {STOP_ID} in this tokenizer")
    return NemotronAdapter(model, **adapter_kwargs), tokenizer
