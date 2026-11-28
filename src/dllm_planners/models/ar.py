"""Autoregressive (AR) adapter: a greedy causal LM driven by the same single decode loop.

Design (docs/plans/2026-10-27-ar-baselines.md, Task 2). The prefill is one forward over the whole
prompt and forces the first token (argmax of the last logits, appended at position P). Every later
token is one counted forward that feeds only the previous token with an HF `DynamicCache`, which
the forward mutates in place (as the Fast-dLLM v2 adapter's cache does). `OneSlotWindow` supplies
one sentinel slot per token; the sentinel is `vocab_size`, outside the logit range, so argmax can
never emit it, and the adapter refuses to feed it. Nothing branches on `ModelSpec.logit_shift`;
`True` records that the logit at slot-1 predicts slot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

from dllm_planners.decoding.types import (
    REASON_PREFILL_ARGMAX,
    DecodeState,
    Forced,
    ForwardCost,
    ModelSpec,
    Prefill,
    StepView,
    Window,
)

# Token names checked in `load_ar` for the ids we know by name (other ids are only range-checked).
KNOWN_STOP_TOKENS = {
    151645: "<|im_end|>",
    151643: "<|endoftext|>",
    128009: "<|eot_id|>",
}


@dataclass(frozen=True)
class PairSpec:
    """What one registry `pairs` entry fixes for an AR model run as the control of a dLLM."""

    stop_ids: tuple[int, ...]
    prompt: Literal["dllm-ids", "own-template"]
    dllm: str


def ar_pair(entry: dict[str, Any], pairs_with: str) -> PairSpec:
    """The stop set and prompt source the registry fixes for the pair (AR entry, dLLM key)."""
    pairs = entry.get("pairs") or {}
    if pairs_with not in pairs:
        raise ValueError(f"{pairs_with!r} is not a paired dLLM of this entry: {sorted(pairs)}")
    pair = pairs[pairs_with]
    return PairSpec(stop_ids=tuple(pair["stop_ids"]), prompt=pair["prompt"], dllm=pairs_with)


def harness_generation_config(stop_ids: tuple[int, ...], pad_id: int, max_new_tokens: int) -> Any:
    """Every generation parameter explicit (greedy, no penalty, no filtering), so that no value of
    a repo's `generation_config.json` leaks into `model.generate`. `None` disables a sampling
    parameter: transformers 4.57.6 accepts `temperature=None`, `top_p=None` and `top_k=None`
    [measured: tests/unit/test_generation_config.py]. The model's own config is never patched."""
    import transformers

    return transformers.GenerationConfig(
        do_sample=False,
        num_beams=1,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
        eos_token_id=list(stop_ids),
        pad_token_id=pad_id,
        max_new_tokens=max_new_tokens,
    )


def generate_greedy(
    model: Any, input_ids: torch.Tensor, stop_ids: tuple[int, ...], pad_id: int, max_new_tokens: int
) -> list[int]:
    """`model.generate` under the harness config, the reference the AR loop is checked against.

    `use_model_defaults=False` is required: with a passed config, transformers 4.57.6 overwrites
    every field that equals the library default (`do_sample=False`, `repetition_penalty=1.0`) with
    the model's own `generation_config` value, so a repo's `repetition_penalty: 1.05` or
    `do_sample: true` would leak in even though the config is explicit [measured:
    tests/oracle/test_ar_tiny_parity.py::test_ar_generation_config_leak, warning "default values
    have been modified to match model-specific defaults"]. `input_ids` is 1-D; returns prompt +
    generated ids."""
    cfg = harness_generation_config(stop_ids, pad_id, max_new_tokens)
    with torch.no_grad():
        out = model.generate(
            input_ids.unsqueeze(0), generation_config=cfg, use_model_defaults=False
        )
    return out[0].tolist()


class ARAdapter:
    def __init__(
        self,
        model: Any,
        *,
        name: str,
        stop_ids: tuple[int, ...],
        pad_id: int | None = None,
        top_k: int = 5,
    ) -> None:
        self.model = model
        self.top_k = top_k
        self.pad_id = stop_ids[0] if pad_id is None else pad_id
        self.spec = ModelSpec(
            name=name,
            mask_id=int(model.config.vocab_size),  # sentinel, never fed and never an argmax
            stop_ids=tuple(stop_ids),
            native_block=None,
            logit_shift=True,
        )

    @property
    def attn_implementation(self) -> str:
        return str(getattr(self.model.config, "_attn_implementation", "unknown"))

    def decoding_record(self, max_new_tokens: int) -> dict[str, Any]:
        """The effective decoding parameters, for `manifest.regime.decoding`."""
        cfg = harness_generation_config(self.spec.stop_ids, self.pad_id, max_new_tokens)
        return {
            "do_sample": cfg.do_sample,
            "num_beams": cfg.num_beams,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "repetition_penalty": cfg.repetition_penalty,
            "eos_token_id": list(cfg.eos_token_id),
            "pad_token_id": cfg.pad_token_id,
            "max_new_tokens": cfg.max_new_tokens,
            "attn_implementation": self.attn_implementation,
            "cache": "DynamicCache",
        }

    def _check_device(self, tokens: torch.Tensor) -> None:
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

    # What the greedy token is the argmax of: "probs" (the float32 softmax, as here and in HF
    # `generate`) or "logits" (the raw logits in the model dtype, as a remote `ar_generate` does).
    # Both pick the first index on ties.
    argmax_over: Literal["probs", "logits"] = "probs"

    def _last_logits(self, input_ids: torch.Tensor, start: int, cache: Any) -> tuple[Any, Any]:
        """One forward feeding `input_ids` [1, n] at positions `start .. start + n - 1` over
        `cache` (None for the prefill); returns the logits of the last position [vocab] and the
        cache (the HF `DynamicCache` is mutated in place). Subclasses override this hook only."""
        if cache is None:
            # `logits_to_keep=1` computes the last position only, as `generate` does; it is what
            # `n_logit_pos=1` in `prefill` records (the default 0 would compute one row per token)
            out = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        else:
            out = self.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        return out.logits[0, -1], out.past_key_values

    def _argmax(self, logits: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        return (probs if self.argmax_over == "probs" else logits).argmax()

    @staticmethod
    def step_view(
        logits: torch.Tensor,
        slot: int,
        cache_len: int,
        *,
        top_k: int,
        argmax_over: Literal["probs", "logits"],
    ) -> StepView:
        """The `StepView` of one AR step from the last logits `[vocab]` (the logit at `slot - 1`
        predicts `slot`, over a cache of `cache_len` tokens). Shared with the batched Nemotron AR
        decoder (`models/nemotron_batch.py`), so both build reveals the same way."""
        probs = torch.softmax(logits.float(), dim=-1)
        top_p, top_ids = torch.topk(probs, min(top_k, probs.shape[-1]))
        # greedy as prefill (ties: first index)
        tok = (probs if argmax_over == "probs" else logits).argmax().reshape(1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-30))).sum()
        return StepView(
            pos=torch.tensor([slot], device=logits.device),
            tok=tok,
            conf=probs[tok],
            entropy=entropy.reshape(1),
            top_ids=top_ids.unsqueeze(0),
            top_p=top_p.unsqueeze(0),
            cost=ForwardCost(1, cache_len + 1, 1),
        )

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        self._check_device(prompt_ids)
        n = int(prompt_ids.numel())
        logits, cache = self._last_logits(prompt_ids.unsqueeze(0), 0, None)
        probs = torch.softmax(logits.float(), dim=-1)
        tok = int(self._argmax(logits, probs))
        forced = Forced(pos=n, token=tok, conf=float(probs[tok]), reason=REASON_PREFILL_ARGMAX)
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
        logits, _ = self._last_logits(fed.unsqueeze(0), slot - 1, state.cache)  # cache in place
        return self.step_view(
            logits, slot, cache_len, top_k=self.top_k, argmax_over=self.argmax_over
        )

    def after_window(self, state: DecodeState, window: Window) -> None:
        return None


def load_ar(
    entry: dict[str, Any],
    dtype: torch.dtype,
    *,
    device: str = "cuda",
    pair: str,
    **adapter_kwargs: Any,
) -> tuple[ARAdapter, Any]:
    """Load tokenizer and weights pinned by the registry entry for the dLLM `pair`.

    The stop set comes from `entry["pairs"][pair]`; its ids are checked against the tokenizer
    (ids with a known name must carry that name, all must be in range) and `pad` must be a valid
    id. Attention is the transformers default (`sdpa`)."""
    import transformers

    stop_ids = ar_pair(entry, pair).stop_ids
    common = {"revision": entry["revision"], "trust_remote_code": entry["trust_remote_code"]}
    tokenizer = transformers.AutoTokenizer.from_pretrained(entry["hf_id"], **common)
    for sid in stop_ids:
        token = tokenizer.convert_ids_to_tokens(sid) if 0 <= sid < len(tokenizer) else None
        if token is None:
            raise ValueError(f"stop id {sid} is not in this tokenizer")
        if sid in KNOWN_STOP_TOKENS and token != KNOWN_STOP_TOKENS[sid]:
            raise ValueError(f"stop id {sid} is {token!r}, expected {KNOWN_STOP_TOKENS[sid]!r}")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[0]
    if not 0 <= pad < len(tokenizer):
        raise ValueError(f"pad id {pad} is not a valid id of this tokenizer")
    loader = getattr(transformers, entry["loader"])
    model = loader.from_pretrained(entry["hf_id"], dtype=dtype, **common).to(device).eval()
    adapter = ARAdapter(model, name=entry["hf_id"], stop_ids=stop_ids, pad_id=pad, **adapter_kwargs)
    return adapter, tokenizer
