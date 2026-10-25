"""Dream-v0-Instruct-7B adapter (full diffusion, no cache, no prefill, no commit).

Mirrors one step of Dream's official `diffusion_generate` / `_sample` for batch size 1 without
padding, so that the generic loop with `SingleWindow` and the `top-k-schedule-dream` count rule
reproduces its canvas and its forwards (exactly `steps`, some revealing nothing) [sourced:
generation_utils.py of Dream-org/Dream-v0-Instruct-7B at revision
05334cb9faaf763692dcf9d8737c642be2b2a6ae, Apache-2.0: canvas L388, `attention_mask = "full"`
L401-L403, forward L411, logit shift L412, masked rows L417, `alg` L428-L433, `sample_tokens`
L58-L90, `top_p_logits` / `top_k_logits` L37-L55].

Per step the model sees the whole canvas through `self.model(x, "full", None)`, as the sampler
calls it. The logits are shifted right by one position (Dream is initialised from an AR model: the
logit at i-1 predicts position i). On the masked rows the official `sample_tokens` runs:
temperature, top-p, top-k, softmax, then a `Categorical` sample (argmax at temperature 0, and the
official fallback to the argmax if sampling raises), then the `alg` confidence. `tok` is the chosen
token, `conf` its probability, `score` the `alg` confidence in the logits dtype (the official
`full_confidence`), which co-reveal ranks by. `conf`, `entropy` and `top_p` are taken from the
distribution after temperature, top-p and top-k (what the official sampler sees), so they are not
comparable with the other adapters' untruncated probabilities.

Randomness: with `DecodeState.rng` None the sample uses the global generator, exactly like the
official code (seed both with `torch.manual_seed`); with a generator it draws the same way
(`Categorical.sample` is `torch.multinomial` on the normalised probabilities) from that generator.

Not supported: `alg="origin"` (random reveal order) and `alg_temp > 0` (sampled positions).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributions as dists
from torch.nn import functional as F

from dllm_planners.decoding.types import (
    DecodeState,
    ForwardCost,
    ModelSpec,
    Prefill,
    StepView,
    Window,
)

NAME = "dream-7b-instruct"
MASK_TOKEN = "<|mask|>"
MASK_ID = 151666
EOS_TOKEN = "<|endoftext|>"
EOS_ID = 151643  # the official scripts cut the output here (`.split(tokenizer.eos_token)[0]`)
IM_END_TOKEN = "<|im_end|>"
IM_END_ID = 151645  # ends the assistant turn in the chat template
STOP_IDS = (EOS_ID, IM_END_ID)
ALGS = ("maskgit_plus", "topk_margin", "entropy")
MAX_CONTEXT = 2048  # README: total context of the released models
# `diffusion_generate(..., temperature=..., top_p=...)` without a `generation_config` builds one
# with `DreamGenerationConfig.from_model_config(config)`, which (transformers 4.57.6) inherits the
# legacy `PretrainedConfig` defaults top_k=50 and top_p=1.0, so the official sampler truncates to
# the 50 most likely tokens even at temperature 0 unless `top_k` is passed [measured: tiny-config
# parity test, tests/oracle/test_dream_tiny_real_code.py; generation_utils.py L218-L236 @ 05334cb9].
OFFICIAL_DEFAULT_TOP_K = 50


def top_p_logits(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Official `top_p_logits` [generation_utils.py L37-L48 @ 05334cb9]."""
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    # Shift the indices to the right to keep the first token above the threshold
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0
    mask = torch.zeros_like(logits, dtype=torch.bool, device=logits.device)
    mask = mask.scatter_(-1, sorted_indices, sorted_indices_to_remove)
    return logits.masked_fill(mask, torch.finfo(logits.dtype).min)


def top_k_logits(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Official `top_k_logits` [generation_utils.py L50-L55 @ 05334cb9]."""
    top_k = min(top_k, logits.size(-1))
    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
    return logits.masked_fill(indices_to_remove, torch.finfo(logits.dtype).min)


def multinomial_from(dist: dists.Categorical, rng: torch.Generator) -> torch.Tensor:
    """`dist.sample()` drawn from `rng` (`Categorical.sample` is `torch.multinomial` on the
    normalised probabilities). Same draws as the global generator seeded alike [measured: CPU
    only, tests/oracle/test_dream_stub.py]."""
    samples_2d = torch.multinomial(
        dist.probs.reshape(-1, dist._num_events), 1, True, generator=rng
    ).T
    return samples_2d.reshape(dist._extended_shape(torch.Size()))


def sample_tokens(
    logits: torch.Tensor,
    *,
    alg: str,
    temperature: float,
    top_p: float | None,
    top_k: int | None,
    rng: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Official `sample_tokens` [generation_utils.py L58-L90 @ 05334cb9] with the `alg` flags of
    L428-L433. Returns (alg confidence, token, probabilities)."""
    if temperature > 0:
        logits = logits / temperature
    if top_p is not None and top_p < 1:
        logits = top_p_logits(logits, top_p)
    if top_k is not None:
        logits = top_k_logits(logits, top_k)
    probs = torch.softmax(logits, dim=-1)
    if temperature > 0:
        # The official code wraps building and sampling in a bare `except:` that falls back to the
        # argmax. With an explicit generator only building the distribution is wrapped, so a bad
        # generator (e.g. a CPU one for a CUDA model) raises instead of silently going greedy.
        try:
            dist = dists.Categorical(probs=probs)
            x0 = dist.sample() if rng is None else None
        except Exception:
            dist, x0 = None, None
        if dist is not None and x0 is None:
            x0 = multinomial_from(dist, rng)
        if x0 is None:
            confidence, x0 = probs.max(dim=-1)
        else:
            confidence = torch.gather(probs, -1, x0.unsqueeze(-1)).squeeze(-1)
    else:
        confidence, x0 = probs.max(dim=-1)
    if alg == "topk_margin":
        sorted_probs, _ = torch.sort(probs, dim=-1, descending=True)
        confidence = sorted_probs[:, 0] - sorted_probs[:, 1]
    if alg == "entropy":
        epsilon = 1e-10
        log_probs = torch.log(probs + epsilon)
        confidence = torch.sum(probs * log_probs, dim=-1)
    return confidence, x0, probs


class DreamAdapter:
    def __init__(
        self,
        model: Any,
        *,
        mask_id: int = MASK_ID,
        stop_ids: tuple[int, ...] = STOP_IDS,
        alg: str = "entropy",
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = OFFICIAL_DEFAULT_TOP_K,
        top_k_view: int = 5,
    ) -> None:
        if alg == "origin":
            raise NotImplementedError("alg='origin' reveals at random; not supported")
        if alg not in ALGS:
            raise ValueError(f"unknown alg {alg!r}; known: {', '.join(ALGS)}")
        if not temperature >= 0 or temperature == float("inf"):
            raise ValueError(f"temperature must be finite and >= 0, got {temperature}")
        self.model = model
        self.alg = alg
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.top_k_view = top_k_view
        self.spec = ModelSpec(
            name=NAME,
            mask_id=mask_id,
            stop_ids=tuple(stop_ids),
            native_block=None,
            logit_shift=True,
        )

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

    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        """No prefill: every step reprocesses the whole sequence."""
        self._check_device(prompt_ids)
        return Prefill(cache=None, cost=None)

    @torch.no_grad()
    def forward_window(self, state: DecodeState, window: Window) -> StepView:
        self._check_device(state.tokens)
        seq_len = int(state.tokens.numel())
        canvas = state.tokens.unsqueeze(0)
        mask_index = canvas == self.spec.mask_id
        n_in_window = int(mask_index[0, window.start : window.end].sum())
        if window.block_end != seq_len or n_in_window != int(mask_index.sum()):
            raise ValueError(
                "the official sampler scores every mask of the canvas at once, so the window must "
                "hold all of them and end the canvas (use SingleWindow)"
            )
        logits = self.model(canvas, "full", None).logits  # [1, T, V]
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        confidence, x0, probs = sample_tokens(
            logits[mask_index],
            alg=self.alg,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            rng=state.rng,
        )
        pos = torch.nonzero(mask_index[0]).flatten()
        conf = torch.gather(probs, -1, x0.unsqueeze(-1)).squeeze(-1)
        cand_probs = probs.float()
        top_p, top_ids = torch.topk(cand_probs, min(self.top_k_view, cand_probs.shape[-1]), dim=-1)
        entropy = -(cand_probs * torch.log(cand_probs.clamp_min(1e-30))).sum(dim=-1)
        return StepView(
            pos=pos,
            tok=x0,
            conf=conf,
            entropy=entropy,
            top_ids=top_ids,
            top_p=top_p,
            cost=ForwardCost(seq_len, seq_len, seq_len),
            score=confidence.to(logits.dtype),  # official full_confidence has the logits dtype
        )

    def after_window(self, state: DecodeState, window: Window) -> None:
        """Nothing to commit: there is no cache and no forced reveal."""
        return None


def check_tokenizer(tokenizer: Any, mask_id: int) -> None:
    if tokenizer.convert_tokens_to_ids(MASK_TOKEN) != mask_id:
        raise ValueError(f"{MASK_TOKEN!r} is not id {mask_id} in this tokenizer")
    for token, token_id in ((EOS_TOKEN, EOS_ID), (IM_END_TOKEN, IM_END_ID)):
        if tokenizer.convert_tokens_to_ids(token) != token_id:
            raise ValueError(f"{token!r} is not id {token_id} in this tokenizer")


def load_dream(
    entry: dict[str, Any],
    dtype: torch.dtype,
    *,
    device: str = "cuda",
    **adapter_kwargs: Any,
) -> tuple[DreamAdapter, Any]:
    """Load tokenizer and weights pinned by the registry entry and wrap them in the adapter."""
    import transformers

    common = {"revision": entry["revision"], "trust_remote_code": entry["trust_remote_code"]}
    tokenizer = transformers.AutoTokenizer.from_pretrained(entry["hf_id"], **common)
    mask_id = entry["mask_token_id"]
    check_tokenizer(tokenizer, mask_id)
    loader = getattr(transformers, entry["loader"])
    model = loader.from_pretrained(entry["hf_id"], dtype=dtype, **common).to(device).eval()
    check_official_top_k(model)
    return DreamAdapter(model, mask_id=mask_id, **adapter_kwargs), tokenizer


def check_official_top_k(model: Any) -> None:
    """Raise if the official sampler's implicit top_k is no longer OFFICIAL_DEFAULT_TOP_K (e.g.
    after a transformers upgrade), so the harness default does not drift from it silently."""
    implicit = model._prepare_generation_config(None).top_k
    if implicit != OFFICIAL_DEFAULT_TOP_K:
        raise ValueError(
            f"the official diffusion_generate now defaults to top_k={implicit}, not "
            f"{OFFICIAL_DEFAULT_TOP_K}; update OFFICIAL_DEFAULT_TOP_K and re-run the parity tests"
        )
