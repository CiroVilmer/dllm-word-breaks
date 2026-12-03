"""Per-model run profiles: loader, window and stop policies, regime, and model-specific checks.

The profile callables read run settings by attribute (`cfg.max_new_tokens`, `cfg.steps`, ...), so
they accept a `RunConfig` or an argparse namespace with the same names. A `RunConfig` gets its
model defaults resolved first (`resolve_defaults`); a namespace is read as given (the CLI writes
the resolved values onto it).
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Any

from dllm_planners.decoding.protocols import WindowPolicy
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import (
    AbsoluteAlignedBlocks,
    OneSlotWindow,
    PromptAlignedBlocks,
    SingleWindow,
)
from dllm_planners.models import dream, llada, qwen3_mdlm
from dllm_planners.models.ar import ar_pair, load_ar
from dllm_planners.models.fast_dllm_v2 import load_fast_dllm_v2
from dllm_planners.models.fast_dllm_v2_batch import load_fast_dllm_v2_batch
from dllm_planners.models.nemotron import BLOCK as NEMOTRON_BLOCK
from dllm_planners.models.nemotron import PAD_ID as NEMOTRON_PAD_ID
from dllm_planners.models.nemotron import load_nemotron_adapter
from dllm_planners.models.nemotron_ar import load_nemotron_ar
from dllm_planners.models.nemotron_attention import PADDED_ATTENTION
from dllm_planners.models.nemotron_batch import load_nemotron_ar_batch, load_nemotron_batch
from dllm_planners.models.registry import get_entry, load_registry

BLOCK_SIZE = 32  # Fast-dLLM v2 only
WINDOW_SIZE = 8  # Fast-dLLM v2 only
# Engine `batched` (Fast-dLLM v2): the official sub-block cache is on, sub-block of 8
# [sourced: NVlabs/Fast-dLLM v2/generation_functions.py @ a9b81e4, batch_sample defaults].
BATCHED_LOADER_KWARGS = {"block_cache": True, "small_block": WINDOW_SIZE}
BATCHED_FINISHED_ROWS = "keep"  # bench trace cells never drop rows (drop: speed script only)
# Grouping rules (ADR-0001 and ADR-0014 names). Defined here so the profiles can name the ones
# they allow; `runs/config.py` re-exports both.
CO_REVEAL = "co-reveal"
GROUPINGS = (CO_REVEAL, "one-per-word", "random-paced", "no-adjacent-pair", "shifted-boundary")
# Engine `batched`: how a cell's items are cut into batches. `padded`: the canonical batches
# (`speed.batching.canonical_batches`), prompts of different lengths in one batch. `length-
# bucketed`: batches of equal prompt length only (`speed.batching.length_bucketed_batches`), the
# fallback the Nemotron design names if left padding fails the GPU smoke.
BATCHING_PADDED = "padded"
BATCHING_LENGTH_BUCKETED = "length-bucketed"
BATCHINGS = (BATCHING_PADDED, BATCHING_LENGTH_BUCKETED)
QWEN3_DEFAULT_BLOCK_SIZE = 32  # the dLLM authors' chat.py recipe (steps=128, new=128, block=32)
DEFAULT_BLOCK_SIZE = QWEN3_DEFAULT_BLOCK_SIZE  # full-diffusion models; also LLaDA's chat.py


def check_v2_new_tokens(max_new_tokens: int) -> str | None:
    if max_new_tokens < BLOCK_SIZE or max_new_tokens % BLOCK_SIZE != 0:
        return (
            f"--max-new-tokens must be a multiple of {BLOCK_SIZE} and >= {BLOCK_SIZE} "
            f"(the v2 loop decodes whole blocks), got {max_new_tokens}"
        )
    return None


def check_qwen3_new_tokens(max_new_tokens: int) -> str | None:
    if max_new_tokens < 1:
        return f"--max-new-tokens must be >= 1, got {max_new_tokens}"
    return None


def v2_regime(cfg) -> dict[str, Any]:
    regime = {
        "block_size": BLOCK_SIZE,
        "window_size": WINDOW_SIZE,
        "cache_mode": "prefix-only (use_block_cache=False)",
        "steps": None,
        "max_new_tokens": cfg.max_new_tokens,
        "stop_policy": "stop token once nothing before it is masked (v2 official)",
    }
    if getattr(cfg, "engine", "loop") != "batched":
        return regime  # loop manifests are as before
    return {**regime, **v2_batched_regime(cfg)}


def v2_batched_regime(cfg) -> dict[str, Any]:
    """What engine `batched` changes in the v2 regime: the cache mode, the stop rule and
    `regime.engine` (the bench adds `batches`, the canonical batches, when it opens the run)."""
    from dllm_planners.speed.batching import BUCKET_RULE

    return {
        "cache_mode": "prefix cache plus sub-block cache (use_block_cache=True), official "
        "batch_sample",
        "stop_policy": (
            "official batch_sample schedule: a row is settled once its stop token is revealed "
            "with no mask before it; it is then inert (its masks become the pad id when it "
            "settles, and the masks of its later blocks as they open) until the batch ends; "
            "the output is cut after the first stop id and at max_new_tokens from the row's "
            "own prompt"
        ),
        "engine": {
            "name": "batched",
            "batch_size": cfg.batch_size,
            "finished_rows": BATCHED_FINISHED_ROWS,
            "block_cache": BATCHED_LOADER_KWARGS["block_cache"],
            "small_block": BATCHED_LOADER_KWARGS["small_block"],
            # [sourced: NVlabs/Fast-dLLM v2/eval.py L228-248, the `torch.full(..., self.mask_id)`
            # concat at L247; read in a local copy whose generation_functions.py is identical to
            # a9b81e4's, the eval.py copy itself is not pinned to that commit]
            "padding_side": "right (mask id, as the official v2/eval.py caller)",
            "block_budget": "cap",
            "block_budget_note": "ceil((max prompt length + max_new_tokens) / 32) blocks, so "
            "every row can reach its own max_new_tokens (DIFF 7 of decoding/batch_loop.py); the "
            "official batch_sample (gf:33) uses max_new_tokens // 32 + max prompt length // 32 "
            "blocks, which can end the canvas short of a row's cap, so the canvas differs from "
            "gf's",
            "bucket_rule": BUCKET_RULE,
            "decode": "decoding.batch_loop.decode_batch(selection='planner', "
            "finished_rows='keep', record_steps=True)",
            "cost_rows": "per row: nfe_by_role counts only the forwards in which the row was "
            "active (totals.batch has batch_fwd and row_present_fwd)",
            "wall_s": "wall clock of the batch's decode_batch call divided by its real rows; "
            "bookkeeping for plan estimates, not a speed measure",
            "seeding": "one seed per batch: sample_seed(cell seed, first item id of the batch); "
            "greedy draws nothing",
        },
    }


def effective_block_size(cfg) -> int:
    """Block size actually used: a block larger than the canvas is one block."""
    return min(cfg.block_size, cfg.max_new_tokens)


def qwen3_regime(cfg) -> dict[str, Any]:
    cfg = resolve_defaults(cfg)
    block = effective_block_size(cfg)
    return {
        "block_size": block,  # equal to max_new_tokens: one block, full diffusion
        "window_size": block,
        "n_blocks": math.ceil(cfg.max_new_tokens / block),
        "cache_mode": "none (the whole sequence is fed at every step)",
        "steps": cfg.steps,
        "max_new_tokens": cfg.max_new_tokens,
        "stop_policy": (
            "no early exit: runs until no mask is left, like the official MDLMSampler; the "
            "output is cut after the first <|im_end|>"
        ),
    }


def llada_regime(cfg) -> dict[str, Any]:
    cfg = resolve_defaults(cfg)
    suppress = [] if cfg.no_eos_suppress else list(llada.DEFAULT_BEGIN_SUPPRESS)
    return {
        **qwen3_regime(cfg),
        "stop_policy": (
            "no early exit: runs until no mask is left, like LLaDA's generate(); the output is "
            "cut after the first <|eot_id|> or <|endoftext|>"
        ),
        "begin_suppress_ids": suppress,  # confidence 0 after the argmax (confidence_eos_eot_inf)
    }


def validate_llada(cfg) -> list[str]:
    """LLaDA's generate() asserts these, and only with them does the dLLM schedule (the oracle and
    `top-k-schedule`) equal LLaDA's: every block gets the same number of steps and every step
    reveals the same count, with no empty step
    [vault/10-research/investigations/2026-10-24-large-model-adapters.md]."""
    cfg = resolve_defaults(cfg)
    if cfg.steps is None:
        return []
    block = effective_block_size(cfg)
    if cfg.max_new_tokens % block != 0:
        return [f"--max-new-tokens must be a multiple of --block-size ({block}) for LLaDA"]
    n_blocks = cfg.max_new_tokens // block
    if cfg.steps % n_blocks != 0:
        return [f"--steps must be a multiple of the number of blocks ({n_blocks}) for LLaDA"]
    per_block = cfg.steps // n_blocks
    if per_block > block or block % per_block != 0:
        return [
            f"--steps must split each block evenly for LLaDA: {per_block} steps per block of "
            f"{block} tokens"
        ]
    return []


# eval_instruct/eval.sh passes these three; which top_k that script ends up with is not checked
# [hypothesis: the same implicit 50 as the README call]
DREAM_DEFAULTS = {"alg": "entropy", "temperature": 0.1, "top_p": 0.9}
DREAM_EPS = 1e-3  # DreamGenerationConfig default
# what the official diffusion_generate applies when top_k is not passed (see models/dream.py)
DREAM_TOP_K = dream.OFFICIAL_DEFAULT_TOP_K


def check_dream_new_tokens(max_new_tokens: int) -> str | None:
    if not 1 <= max_new_tokens <= dream.MAX_CONTEXT:
        return f"--max-new-tokens must be in [1, {dream.MAX_CONTEXT}], got {max_new_tokens}"
    return None


def check_dream_context(n_prompt: int, max_new_tokens: int) -> str | None:
    """The released Dream models have a total context of 2048 (README)."""
    if n_prompt + max_new_tokens > dream.MAX_CONTEXT:
        return (
            f"prompt ({n_prompt} tokens) plus --max-new-tokens ({max_new_tokens}) exceeds Dream's "
            f"context of {dream.MAX_CONTEXT}"
        )
    return None


def dream_regime(cfg) -> dict[str, Any]:
    cfg = resolve_defaults(cfg)
    return {
        "block_size": cfg.max_new_tokens,  # one window over the whole canvas
        "window_size": cfg.max_new_tokens,
        "n_blocks": 1,
        "cache_mode": "none (the whole sequence is fed at every step)",
        "steps": cfg.steps,
        "max_new_tokens": cfg.max_new_tokens,
        "alg": cfg.alg,
        "top_k": DREAM_TOP_K,
        "eps": DREAM_EPS,
        "stop_policy": (
            "no early exit: exactly --steps forwards, like the official diffusion_generate; the "
            "output is cut after the first <|endoftext|> or <|im_end|>"
        ),
    }


def validate_dream(cfg) -> list[str]:
    """Dream runs its official schedule only: `--planner topk --steps N`."""
    cfg = resolve_defaults(cfg)
    if cfg.planner != "topk" or cfg.steps is None or cfg.k is not None:
        return ["Dream needs --planner topk --steps N (its official schedule)"]
    if not math.isfinite(cfg.temperature) or cfg.temperature < 0:
        return [f"--temperature must be finite and >= 0, got {cfg.temperature}"]
    if not 0 < cfg.top_p <= 1:
        return [f"--top-p must be in (0, 1], got {cfg.top_p}"]
    return []


def dream_loader_kwargs(cfg) -> dict[str, Any]:
    cfg = resolve_defaults(cfg)
    return {
        "alg": cfg.alg,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "top_k": DREAM_TOP_K,
    }


def dream_sampling(cfg) -> dict[str, Any]:
    cfg = resolve_defaults(cfg)
    return {"temperature": cfg.temperature, "top_p": cfg.top_p, "seed": cfg.seed}


def ar_regime(cfg) -> dict[str, Any]:
    """Regime of an AR run: one token per forward over a KV cache. `decoding` (the effective
    generation parameters) is added by `make_manifest`, which has the adapter."""
    cfg = resolve_defaults(cfg)
    pair = ar_pair(get_entry(cfg.model), cfg.pairs_with)
    return {
        "block_size": None,
        "window_size": 1,
        # one slot per decode forward; the prefill forces token 0
        "n_blocks": max(cfg.max_new_tokens - 1, 0),
        "cache_mode": "DynamicCache (prefill, then one token per forward)",
        "steps": None,
        "max_new_tokens": cfg.max_new_tokens,
        "stop_policy": (
            "stop after the first stop id of the paired dLLM's set (kept in the output); one "
            "token per forward, so no co-reveal by construction"
        ),
        "pairs_with": pair.dllm,
        "prompt_source": (
            {
                "source": "dllm-ids",
                "dllm": pair.dllm,
                "dllm_revision": load_registry().get(pair.dllm, {}).get("revision"),
            }
            if pair.prompt == "dllm-ids"
            else {"source": "own-template"}
        ),
        **ar_engine_regime(cfg),
    }


def ar_engine_regime(cfg) -> dict[str, Any]:
    """`regime.engine` of an `hf-generate` cell (absent for the loop engine, so loop manifests
    are as before). The bench adds `batches` (the canonical batches, item ids) when it opens the
    run; a derived cell gets `regime.derived_from` there too."""
    cfg = resolve_defaults(cfg)
    engine = getattr(cfg, "engine", "loop")
    if engine == "loop":
        return {}
    from dllm_planners.speed.batching import BUCKET_RULE

    return {
        "engine": {
            "name": engine,
            "batch_size": cfg.batch_size,
            "padding_side": "left",
            "bucket_rule": BUCKET_RULE,
            "generate": "HF generate, greedy, harness GenerationConfig, use_model_defaults=False",
            "trace": "rows recorded by a passive logits processor, replayed through the loop",
            "cost_rows": "per sequence, without the batch's padding (as the loop engine)",
            "per_forward_timing": False,
            "wall_s": "wall clock of the batch's generate call (sync before and after) divided "
            "by its rows; bookkeeping for plan estimates, not a speed measure",
            "seeding": "one seed per batch: sample_seed(cell seed, first item id of the batch); "
            "greedy draws nothing",
        }
    }


def validate_ar(cfg) -> list[str]:
    """The pair must be one of the entry's `pairs` (the sole one is the default)."""
    cfg = resolve_defaults(cfg)
    pairs = list(get_entry(cfg.model)["pairs"])
    if cfg.pairs_with is None:
        return [f"--pairs-with is required; one of {', '.join(pairs)}"]
    if cfg.pairs_with not in pairs:
        return [f"--pairs-with must be one of {', '.join(pairs)}, got {cfg.pairs_with!r}"]
    return []


def ar_loader_kwargs(cfg) -> dict[str, Any]:
    return {"pair": resolve_defaults(cfg).pairs_with}


def chat_kwargs_for(cfg) -> Mapping[str, Any]:
    """The chat template kwargs the prompt of this run is rendered with. An AR model fed the
    paired dLLM's ids uses the dLLM's kwargs (they rendered the prompt)."""
    cfg = resolve_defaults(cfg)
    profile = PROFILES[cfg.model]
    if profile.autoregressive and cfg.pairs_with is not None:
        pair = ar_pair(get_entry(cfg.model), cfg.pairs_with)
        if pair.prompt == "dllm-ids":
            return PROFILES[pair.dllm].chat_kwargs
    return profile.chat_kwargs


@dataclass(frozen=True)
class ModelProfile:
    """Everything a run needs to know about one model besides its adapter."""

    loader: Callable[..., tuple[Any, Any]]
    check_new_tokens: Callable[[int], str | None]
    make_windows: Callable[[], WindowPolicy]
    make_stop: Callable[[Any], StopPolicy]
    regime: Callable[[Any], dict[str, Any]]
    supports_steps: bool  # `--steps`: the library's top-k schedule (full diffusion only)
    supports_blocks: bool = False  # `--block-size`: semi-autoregressive blocks (full diffusion)
    chat_kwargs: Mapping[str, Any] = field(default_factory=dict)
    loader_kwargs: Callable[[Any], dict[str, Any]] = lambda _cfg: {}
    validate: Callable[[Any], list[str]] | None = None  # after the generic checks and defaults
    supports_eos_suppress: bool = False  # `--no-eos-suppress` (LLaDA only)
    supports_sampling: bool = False  # `--alg`, `--temperature`, `--top-p` (Dream only)
    schedule_rule: str = "top-k-schedule"  # count rule behind `--planner topk --steps`
    sampling: Callable[[Any], dict[str, Any]] | None = None  # manifest.sampling
    check_context: Callable[[int, int], str | None] | None = None  # prompt plus new tokens
    autoregressive: bool = False  # `--pairs-with`; fixed planner top-k k=1, no planner flags
    # engine `batched`: (entry, dtype, **batch_loader_kwargs(cfg)) -> (batch adapter, tokenizer);
    # None: the model has no batched decoder (`--engine batched` is refused)
    batch_loader: Callable[..., tuple[Any, Any]] | None = None
    batch_loader_kwargs: Callable[[Any], dict[str, Any]] = lambda _cfg: {}
    # engine `batched`: (adapter, prompts, max_new_tokens, *, planner, finished_rows,
    # record_steps, seeds) -> BatchDecodeResult. None: Fast-dLLM v2's
    # `decoding.batch_loop.decode_batch(selection="planner", ...)`, called by the bench itself
    batch_decode: Callable[..., Any] | None = None
    # `--planner threshold-prefix` (PARD): it scans the active window of masks
    allows_threshold_prefix: bool = False
    # `--grouping`: the rules this model runs (the E3b word arms need the piece table only the
    # Fast-dLLM v2 loaders build)
    allowed_groupings: tuple[str, ...] = (CO_REVEAL,)
    # engine `batched` with `batching: length-bucketed`
    allows_length_bucketing: bool = False


# The 1.5B and the 7B share the remote code, tokenizer and generate() byte for byte
# (vault/10-research/investigations/2026-10-24-large-model-adapters.md), so one profile serves both.
V2_PROFILE = ModelProfile(
    loader=load_fast_dllm_v2,
    check_new_tokens=check_v2_new_tokens,
    make_windows=lambda: AbsoluteAlignedBlocks(BLOCK_SIZE, WINDOW_SIZE),
    make_stop=lambda adapter: StopPolicy(
        stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id
    ),
    regime=v2_regime,
    supports_steps=False,
    batch_loader=load_fast_dllm_v2_batch,
    batch_loader_kwargs=lambda _cfg: dict(BATCHED_LOADER_KWARGS),
    allows_threshold_prefix=True,  # PARD scans the active sub-block
    allowed_groupings=GROUPINGS,
)


def ar_profile() -> ModelProfile:
    """One profile for every AR entry: the model and its stop set come from the registry entry and
    the pair (`--pairs-with`), nothing from the model name."""
    return ModelProfile(
        loader=load_ar,
        check_new_tokens=check_qwen3_new_tokens,
        make_windows=OneSlotWindow,
        make_stop=lambda adapter: StopPolicy(
            stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id, early_exit=True
        ),
        regime=ar_regime,
        supports_steps=False,
        loader_kwargs=ar_loader_kwargs,
        validate=validate_ar,
        autoregressive=True,
    )


AR_PROFILE = ar_profile()


def check_nemotron_new_tokens(max_new_tokens: int) -> str | None:
    """Whole blocks only: the official generate asserts it (L408) and `PromptAlignedBlocks`
    would silently drop a remainder."""
    if max_new_tokens < NEMOTRON_BLOCK or max_new_tokens % NEMOTRON_BLOCK != 0:
        return (
            f"--max-new-tokens must be a multiple of {NEMOTRON_BLOCK} and >= {NEMOTRON_BLOCK} "
            f"(the Nemotron loop decodes whole blocks), got {max_new_tokens}"
        )
    return None


def nemotron_regime(cfg) -> dict[str, Any]:
    regime = {
        "block_size": NEMOTRON_BLOCK,
        "window_size": NEMOTRON_BLOCK,
        "block_alignment": "prompt end (block j covers [n + 32j, n + 32(j+1)))",
        "cache_mode": "prefix cache from causal passes (prefill, then one commit per block)",
        "first_position": "argmax of the causal prefill (block 0) or of the previous block's "
        "commit forward",
        "steps": None,
        "max_new_tokens": cfg.max_new_tokens,
        "stop_policy": "stop token once nothing before it in the block is masked; no commit "
        "forward after a settled block (the official generate runs one)",
    }
    if getattr(cfg, "engine", "loop") != "batched":
        return regime  # loop manifests are as before
    conf_scale = getattr(cfg, "conf_scale", None)
    if conf_scale is not None:  # D2 cells only: every other manifest is as before
        regime["conf_scale"] = conf_scale
    return {**regime, **nemotron_batched_engine(cfg, mode="diffusion")}


def nemotron_batched_engine(cfg, *, mode: str) -> dict[str, Any]:
    """`regime.engine` of a Nemotron batched cell, either key (the bench adds `batches` when it
    opens the run). No `block_cache`/`small_block`: those are Fast-dLLM v2 knobs."""
    from dllm_planners.speed.batching import BUCKET_RULE, LENGTH_BUCKET_RULE

    batching = getattr(cfg, "batching", BATCHING_PADDED)
    bucketed = batching == BATCHING_LENGTH_BUCKETED
    return {
        "engine": {
            "name": "batched",
            "batch_size": cfg.batch_size,
            "finished_rows": BATCHED_FINISHED_ROWS,
            "batching": batching,
            "bucket_rule": LENGTH_BUCKET_RULE if bucketed else BUCKET_RULE,
            "padding_side": "none (every batch holds prompts of one length)"
            if bucketed
            else "left (pad id, every row ends at the longest prompt)",
            "pad_id": NEMOTRON_PAD_ID,
            "positions": "per row: cumsum(real tokens) - 1, as the row alone",
            "attn_implementation": PADDED_ATTENTION,
            "decode": f"models.nemotron_batch.decode_batch_nemotron(mode='{mode}', "
            "finished_rows='keep', record_steps=True)",
            "cost_rows": "per row: nfe_by_role counts only the forwards in which the row was "
            "active (totals.batch has batch_fwd and row_present_fwd)",
            "wall_s": "wall clock of the batch's decode call divided by its real rows; "
            "bookkeeping for plan estimates, not a speed measure",
            "seeding": "one seed per batch: sample_seed(cell seed, first item id of the batch); "
            "greedy draws nothing",
        }
    }


def validate_nemotron(cfg) -> list[str]:
    """Co-reveal grouping only (the generic check refuses the arms through
    `allowed_groupings`; kept here as the model's own rule): the word groupings need a piece
    table, which no Nemotron loader builds. Engines `loop` and `batched`."""
    return _nemotron_grouping_problems(cfg)


def _nemotron_grouping_problems(cfg) -> list[str]:
    """Co-reveal only, for both Nemotron keys: the word groupings need a piece table that no
    Nemotron loader builds, and an AR run is one token per forward (no grouping arm)."""
    grouping = getattr(cfg, "grouping", CO_REVEAL)
    if grouping != CO_REVEAL:
        return [f"--grouping {grouping} does not apply to {cfg.model} (no piece table)"]
    return []


def _nemotron_batch_decode(adapter, prompts, max_new_tokens, **kwargs):
    """Engine `batched` of both Nemotron keys: the batch adapter's `decode`
    (`decode_batch_nemotron` in the adapter's mode, with its stop set)."""
    return adapter.decode(prompts, max_new_tokens, **kwargs)


# The loop (B = 1) and the left-padded batch decoder (`models/nemotron_batch.py`, diffusion mode).
NEMOTRON_PROFILE = ModelProfile(
    loader=load_nemotron_adapter,
    check_new_tokens=check_nemotron_new_tokens,
    make_windows=lambda: PromptAlignedBlocks(NEMOTRON_BLOCK),
    make_stop=lambda adapter: StopPolicy(
        stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id
    ),
    regime=nemotron_regime,
    supports_steps=False,
    # the adapter forces no seed after the final block (it must know where that block ends)
    loader_kwargs=lambda cfg: {"max_new_tokens": cfg.max_new_tokens},
    validate=validate_nemotron,
    batch_loader=load_nemotron_batch,
    batch_decode=_nemotron_batch_decode,
    allows_threshold_prefix=True,  # PARD scans the block of 32
    allows_length_bucketing=True,
)


# Nemotron-Labs-Diffusion-3B in AR mode: the same regime, pairing and stop rule as the HF AR
# baselines, but the remote model is loaded with `load_nemotron` and every forward runs the
# encoder + diffusion head with diffusion off (models/nemotron_ar.py). Engines `loop` (B = 1)
# and `batched` (the left-padded batch decoder in AR mode).
def validate_nemotron_ar(cfg) -> list[str]:
    """`validate_ar`, plus: engines `loop` and `batched` only. `hf-generate` (and
    `--derive-from`, which implies it) would call the remote `generate`, the block-diffusion one,
    which takes no `generation_config`."""
    problems = validate_ar(cfg)
    if problems:
        return problems
    engine = getattr(cfg, "engine", "loop")
    if engine not in ("loop", "batched") or getattr(cfg, "derive_from", None) is not None:
        return [
            f"--engine {engine} is not supported for {cfg.model}: engines loop and batched only, "
            "no --derive-from (its remote generate is the block-diffusion one)"
        ]
    return _nemotron_grouping_problems(cfg)


def nemotron_ar_regime(cfg) -> dict[str, Any]:
    """`ar_regime`, with the Nemotron batch decoder's `regime.engine` for engine `batched` (the
    HF AR baselines' `ar_engine_regime` describes HF generate)."""
    if getattr(cfg, "engine", "loop") != "batched":
        return ar_regime(cfg)
    # the whole `engine` entry is replaced (nothing of the HF-generate description is kept)
    return {**ar_regime(cfg), **nemotron_batched_engine(cfg, mode="ar")}


NEMOTRON_AR_PROFILE = replace(
    AR_PROFILE,
    loader=load_nemotron_ar,
    regime=nemotron_ar_regime,
    validate=validate_nemotron_ar,
    batch_loader=load_nemotron_ar_batch,
    batch_loader_kwargs=ar_loader_kwargs,  # the pair's stop set
    batch_decode=_nemotron_batch_decode,
    allows_length_bucketing=True,
)

PROFILES = {
    "fast-dllm-v2-1.5b": V2_PROFILE,
    "fast-dllm-v2-7b": V2_PROFILE,
    "qwen3-0.6b-mdlm": ModelProfile(
        loader=qwen3_mdlm.load_qwen3_mdlm,
        check_new_tokens=check_qwen3_new_tokens,
        make_windows=SingleWindow,
        make_stop=lambda adapter: StopPolicy(
            stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id, early_exit=False
        ),
        regime=qwen3_regime,
        supports_steps=True,
        supports_blocks=True,
        chat_kwargs=qwen3_mdlm.CHAT_TEMPLATE_KWARGS,
    ),
    "llada-8b-instruct": ModelProfile(
        loader=llada.load_llada,
        check_new_tokens=check_qwen3_new_tokens,
        make_windows=SingleWindow,
        make_stop=lambda adapter: StopPolicy(
            stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id, early_exit=False
        ),
        regime=llada_regime,
        supports_steps=True,
        supports_blocks=True,
        loader_kwargs=lambda cfg: {"eos_suppress": not cfg.no_eos_suppress},
        validate=validate_llada,
        supports_eos_suppress=True,
    ),
    "dream-7b-instruct": ModelProfile(
        loader=dream.load_dream,
        check_new_tokens=check_dream_new_tokens,
        make_windows=SingleWindow,
        make_stop=lambda adapter: StopPolicy(
            stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id, early_exit=False
        ),
        regime=dream_regime,
        supports_steps=True,
        loader_kwargs=dream_loader_kwargs,
        validate=validate_dream,
        supports_sampling=True,
        schedule_rule="top-k-schedule-dream",
        sampling=dream_sampling,
        check_context=check_dream_context,
    ),
    "nemotron-labs-diffusion-3b": NEMOTRON_PROFILE,
    "qwen3-0.6b-ar": AR_PROFILE,
    "qwen2.5-1.5b-instruct-ar": AR_PROFILE,
    "qwen2.5-7b-instruct-ar": AR_PROFILE,
    "llama-3-8b-instruct-ar": AR_PROFILE,
    "nemotron-labs-diffusion-3b-ar": NEMOTRON_AR_PROFILE,
}


def adapter_profiles(
    profiles: dict[str, ModelProfile], registry: dict[str, dict[str, Any]]
) -> dict[str, ModelProfile]:
    """The profile of every registry adapter key (`adapter_of`): its base key's. The loaders
    attach the adapter from the (merged) registry entry, so the profile needs no other change."""
    return {
        key: profiles[entry["adapter_of"]]
        for key, entry in registry.items()
        if "adapter_of" in entry and entry["adapter_of"] in profiles
    }


# Adapter keys resolve to their base profile wherever a profile is looked up or listed.
PROFILES.update(adapter_profiles(PROFILES, load_registry()))

# The chat server (serving/) is Fast-dLLM v2 and Qwen only: it caches one adapter per model, and
# the Nemotron adapter keeps the first request's `max_new_tokens` (it decides where the final
# block ends), so a later request with another length would decode the wrong schedule.
NEMOTRON_KEYS = frozenset(
    key for key, profile in PROFILES.items() if profile in (NEMOTRON_PROFILE, NEMOTRON_AR_PROFILE)
)


def resolve_defaults(cfg):
    """Fill the model defaults the flags leave open: the block size of full-diffusion models,
    Dream's sampling recipe, and for an AR model the planner (top-k, k=1) and its sole pair; other
    models keep None. Idempotent. Returns a new `RunConfig`; any
    other object (an argparse namespace) is returned as given."""
    profile = PROFILES.get(cfg.model)
    if profile is None or not is_dataclass(cfg):
        return cfg
    changes: dict[str, Any] = {}
    if profile.autoregressive:
        # AR is the count rule top-k with k=1, whatever the planner default says
        changes.update(planner="topk", k=1)
        pairs = get_entry(cfg.model)["pairs"]
        if cfg.pairs_with is None and len(pairs) == 1:
            changes["pairs_with"] = next(iter(pairs))
    if profile.supports_blocks and cfg.block_size is None:
        changes["block_size"] = DEFAULT_BLOCK_SIZE
    if profile.supports_sampling:
        for name, default in DREAM_DEFAULTS.items():
            if getattr(cfg, name) is None:
                changes[name] = default
    return replace(cfg, **changes) if changes else cfg
