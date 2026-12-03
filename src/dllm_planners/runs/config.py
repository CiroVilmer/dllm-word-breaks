"""One run's settings (`RunConfig`), their validation and defaults, and what is built from them:
planner, windows, prompt ids and manifest. Shared by `scripts/run.py` and the bench so both decode
and record a run the same way."""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch

from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.protocols import Planner, WindowPolicy
from dllm_planners.decoding.windows import GenerationBlocks
from dllm_planners.models.ar import ar_pair
from dllm_planners.models.nemotron_lora import adapter_info
from dllm_planners.models.registry import get_entry
from dllm_planners.runs.profiles import (
    BATCHING_LENGTH_BUCKETED,
    BATCHING_PADDED,
    BATCHINGS,
    CO_REVEAL,
    GROUPINGS,
    PROFILES,
    ModelProfile,
    chat_kwargs_for,
    effective_block_size,
    resolve_defaults,
)
from dllm_planners.trace.manifest import build_manifest, make_run_id

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
BF16_MIN_COMPUTE_MAJOR = 8  # Ampere or newer; Turing has no native bf16
PLANNERS = ("threshold", "topk", "threshold-prefix")
# CO_REVEAL and GROUPINGS come from runs/profiles.py (re-exported here). E3b grouping arms
# (ADR-0014): `--planner topk` only (the only count rule that honours unit conflicts), and only on
# a profile that lists them in `allowed_groupings` (Fast-dLLM v2: the word arms read
# `StepView.word`, which needs the piece table only the v2 loaders build). `no-adjacent-pair`
# needs no words; it shares the restriction so the four arms always run on the same models.
ENGINE_LOOP = "loop"
ENGINE_HF_GENERATE = "hf-generate"
ENGINES = (ENGINE_LOOP, ENGINE_HF_GENERATE)  # the engines of an autoregressive model
# Static batches of `batch_size` through the profile's batch decoder: Fast-dLLM v2's
# `decode_batch` (sub-block cache on, finished rows kept inert; decoding/batch_loop.py) and both
# Nemotron keys' `decode_batch_nemotron` (left padding; models/nemotron_batch.py). An AR engine
# only for a profile with a batched AR decoder (the Nemotron AR key).
ENGINE_BATCHED = "batched"
BATCH_ENGINES = (ENGINE_HF_GENERATE, ENGINE_BATCHED)  # engines that run canonical batches


@dataclass(frozen=True)
class RunConfig:
    """The decode settings of one run. Field names match the `scripts/run.py` flags; None means
    the flag was not given (`resolve_defaults` fills the model defaults)."""

    model: str
    planner: Literal["threshold", "topk", "threshold-prefix"] = "threshold"
    tau: float | None = None
    k: int | None = None
    steps: int | None = None
    block_size: int | None = None
    max_new_tokens: int = 128
    chat: bool = False
    seed: int = 0
    dtype: str = "auto"
    alg: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    no_eos_suppress: bool = False
    pairs_with: str | None = None  # AR only: the dLLM this model is the control of
    # AR only. `loop`: our decode loop (one forward per token, batch 1). `hf-generate`: the
    # quality outputs come from HF `generate` (static batches of `batch_size`, left padded) and
    # the loop replays them into the trace (models/ar_generate.py).
    # A profile with a batch loader also takes `batched` (ENGINE_BATCHED): its batched decoder,
    # `batch_size` rows.
    engine: str = ENGINE_LOOP
    batch_size: int = 1
    # AR + hf-generate only: build this cell from the run of the same model paired with
    # `derive_from` (same prompt ids, a stop set that contains the source's), with no model load
    derive_from: str | None = None
    # the grouping rule of the planner (ADR-0001 and ADR-0014 names); not co-reveal only with
    # `topk` and `k`
    grouping: str = CO_REVEAL
    # engine `batched` only: `padded` (canonical batches) or `length-bucketed` (batches of one
    # prompt length; profiles with `allows_length_bucketing`)
    batching: str = BATCHING_PADDED
    # Nemotron-Labs-Diffusion diffusion key (and its adapter keys), engine `batched` only (`plan`
    # checks both): the confidence scale s of the denoise views, softmax(s * logits) with the
    # argmax token unchanged (D2; `models.nemotron.block_view`). None: the official softmax, and
    # the field stays out of the cell id (`bench.spec.OMIT_WHEN_DEFAULT`)
    conf_scale: float | None = None


def _grouping_problem(cfg: RunConfig, profile: ModelProfile | None) -> str | None:
    grouping = getattr(cfg, "grouping", CO_REVEAL)
    if grouping == CO_REVEAL:
        return None
    if grouping not in GROUPINGS:
        return f"--grouping must be one of {', '.join(GROUPINGS)}, got {grouping!r}"
    if profile is None or grouping not in profile.allowed_groupings:
        return (
            f"--grouping {grouping} does not apply to {cfg.model} (the E3b arms run on Fast-dLLM "
            "v2 only: the word arms need the piece table only its loaders build)"
        )
    if cfg.planner != "topk" or cfg.k is None or cfg.steps is not None:
        return f"--grouping {grouping} needs --planner topk --k K (count rule top-k)"
    return None


def _steps_problem(cfg: RunConfig, profile: ModelProfile | None) -> str | None:
    if cfg.steps is None:
        if profile is not None and profile.supports_steps and cfg.planner == "topk":
            if cfg.k is None:
                return "--planner topk needs --k or --steps"
        return None
    if profile is None or not profile.supports_steps:
        return f"--steps does not apply to {cfg.model} (it has no step schedule)"
    if cfg.planner != "topk":
        return "--steps only applies to --planner topk"
    if cfg.k is not None:
        return "--steps and --k are mutually exclusive"
    if cfg.steps < 1:
        return f"--steps must be >= 1, got {cfg.steps}"
    return None


def _block_size_problem(cfg: RunConfig, profile: ModelProfile | None) -> str | None:
    if cfg.block_size is None:
        return None
    if profile is None or not profile.supports_blocks:
        return f"--block-size does not apply to {cfg.model} (its block size is fixed)"
    if cfg.block_size < 1:
        return f"--block-size must be >= 1, got {cfg.block_size}"
    return None


def _batched_problem(cfg: RunConfig, profile: ModelProfile | None) -> str | None:
    if profile is None or profile.batch_loader is None:
        return (
            f"--engine {ENGINE_BATCHED} does not apply to {cfg.model} (it has no batched "
            "decoder: Fast-dLLM v2 and the Nemotron-Labs-Diffusion keys only)"
        )
    batch = cfg.batch_size
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        return f"--batch-size must be an integer >= 1, got {batch!r}"
    if cfg.derive_from is not None:
        return f"--derive-from only applies to --engine {ENGINE_HF_GENERATE}"
    batching = getattr(cfg, "batching", BATCHING_PADDED)
    if batching not in BATCHINGS:
        return f"batching must be one of {', '.join(BATCHINGS)}, got {batching!r}"
    if batching == BATCHING_LENGTH_BUCKETED and not profile.allows_length_bucketing:
        return (
            f"batching {batching} does not apply to {cfg.model} (Nemotron-Labs-Diffusion "
            "batched cells only)"
        )
    return None


def _engine_problem(cfg: RunConfig, profile: ModelProfile | None) -> str | None:
    engine = getattr(cfg, "engine", ENGINE_LOOP)
    batch = getattr(cfg, "batch_size", 1)
    derive = getattr(cfg, "derive_from", None)
    if engine != ENGINE_BATCHED and getattr(cfg, "batching", BATCHING_PADDED) != BATCHING_PADDED:
        return f"batching only applies to --engine {ENGINE_BATCHED}"
    if (engine, batch, derive) == (ENGINE_LOOP, 1, None):
        return None
    if engine == ENGINE_BATCHED:
        return _batched_problem(cfg, profile)
    if profile is None or not profile.autoregressive:
        return (
            f"--engine, --batch-size and --derive-from do not apply to {cfg.model} "
            "(they are for autoregressive models only)"
        )
    if engine not in ENGINES:
        return f"--engine must be one of {', '.join(ENGINES)}, got {engine!r}"
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        return f"--batch-size must be an integer >= 1, got {batch!r}"
    if engine != ENGINE_HF_GENERATE and batch != 1:
        return f"--batch-size only applies to --engine {ENGINE_HF_GENERATE}"
    if derive is not None:
        if engine != ENGINE_HF_GENERATE:
            return f"--derive-from only applies to --engine {ENGINE_HF_GENERATE}"
        pairs = list(get_entry(cfg.model).get("pairs") or {})
        if derive not in pairs:
            return f"--derive-from must be one of {', '.join(pairs)}, got {derive!r}"
        if derive == cfg.pairs_with:
            return f"--derive-from {derive!r} is the cell's own pair"
    return None


def _generic_problem(cfg: RunConfig, profile: ModelProfile | None) -> str | None:
    problem = _engine_problem(cfg, profile)
    if problem:
        return problem
    if profile is not None:
        problem = profile.check_new_tokens(cfg.max_new_tokens)
        if problem:
            return problem
    if cfg.pairs_with is not None and (profile is None or not profile.autoregressive):
        return f"--pairs-with does not apply to {cfg.model} (it is not an autoregressive model)"
    if profile is not None and profile.autoregressive:
        # AR is top-k with k=1 by construction: one token per forward, nothing to tune. k == 1 is
        # what `resolve_defaults` sets, so a resolved config stays valid.
        k = None if cfg.k == 1 else cfg.k
        for flag, value in (("--tau", cfg.tau), ("--k", k), ("--steps", cfg.steps)):
            if value is not None:
                return (
                    f"{flag} does not apply to {cfg.model} (autoregressive: one token per forward)"
                )
    elif cfg.planner in ("threshold", "threshold-prefix"):
        if cfg.k is not None:
            return f"--k does not apply to --planner {cfg.planner} (use --tau)"
        if cfg.tau is not None and not math.isfinite(cfg.tau):
            return f"--tau must be finite, got {cfg.tau}"
    else:
        if cfg.tau is not None:
            return "--tau does not apply to --planner topk (use --k)"
        if cfg.k is not None and cfg.k < 1:
            return f"--k must be >= 1, got {cfg.k}"
    problem = (
        _steps_problem(cfg, profile)
        or _block_size_problem(cfg, profile)
        or _grouping_problem(cfg, profile)
    )
    if problem:
        return problem
    if cfg.planner == "threshold-prefix" and (
        profile is None or not profile.allows_threshold_prefix
    ):
        # PARD scans a window of masks that the model decodes in place (Fast-dLLM v2's sub-block,
        # Nemotron's block of 32)
        return (
            f"--planner threshold-prefix does not apply to {cfg.model} (Fast-dLLM v2 and the "
            "Nemotron-Labs-Diffusion diffusion key only)"
        )
    if cfg.no_eos_suppress and (profile is None or not profile.supports_eos_suppress):
        return f"--no-eos-suppress does not apply to {cfg.model}"
    if profile is None or not profile.supports_sampling:
        flags = (("--alg", cfg.alg), ("--temperature", cfg.temperature), ("--top-p", cfg.top_p))
        for flag, value in flags:
            if value is not None:
                return f"{flag} does not apply to {cfg.model}"
    return None


def validate_config(cfg: RunConfig) -> list[str]:
    """Problems with `cfg` before any model is loaded (empty means valid), worded as the CLI flags.
    Stops at the first problem, as the CLI does: later checks assume the earlier ones passed. The
    model and planner names come after the flag checks (argparse checks them for the CLI)."""
    profile = PROFILES.get(cfg.model)
    problem = _generic_problem(cfg, profile)
    if problem:
        return [problem]
    if profile is None:
        return [f"no adapter for {cfg.model} yet (available: {', '.join(PROFILES)})"]
    if cfg.planner not in PLANNERS:
        return [f"--planner must be one of {', '.join(PLANNERS)}, got {cfg.planner!r}"]
    if profile.validate is not None:
        return profile.validate(cfg)
    return []


def build_planner_for(cfg) -> Planner:
    """The planner the config asks for. `topk` with `steps` is the official schedule of the
    library sampler for `max_new_tokens` masks, restarted in every block of `block_size`
    (`top-k-schedule`)."""
    cfg = resolve_defaults(cfg)
    if cfg.planner == "topk" and cfg.steps is not None:
        profile = PROFILES.get(cfg.model)
        if profile is not None and profile.schedule_rule != "top-k-schedule":
            return build_planner(
                profile.schedule_rule, steps=cfg.steps, n_masked=cfg.max_new_tokens
            )
        block = effective_block_size(cfg)
        return build_planner(
            "top-k-schedule",
            steps=cfg.steps,
            n_masked=cfg.max_new_tokens,
            block_size=None if block == cfg.max_new_tokens else block,
        )
    return build_planner(cfg.planner, getattr(cfg, "grouping", CO_REVEAL), tau=cfg.tau, k=cfg.k)


def build_windows(profile: ModelProfile, cfg) -> WindowPolicy:
    """The model's window policy; full-diffusion models use blocks unless one block covers the
    whole canvas."""
    cfg = resolve_defaults(cfg)
    if profile.supports_blocks and effective_block_size(cfg) < cfg.max_new_tokens:
        return GenerationBlocks(cfg.block_size)
    return profile.make_windows()


def build_windows_for(cfg) -> WindowPolicy:
    return build_windows(PROFILES[cfg.model], cfg)


def resolve_dtype(name: str) -> torch.dtype:
    if name != "auto":
        return DTYPES[name]
    major, _minor = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16


def encode_prompt(
    tokenizer,
    text: str,
    chat: bool,
    device: torch.device,
    chat_kwargs: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    if chat:
        messages = [{"role": "user", "content": text}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **(chat_kwargs or {})
        )
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    return ids.to(device)


def default_tokenizer_loader(model_key: str, entry: Mapping[str, Any]) -> Any:
    """Tokenizer only (no weights) of a registry entry, the same call the adapters use."""
    from dllm_planners.api.tokenizers import load_registry_tokenizer

    return load_registry_tokenizer(entry["hf_id"], entry["revision"], entry["trust_remote_code"])


def prompt_encoder(
    cfg,
    tokenizer,
    device: torch.device | str,
    tokenizer_loader: Callable[[str, Mapping[str, Any]], Any] | None = None,
) -> Callable[[str, bool], torch.Tensor]:
    """`(text, chat) -> prompt ids` for the model of `cfg`, whose own tokenizer is `tokenizer`.

    A dLLM, and an AR model with prompt source `own-template`, encode with `tokenizer` and the
    profile's chat kwargs. An AR model with `dllm-ids` gets exactly the ids its paired dLLM would
    get: the prompt is rendered with the dLLM's tokenizer (loaded tokenizer-only through
    `tokenizer_loader(model_key, registry_entry)`, once) and the dLLM's chat kwargs, so the two
    models read the same ids, including the system prompt the dLLM template adds. Never use this
    route when the tokenizers differ (Llama vs LLaDA): the registry says `own-template` there."""
    cfg = resolve_defaults(cfg)
    profile = PROFILES[cfg.model]
    if profile.autoregressive:
        pair = ar_pair(get_entry(cfg.model), cfg.pairs_with)
        if pair.prompt == "dllm-ids":
            loader = tokenizer_loader or default_tokenizer_loader
            dllm_tokenizer = loader(pair.dllm, get_entry(pair.dllm))
            kwargs = PROFILES[pair.dllm].chat_kwargs
            return lambda text, chat: encode_prompt(dllm_tokenizer, text, chat, device, kwargs)
    kwargs = profile.chat_kwargs
    return lambda text, chat: encode_prompt(tokenizer, text, chat, device, kwargs)


def run_slug(cfg) -> str:
    if cfg.planner == "topk" and cfg.steps is not None:
        return f"{cfg.model}-{cfg.planner}-steps{cfg.steps}"
    param = cfg.tau if cfg.planner in ("threshold", "threshold-prefix") else cfg.k
    slug = f"{cfg.model}-{cfg.planner}-{param}"
    grouping = getattr(cfg, "grouping", CO_REVEAL)
    return slug if grouping == CO_REVEAL else f"{slug}-{grouping}"


def prompt_manifest(cfg, chat_kwargs: Mapping[str, Any] | None) -> dict:
    """How the prompt was built (manifest.prompt). The template kwargs apply only with chat, as
    in encode_prompt."""
    return {
        "chat": bool(cfg.chat),
        "chat_template_kwargs": dict(chat_kwargs or {}) if cfg.chat else {},
        "system": None,
    }


def _attn_impl(adapter) -> str | None:
    """The attention implementation the run used. A batched Nemotron adapter decodes under its own
    padded attention function (`models/nemotron_attention.py`), which the model config does not
    show outside that context: record its name. Every other adapter: the model config's."""
    from dllm_planners.models.nemotron_batch import NemotronBatchAdapter

    if isinstance(adapter, NemotronBatchAdapter):
        return adapter.attn_implementation
    return getattr(adapter.model.config, "_attn_implementation", None)


def make_manifest(
    cfg,
    profile: ModelProfile,
    entry,
    adapter,
    tokenizer,
    planner: Planner,
    ids: torch.Tensor,
    *,
    dataset: dict[str, Any] | None = None,
    experiment: dict[str, Any] | None = None,
) -> dict:
    """The run manifest. `dataset` replaces the one-prompt CLI dataset; `experiment` (a bench
    cell: name, cell_id, spec_sha) is added as a top-level key. The CLI passes neither."""
    cfg = resolve_defaults(cfg)
    regime = profile.regime(cfg)
    if profile.autoregressive:
        regime = {**regime, "decoding": adapter.decoding_record(cfg.max_new_tokens)}
    return build_manifest(
        run_id=make_run_id(run_slug(cfg)),
        model_key=cfg.model,
        model_entry=entry,
        spec=adapter.spec,
        vocab_size=adapter.model.config.vocab_size,
        # the AR mask id is a sentinel outside the vocabulary: there is no token to look up
        mask_token=(
            "" if profile.autoregressive else tokenizer.convert_ids_to_tokens(adapter.spec.mask_id)
        ),
        dtype={
            "requested": cfg.dtype,
            "effective": str(next(adapter.model.parameters()).dtype),
            "softmax_dtype": "float32" if profile.autoregressive else "native",
            "attn_impl": _attn_impl(adapter),
        },
        regime=regime,
        planner=planner.describe(),
        sampling=(
            profile.sampling(cfg)
            if profile.sampling is not None
            else {"temperature": 0, "top_p": None, "seed": cfg.seed}
        ),
        dataset=(
            dataset
            if dataset is not None
            else {"name": "cli", "split": None, "n": 1, "prompt_ids": [ids.tolist()]}
        ),
        prompt=prompt_manifest(cfg, chat_kwargs_for(cfg)),
        experiment=experiment,
        adapter=adapter_info(adapter.model),
    )
