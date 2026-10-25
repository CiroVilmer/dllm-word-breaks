"""One run's settings (`RunConfig`), their validation and defaults, and what is built from them:
planner, windows, prompt ids and manifest. Shared by `scripts/run.py` and the bench so both decode
and record a run the same way."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch

from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.protocols import Planner, WindowPolicy
from dllm_planners.decoding.windows import GenerationBlocks
from dllm_planners.runs.profiles import (
    DEFAULT_BLOCK_SIZE,
    DREAM_DEFAULTS,
    PROFILES,
    ModelProfile,
    effective_block_size,
)
from dllm_planners.trace.manifest import build_manifest, make_run_id

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
BF16_MIN_COMPUTE_MAJOR = 8  # Ampere or newer; Turing has no native bf16


@dataclass(frozen=True)
class RunConfig:
    """The decode settings of one run. Field names match the `scripts/run.py` flags; None means
    the flag was not given (`resolve_defaults` fills the model defaults)."""

    model: str
    planner: Literal["threshold", "topk"] = "threshold"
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


def resolve_defaults(cfg: RunConfig) -> RunConfig:
    """Fill the model defaults the flags leave open: the block size of full-diffusion models and
    Dream's sampling recipe. Other models keep None."""
    profile = PROFILES.get(cfg.model)
    if profile is None:
        return cfg
    changes: dict[str, Any] = {}
    if profile.supports_blocks and cfg.block_size is None:
        changes["block_size"] = DEFAULT_BLOCK_SIZE
    if profile.supports_sampling:
        for name, default in DREAM_DEFAULTS.items():
            if getattr(cfg, name) is None:
                changes[name] = default
    return replace(cfg, **changes)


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


def _generic_problem(cfg: RunConfig, profile: ModelProfile | None) -> str | None:
    if profile is not None:
        problem = profile.check_new_tokens(cfg.max_new_tokens)
        if problem:
            return problem
    if cfg.planner == "threshold":
        if cfg.k is not None:
            return "--k does not apply to --planner threshold (use --tau)"
        if cfg.tau is not None and not math.isfinite(cfg.tau):
            return f"--tau must be finite, got {cfg.tau}"
    else:
        if cfg.tau is not None:
            return "--tau does not apply to --planner topk (use --k)"
        if cfg.k is not None and cfg.k < 1:
            return f"--k must be >= 1, got {cfg.k}"
    problem = _steps_problem(cfg, profile) or _block_size_problem(cfg, profile)
    if problem:
        return problem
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
    Stops at the first problem, as the CLI does: later checks assume the earlier ones passed."""
    profile = PROFILES.get(cfg.model)
    problem = _generic_problem(cfg, profile)
    if problem:
        return [problem]
    if profile is not None and profile.validate is not None:
        return profile.validate(resolve_defaults(cfg))
    return []


def build_planner_for(cfg) -> Planner:
    """The planner the config asks for. `topk` with `steps` is the official schedule of the
    library sampler for `max_new_tokens` masks, restarted in every block of `block_size`
    (`top-k-schedule`). Expects resolved defaults."""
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
    return build_planner(cfg.planner, tau=cfg.tau, k=cfg.k)


def build_windows(profile: ModelProfile, cfg) -> WindowPolicy:
    """The model's window policy; full-diffusion models use blocks unless one block covers the
    whole canvas."""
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


def run_slug(cfg) -> str:
    if cfg.planner == "topk" and cfg.steps is not None:
        return f"{cfg.model}-{cfg.planner}-steps{cfg.steps}"
    param = cfg.tau if cfg.planner == "threshold" else cfg.k
    return f"{cfg.model}-{cfg.planner}-{param}"


def prompt_manifest(cfg, chat_kwargs: Mapping[str, Any] | None) -> dict:
    """How the prompt was built (manifest.prompt). The template kwargs apply only with chat, as
    in encode_prompt."""
    return {
        "chat": bool(cfg.chat),
        "chat_template_kwargs": dict(chat_kwargs or {}) if cfg.chat else {},
        "system": None,
    }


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
    """The run manifest. `dataset` replaces the one-prompt CLI dataset; `experiment` is added as a
    top-level key (the trace schema does not have it yet, so the CLI never passes it)."""
    manifest = build_manifest(
        run_id=make_run_id(run_slug(cfg)),
        model_key=cfg.model,
        model_entry=entry,
        spec=adapter.spec,
        vocab_size=adapter.model.config.vocab_size,
        mask_token=tokenizer.convert_ids_to_tokens(adapter.spec.mask_id),
        dtype={
            "requested": cfg.dtype,
            "effective": str(next(adapter.model.parameters()).dtype),
            "softmax_dtype": "native",
            "attn_impl": getattr(adapter.model.config, "_attn_implementation", None),
        },
        regime=profile.regime(cfg),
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
        prompt=prompt_manifest(cfg, profile.chat_kwargs),
    )
    if experiment is not None:
        manifest["experiment"] = experiment
    return manifest
