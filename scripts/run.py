"""Decode one prompt with a registry model and write a trace run directory (runs/<run_id>/).

Usage:
    uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat \
        --planner threshold --tau 0.9 --max-new-tokens 128   # or --model fast-dllm-v2-7b
    uv run python scripts/run.py --model qwen3-0.6b-mdlm --prompt "Hola" --chat \
        --planner topk --steps 128 --max-new-tokens 128   # 4 blocks of 32 (the default)
    uv run python scripts/run.py --model llada-8b-instruct --prompt "Hola" --chat \
        --planner topk --steps 128 --max-new-tokens 128   # the authors' chat.py recipe
"""

import argparse
import math
import random
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before torch/transformers read HF_HOME

import torch  # noqa: E402

from dllm_planners.decoding.planners.planner import build_planner  # noqa: E402
from dllm_planners.decoding.protocols import Planner, WindowPolicy  # noqa: E402
from dllm_planners.decoding.stop import StopPolicy  # noqa: E402
from dllm_planners.decoding.windows import (  # noqa: E402
    AbsoluteAlignedBlocks,
    GenerationBlocks,
    SingleWindow,
)
from dllm_planners.models import dream, llada, qwen3_mdlm  # noqa: E402
from dllm_planners.models.fast_dllm_v2 import load_fast_dllm_v2  # noqa: E402
from dllm_planners.models.registry import get_entry, load_registry  # noqa: E402
from dllm_planners.runner import run_and_write  # noqa: E402
from dllm_planners.trace.manifest import (  # noqa: E402
    build_manifest,
    make_run_id,
    unique_run_id,
)

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
BF16_MIN_COMPUTE_MAJOR = 8  # Ampere or newer; Turing has no native bf16
BLOCK_SIZE = 32  # Fast-dLLM v2 only
WINDOW_SIZE = 8  # Fast-dLLM v2 only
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


def v2_regime(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "block_size": BLOCK_SIZE,
        "window_size": WINDOW_SIZE,
        "cache_mode": "prefix-only (use_block_cache=False)",
        "steps": None,
        "max_new_tokens": args.max_new_tokens,
        "stop_policy": "stop token once nothing before it is masked (v2 official)",
    }


def effective_block_size(args: argparse.Namespace) -> int:
    """Block size actually used: a block larger than the canvas is one block."""
    return min(args.block_size, args.max_new_tokens)


def qwen3_regime(args: argparse.Namespace) -> dict[str, Any]:
    block = effective_block_size(args)
    return {
        "block_size": block,  # equal to max_new_tokens: one block, full diffusion
        "window_size": block,
        "n_blocks": math.ceil(args.max_new_tokens / block),
        "cache_mode": "none (the whole sequence is fed at every step)",
        "steps": args.steps,
        "max_new_tokens": args.max_new_tokens,
        "stop_policy": (
            "no early exit: runs until no mask is left, like the official MDLMSampler; the "
            "output is cut after the first <|im_end|>"
        ),
    }


def llada_regime(args: argparse.Namespace) -> dict[str, Any]:
    suppress = [] if args.no_eos_suppress else list(llada.DEFAULT_BEGIN_SUPPRESS)
    return {
        **qwen3_regime(args),
        "stop_policy": (
            "no early exit: runs until no mask is left, like LLaDA's generate(); the output is "
            "cut after the first <|eot_id|> or <|endoftext|>"
        ),
        "begin_suppress_ids": suppress,  # confidence 0 after the argmax (confidence_eos_eot_inf)
    }


def validate_llada(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """LLaDA's generate() asserts these, and only with them does the dLLM schedule (the oracle and
    `top-k-schedule`) equal LLaDA's: every block gets the same number of steps and every step
    reveals the same count, with no empty step
    [vault/10-research/investigations/2026-10-24-large-model-adapters.md]."""
    if args.steps is None:
        return
    block = effective_block_size(args)
    if args.max_new_tokens % block != 0:
        parser.error(f"--max-new-tokens must be a multiple of --block-size ({block}) for LLaDA")
    n_blocks = args.max_new_tokens // block
    if args.steps % n_blocks != 0:
        parser.error(f"--steps must be a multiple of the number of blocks ({n_blocks}) for LLaDA")
    per_block = args.steps // n_blocks
    if per_block > block or block % per_block != 0:
        parser.error(
            f"--steps must split each block evenly for LLaDA: {per_block} steps per block of "
            f"{block} tokens"
        )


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


def dream_regime(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "block_size": args.max_new_tokens,  # one window over the whole canvas
        "window_size": args.max_new_tokens,
        "n_blocks": 1,
        "cache_mode": "none (the whole sequence is fed at every step)",
        "steps": args.steps,
        "max_new_tokens": args.max_new_tokens,
        "alg": args.alg,
        "top_k": DREAM_TOP_K,
        "eps": DREAM_EPS,
        "stop_policy": (
            "no early exit: exactly --steps forwards, like the official diffusion_generate; the "
            "output is cut after the first <|endoftext|> or <|im_end|>"
        ),
    }


def validate_dream(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Dream runs its official schedule only: `--planner topk --steps N`."""
    if args.planner != "topk" or args.steps is None or args.k is not None:
        parser.error("Dream needs --planner topk --steps N (its official schedule)")
    for name, default in DREAM_DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error(f"--temperature must be finite and >= 0, got {args.temperature}")
    if not 0 < args.top_p <= 1:
        parser.error(f"--top-p must be in (0, 1], got {args.top_p}")


@dataclass(frozen=True)
class ModelProfile:
    """Everything `main` needs to know about one model besides its adapter."""

    loader: Callable[..., tuple[Any, Any]]
    check_new_tokens: Callable[[int], str | None]
    make_windows: Callable[[], WindowPolicy]
    make_stop: Callable[[Any], StopPolicy]
    regime: Callable[[argparse.Namespace], dict[str, Any]]
    supports_steps: bool  # `--steps`: the library's top-k schedule (full diffusion only)
    supports_blocks: bool = False  # `--block-size`: semi-autoregressive blocks (full diffusion)
    chat_kwargs: Mapping[str, Any] = field(default_factory=dict)
    loader_kwargs: Callable[[argparse.Namespace], dict[str, Any]] = lambda _args: {}
    validate: Callable[[argparse.ArgumentParser, argparse.Namespace], None] | None = None
    supports_eos_suppress: bool = False  # `--no-eos-suppress` (LLaDA only)
    supports_sampling: bool = False  # `--alg`, `--temperature`, `--top-p` (Dream only)
    schedule_rule: str = "top-k-schedule"  # count rule behind `--planner topk --steps`
    sampling: Callable[[argparse.Namespace], dict[str, Any]] | None = None  # manifest.sampling
    check_context: Callable[[int, int], str | None] | None = None  # prompt plus new tokens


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
        loader_kwargs=lambda args: {"eos_suppress": not args.no_eos_suppress},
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
        loader_kwargs=lambda args: {
            "alg": args.alg,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": DREAM_TOP_K,
        },
        validate=validate_dream,
        supports_sampling=True,
        schedule_rule="top-k-schedule-dream",
        sampling=lambda args: {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
        },
        check_context=check_dream_context,
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(load_registry()))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="prompt text")
    source.add_argument("--prompt-file", type=Path, help="UTF-8 file with the prompt text")
    parser.add_argument("--planner", choices=["threshold", "topk"], default="threshold")
    parser.add_argument("--tau", type=float, help="threshold: strict > tau (plus the best token)")
    parser.add_argument("--k", type=int, help="top-k: tokens per step")
    parser.add_argument(
        "--steps",
        type=int,
        help=(
            "top-k with the official step schedule (full-diffusion models: qwen3-0.6b-mdlm, "
            "llada-8b-instruct): nominal steps"
        ),
    )
    parser.add_argument(
        "--block-size",
        type=int,
        help=(
            "full-diffusion models only: decode in semi-autoregressive blocks of this many tokens, "
            f"left to right (default {DEFAULT_BLOCK_SIZE}; a value >= --max-new-tokens is one "
            "block, which for qwen3-0.6b-mdlm fills the tail with <|endoftext|>). For qwen3 it "
            "needs no divisibility: the last block may be partial and --steps is split as "
            "ceil(steps / blocks) per block; llada-8b-instruct needs even splits. With "
            "--planner threshold or --planner topk --k it only restricts the candidates to the "
            "current block: --tau and --k are unchanged and apply per step inside it"
        ),
    )
    parser.add_argument(
        "--no-eos-suppress",
        action="store_true",
        help=(
            "llada-8b-instruct only: do not give <|endoftext|> and <|eot_id|> confidence 0 "
            "(the authors' confidence_eos_eot_inf, on by default)"
        ),
    )
    parser.add_argument(
        "--alg",
        choices=dream.ALGS,
        help=f"dream-7b-instruct only: confidence rule (default {DREAM_DEFAULTS['alg']})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help=(
            "dream-7b-instruct only: sampling temperature (default "
            f"{DREAM_DEFAULTS['temperature']}, the authors' eval recipe; 0 is argmax)"
        ),
    )
    parser.add_argument(
        "--top-p",
        type=float,
        help=f"dream-7b-instruct only: nucleus sampling (default {DREAM_DEFAULTS['top_p']})",
    )
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    return parser


def validate_steps(parser: argparse.ArgumentParser, args: argparse.Namespace, profile) -> None:
    if args.steps is None:
        if profile is not None and profile.supports_steps and args.planner == "topk":
            if args.k is None:
                parser.error("--planner topk needs --k or --steps")
        return
    if profile is None or not profile.supports_steps:
        parser.error(f"--steps does not apply to {args.model} (it has no step schedule)")
    if args.planner != "topk":
        parser.error("--steps only applies to --planner topk")
    if args.k is not None:
        parser.error("--steps and --k are mutually exclusive")
    if args.steps < 1:
        parser.error(f"--steps must be >= 1, got {args.steps}")


def validate_block_size(parser: argparse.ArgumentParser, args: argparse.Namespace, profile) -> None:
    if args.block_size is None:
        if profile is not None and profile.supports_blocks:
            args.block_size = DEFAULT_BLOCK_SIZE
        return
    if profile is None or not profile.supports_blocks:
        parser.error(f"--block-size does not apply to {args.model} (its block size is fixed)")
    if args.block_size < 1:
        parser.error(f"--block-size must be >= 1, got {args.block_size}")


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject bad arguments before any model is loaded (parser.error exits with status 2)."""
    profile = PROFILES.get(args.model)
    if profile is not None:
        problem = profile.check_new_tokens(args.max_new_tokens)
        if problem:
            parser.error(problem)
    if args.planner == "threshold":
        if args.k is not None:
            parser.error("--k does not apply to --planner threshold (use --tau)")
        if args.tau is not None and not math.isfinite(args.tau):
            parser.error(f"--tau must be finite, got {args.tau}")
    else:
        if args.tau is not None:
            parser.error("--tau does not apply to --planner topk (use --k)")
        if args.k is not None and args.k < 1:
            parser.error(f"--k must be >= 1, got {args.k}")
    validate_steps(parser, args, profile)
    validate_block_size(parser, args, profile)
    if args.no_eos_suppress and (profile is None or not profile.supports_eos_suppress):
        parser.error(f"--no-eos-suppress does not apply to {args.model}")
    if profile is None or not profile.supports_sampling:
        flags = (("--alg", args.alg), ("--temperature", args.temperature), ("--top-p", args.top_p))
        for flag, value in flags:
            if value is not None:
                parser.error(f"{flag} does not apply to {args.model}")
    if profile is not None and profile.validate is not None:
        profile.validate(parser, args)
    if args.prompt_file is not None and not args.prompt_file.is_file():
        parser.error(f"--prompt-file not found: {args.prompt_file}")


def build_cli_planner(args: argparse.Namespace) -> Planner:
    """The planner the flags ask for. `topk --steps N` is the official schedule of the library
    sampler for `--max-new-tokens` masks, restarted in every block of `--block-size`
    (`top-k-schedule`)."""
    if args.planner == "topk" and args.steps is not None:
        profile = PROFILES.get(args.model)
        if profile is not None and profile.schedule_rule != "top-k-schedule":
            return build_planner(
                profile.schedule_rule, steps=args.steps, n_masked=args.max_new_tokens
            )
        block = effective_block_size(args)
        return build_planner(
            "top-k-schedule",
            steps=args.steps,
            n_masked=args.max_new_tokens,
            block_size=None if block == args.max_new_tokens else block,
        )
    return build_planner(args.planner, tau=args.tau, k=args.k)


def build_windows(profile: ModelProfile, args: argparse.Namespace) -> WindowPolicy:
    """The model's window policy; full-diffusion models use blocks unless one block covers the
    whole canvas."""
    if profile.supports_blocks and effective_block_size(args) < args.max_new_tokens:
        return GenerationBlocks(args.block_size)
    return profile.make_windows()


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


def run_slug(args: argparse.Namespace) -> str:
    if args.planner == "topk" and args.steps is not None:
        return f"{args.model}-{args.planner}-steps{args.steps}"
    param = args.tau if args.planner == "threshold" else args.k
    return f"{args.model}-{args.planner}-{param}"


def prompt_manifest(args: argparse.Namespace, chat_kwargs: Mapping[str, Any] | None) -> dict:
    """How the prompt was built (manifest.prompt). The template kwargs apply only with --chat,
    as in encode_prompt."""
    return {
        "chat": bool(args.chat),
        "chat_template_kwargs": dict(chat_kwargs or {}) if args.chat else {},
        "system": None,
    }


def make_manifest(args, profile, entry, adapter, tokenizer, planner, ids) -> dict:
    return build_manifest(
        run_id=make_run_id(run_slug(args)),
        model_key=args.model,
        model_entry=entry,
        spec=adapter.spec,
        vocab_size=adapter.model.config.vocab_size,
        mask_token=tokenizer.convert_ids_to_tokens(adapter.spec.mask_id),
        dtype={
            "requested": args.dtype,
            "effective": str(next(adapter.model.parameters()).dtype),
            "softmax_dtype": "native",
            "attn_impl": getattr(adapter.model.config, "_attn_implementation", None),
        },
        regime=profile.regime(args),
        planner=planner.describe(),
        sampling=(
            profile.sampling(args)
            if profile.sampling is not None
            else {"temperature": 0, "top_p": None, "seed": args.seed}
        ),
        dataset={"name": "cli", "split": None, "n": 1, "prompt_ids": [ids.tolist()]},
        prompt=prompt_manifest(args, profile.chat_kwargs),
    )


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    profile = PROFILES.get(args.model)
    if profile is None:
        parser.error(f"no adapter for {args.model} yet (available: {', '.join(PROFILES)})")
    try:
        planner = build_cli_planner(args)
    except ValueError as err:
        parser.error(str(err))
    prompt_text = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    random.seed(args.seed)  # numpy is not a direct dependency
    # Sampling adapters (Dream with temperature > 0) draw from the global torch generator, as the
    # official samplers do; the greedy ones use no RNG.
    torch.manual_seed(args.seed)

    entry = get_entry(args.model)
    adapter, tokenizer = profile.loader(
        entry, resolve_dtype(args.dtype), **profile.loader_kwargs(args)
    )
    ids = encode_prompt(
        tokenizer, prompt_text, args.chat, adapter.model.device, profile.chat_kwargs
    )
    if profile.check_context is not None:
        problem = profile.check_context(int(ids.numel()), args.max_new_tokens)
        if problem:
            parser.error(problem)
    manifest = make_manifest(args, profile, entry, adapter, tokenizer, planner, ids)
    manifest = {**manifest, "run_id": unique_run_id(args.runs_dir, manifest["run_id"])}
    run_dir, result = run_and_write(
        adapter=adapter,
        tokenizer=tokenizer,
        planner=planner,
        windows=build_windows(profile, args),
        stop=profile.make_stop(adapter),
        prompt_ids=ids,
        prompt_text=prompt_text,
        max_new_tokens=args.max_new_tokens,
        manifest=manifest,
        runs_root=args.runs_dir,
    )
    generated = list(result.output_ids[result.prompt_len :])
    print(f"run dir: {run_dir}")
    print(f"prompt tokens: {result.prompt_len}, generated: {result.n_generated}")
    print(f"NFE by role: {result.counters.nfe_by_role}, wall: {result.wall_s:.2f} s")
    print(f"stopped by: {result.stopped_by}")
    print(tokenizer.decode(generated, clean_up_tokenization_spaces=False))


if __name__ == "__main__":
    main()
