"""Decode one prompt with a registry model and write a trace run directory (runs/<run_id>/).

Usage:
    uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat \
        --planner threshold --tau 0.9 --max-new-tokens 128   # or --model fast-dllm-v2-7b
    uv run python scripts/run.py --model qwen3-0.6b-mdlm --prompt "Hola" --chat \
        --planner topk --steps 128 --max-new-tokens 128   # 4 blocks of 32 (the default)
    uv run python scripts/run.py --model llada-8b-instruct --prompt "Hola" --chat \
        --planner topk --steps 128 --max-new-tokens 128   # the authors' chat.py recipe

Profiles, validation and manifest building live in `dllm_planners.runs`; this is the argparse
front end.
"""

import argparse
import random
import sys
from dataclasses import asdict, fields
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before torch/transformers read HF_HOME

import torch  # noqa: E402

from dllm_planners.models import dream  # noqa: E402
from dllm_planners.models.registry import get_entry, load_registry  # noqa: E402
from dllm_planners.runner import run_and_write  # noqa: E402
from dllm_planners.runs import (  # noqa: E402
    PROFILES,
    RunConfig,
    build_planner_for,
    build_windows,
    check_dream_context,
    encode_prompt,
    make_manifest,
    prompt_encoder,
    prompt_manifest,
    resolve_defaults,
    resolve_dtype,
    run_slug,
    validate_config,
)
from dllm_planners.runs.profiles import DEFAULT_BLOCK_SIZE, DREAM_DEFAULTS  # noqa: E402
from dllm_planners.trace.manifest import unique_run_id  # noqa: E402

build_cli_planner = build_planner_for

# The CLI tests load this script and reach these by name (some are only re-exported here).
__all__ = [
    "PROFILES",
    "build_cli_planner",
    "build_parser",
    "build_windows",
    "check_dream_context",
    "encode_prompt",
    "load_registry",
    "main",
    "prompt_manifest",
    "run_slug",
    "unique_run_id",
    "validate_args",
]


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
    parser.add_argument(
        "--pairs-with",
        help=(
            "autoregressive models only: the dLLM this model is the control of; fixes the stop "
            "set and where the prompt ids come from (optional when the model has one pair). "
            "An AR model takes none of --tau, --k, --steps, --block-size: one token per forward"
        ),
    )
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    return parser


def config_from_args(args: argparse.Namespace) -> RunConfig:
    # The bench-only fields (`engine`, `batch_size`, `derive_from`) have no flag: their defaults.
    return RunConfig(**{f.name: getattr(args, f.name, f.default) for f in fields(RunConfig)})


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject bad arguments before any model is loaded (parser.error exits with status 2), then
    write the resolved model defaults back onto `args`."""
    cfg = config_from_args(args)
    for problem in validate_config(cfg):
        parser.error(problem)
    vars(args).update(asdict(resolve_defaults(cfg)))
    if args.prompt_file is not None and not args.prompt_file.is_file():
        parser.error(f"--prompt-file not found: {args.prompt_file}")


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    cfg = config_from_args(args)
    profile = PROFILES[cfg.model]  # validate_args rejected any model without a profile
    try:
        planner = build_planner_for(cfg)
    except ValueError as err:
        parser.error(str(err))
    prompt_text = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    random.seed(cfg.seed)  # numpy is not a direct dependency
    # Sampling adapters (Dream with temperature > 0) draw from the global torch generator, as the
    # official samplers do; the greedy ones use no RNG.
    torch.manual_seed(cfg.seed)

    entry = get_entry(cfg.model)
    adapter, tokenizer = profile.loader(
        entry, resolve_dtype(cfg.dtype), **profile.loader_kwargs(cfg)
    )
    ids = prompt_encoder(cfg, tokenizer, adapter.model.device)(prompt_text, cfg.chat)
    if profile.check_context is not None:
        problem = profile.check_context(int(ids.numel()), cfg.max_new_tokens)
        if problem:
            parser.error(problem)
    manifest = make_manifest(cfg, profile, entry, adapter, tokenizer, planner, ids)
    manifest = {**manifest, "run_id": unique_run_id(args.runs_dir, manifest["run_id"])}
    run_dir, result = run_and_write(
        adapter=adapter,
        tokenizer=tokenizer,
        planner=planner,
        windows=build_windows(profile, cfg),
        stop=profile.make_stop(adapter),
        prompt_ids=ids,
        prompt_text=prompt_text,
        max_new_tokens=cfg.max_new_tokens,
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
