"""Decode one prompt with a registry model and write a trace run directory (runs/<run_id>/).

Usage:
    uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat \
        --planner threshold --tau 0.9 --max-new-tokens 128
"""

import argparse
import math
import random
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before torch/transformers read HF_HOME

import torch  # noqa: E402

from dllm_planners.decoding.planners.planner import build_planner  # noqa: E402
from dllm_planners.decoding.stop import StopPolicy  # noqa: E402
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks  # noqa: E402
from dllm_planners.models.fast_dllm_v2 import load_fast_dllm_v2  # noqa: E402
from dllm_planners.models.registry import get_entry, load_registry  # noqa: E402
from dllm_planners.runner import run_and_write  # noqa: E402
from dllm_planners.trace.manifest import build_manifest, make_run_id  # noqa: E402

ADAPTERS = {"fast-dllm-v2-1.5b": load_fast_dllm_v2}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
BF16_MIN_COMPUTE_MAJOR = 8  # Ampere or newer; Turing has no native bf16
BLOCK_SIZE = 32
WINDOW_SIZE = 8


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(load_registry()))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="prompt text")
    source.add_argument("--prompt-file", type=Path, help="UTF-8 file with the prompt text")
    parser.add_argument("--planner", choices=["threshold", "topk"], default="threshold")
    parser.add_argument("--tau", type=float, help="threshold: strict > tau (plus the best token)")
    parser.add_argument("--k", type=int, help="top-k: tokens per step")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject bad arguments before any model is loaded (parser.error exits with status 2)."""
    mnt = args.max_new_tokens
    if mnt < BLOCK_SIZE or mnt % BLOCK_SIZE != 0:
        parser.error(
            f"--max-new-tokens must be a multiple of {BLOCK_SIZE} and >= {BLOCK_SIZE} "
            f"(the v2 loop decodes whole blocks), got {mnt}"
        )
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
    if args.prompt_file is not None and not args.prompt_file.is_file():
        parser.error(f"--prompt-file not found: {args.prompt_file}")


def unique_run_id(runs_dir: Path, run_id: str) -> str:
    """Return run_id, or run_id-2, run_id-3, ... if that directory already exists."""
    candidate, n = run_id, 1
    while (runs_dir / candidate).exists():
        n += 1
        candidate = f"{run_id}-{n}"
    return candidate


def resolve_dtype(name: str) -> torch.dtype:
    if name != "auto":
        return DTYPES[name]
    major, _minor = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16


def encode_prompt(tokenizer, text: str, chat: bool, device: torch.device) -> torch.Tensor:
    if chat:
        messages = [{"role": "user", "content": text}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    return ids.to(device)


def make_manifest(args, entry, adapter, tokenizer, planner, ids) -> dict:
    param = args.tau if args.planner == "threshold" else args.k
    return build_manifest(
        run_id=make_run_id(f"{args.model}-{args.planner}-{param}"),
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
        regime={
            "block_size": BLOCK_SIZE,
            "window_size": WINDOW_SIZE,
            "cache_mode": "prefix-only (use_block_cache=False)",
            "steps": None,
            "max_new_tokens": args.max_new_tokens,
            "stop_policy": "stop token once nothing before it is masked (v2 official)",
        },
        planner=planner.describe(),
        sampling={"temperature": 0, "top_p": None, "seed": args.seed},
        dataset={"name": "cli", "split": None, "n": 1, "prompt_ids": [ids.tolist()]},
    )


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    adapter_loader = ADAPTERS.get(args.model)
    if adapter_loader is None:
        parser.error(f"no adapter for {args.model} yet (available: {', '.join(ADAPTERS)})")
    try:
        planner = build_planner(args.planner, tau=args.tau, k=args.k)
    except ValueError as err:
        parser.error(str(err))
    prompt_text = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    random.seed(args.seed)  # numpy is not a direct dependency; decoding is greedy (no RNG used)
    torch.manual_seed(args.seed)

    entry = get_entry(args.model)
    adapter, tokenizer = adapter_loader(entry, resolve_dtype(args.dtype))
    ids = encode_prompt(tokenizer, prompt_text, args.chat, adapter.model.device)
    manifest = make_manifest(args, entry, adapter, tokenizer, planner, ids)
    manifest = {**manifest, "run_id": unique_run_id(args.runs_dir, manifest["run_id"])}
    run_dir, result = run_and_write(
        adapter=adapter,
        tokenizer=tokenizer,
        planner=planner,
        windows=AbsoluteAlignedBlocks(BLOCK_SIZE, WINDOW_SIZE),
        stop=StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id),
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
