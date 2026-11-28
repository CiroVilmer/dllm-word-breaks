"""Wall-clock timing of the batched Fast-dLLM v2 decoder (scope: dllm-batched). Decodes on GPU:
human-run.

Usage:
    uv run python scripts/speed_dllm.py --model fast-dllm-v2-7b \
        --spec configs/experiments/h001-smoke.yaml --batch 16 --warmup 2 --repeats 3
    uv run python scripts/speed_dllm.py --model fast-dllm-v2-7b --memory-check

Scope. Only the batched Fast-dLLM v2 loop (`decoding.batch_loop.decode_batch`, vectorized
threshold path, sub-block cache, no step records) is timed. No AR number comes out of this script
(the AR side is scripts/speed_ar.py); every output file says `"scope": "dllm-batched"`.

Protocol. Model load is excluded; warmup calls are excluded from every statistic; each timed
batch is `sync(); t0; decode_batch(...); sync()`; batches are the bench's canonical batches
(longest prompt first, last batch short, never cycled); tokens per row count up to and including
the first stop id. Prompts come from the bench spec, selected by the bench's own `select_items`
with the cell-level `limit` of the model's cells in the spec; `--limit` and `--max-new-tokens`
override that (warned and recorded in `bench_alignment`). `--finished-rows keep` (default) keeps
finished rows inert in the batch, as HF generate; `drop` is the official removal (sensitivity
row). `--tau` defaults to 0.9, the official threshold (vault/10-research/investigations/
2026-11-07-batched-dllm-decoding.md, decision 6).

`--memory-check` instead decodes the --batch longest prompts (default 16) once with the stop id
suppressed, to --max-new-tokens (default 1280), and records peak allocated and reserved memory
or an OOM.

Items and exact batches (checkpoint 0 smoke). `--lang es|en` keeps one language before `--limit`
(`select_speed_items`, the same call in both scripts), so a batch never mixes languages;
`--require-full-batches` refuses an item count that is not a multiple of the batch;
`--dataset PATH` replaces the spec's dataset (recorded as `dataset`). Every output file records
`lang`, `item_ids`, `dataset` and `started_at_utc`; each timed batch records `prompt_lens`; a
memory file records `reached_cap`.

Output (<batch> is the realized batch size, rows of the largest batch run):
runs/speed/<UTC timestamp>-<model>-dllm-b<batch>[-<finished_rows>|-memory].json
(gitignored, never results/). Code: `dllm_planners.speed.dllm`.
"""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before torch/transformers read HF_HOME

import torch  # noqa: E402

from dllm_planners.bench.spec import load_spec  # noqa: E402
from dllm_planners.models.registry import get_entry  # noqa: E402
from dllm_planners.runs import RunConfig, prompt_encoder, resolve_dtype  # noqa: E402
from dllm_planners.runs.config import validate_config  # noqa: E402
from dllm_planners.runs.profiles import (  # noqa: E402
    BATCHED_LOADER_KWARGS,
    PROFILES,
    resolve_defaults,
)
from dllm_planners.speed.ar import bench_alignment, memory_check_alignment  # noqa: E402
from dllm_planners.speed.batching import select_speed_items, speed_dataset  # noqa: E402
from dllm_planners.speed.dllm import SCOPE, memory_check, run_speed_dllm  # noqa: E402
from dllm_planners.trace.manifest import git_info  # noqa: E402

DEFAULT_TAU = 0.9  # official Fast-dLLM v2 threshold (decision 6 of the spec note)
MEMORY_BATCH = 16
MEMORY_MAX_NEW_TOKENS = 1280
ATTN_IMPLEMENTATION = "sdpa"  # recorded in every output file, see main()


def batched_keys() -> list[str]:
    # Fast-dLLM v2 only: this script times `decode_batch` (its vectorized threshold path, the
    # sub-block cache knobs). The Nemotron profiles also have a batch loader
    # (models/nemotron_batch.py); their timing path is scripts/nemotron_smoke.py
    return sorted(
        k
        for k, p in PROFILES.items()
        if p.batch_loader is not None and k.startswith("fast-dllm-v2")
    )


def other_batched_model(argv: list[str]) -> str | None:
    """The `--model` of `argv` when it is a model with a batched decoder this script does not
    time (the Nemotron keys), else None (argparse's `choices` reports any other bad key)."""
    model = None
    for i, arg in enumerate(argv):
        if arg == "--model" and i + 1 < len(argv):
            model = argv[i + 1]
        elif arg.startswith("--model="):
            model = arg.split("=", 1)[1]
    profile = PROFILES.get(model) if model is not None else None
    if getattr(profile, "batch_loader", None) is None or model in batched_keys():
        return None
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=batched_keys())
    parser.add_argument(
        "--spec",
        type=Path,
        default=ROOT / "configs" / "experiments" / "h001-smoke.yaml",
        help="bench spec: dataset, prompt subset, max_new_tokens and dtype come from it",
    )
    parser.add_argument(
        "--limit", type=int, help="default: the limit of the model's bench cells (override: warned)"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help=f"default: the spec's (override: warned); --memory-check: {MEMORY_MAX_NEW_TOKENS}",
    )
    parser.add_argument(
        "--batch", type=int, help=f"batch size (default 1; --memory-check: {MEMORY_BATCH})"
    )
    parser.add_argument(
        "--lang",
        choices=["es", "en"],
        help="time only the items of this language (filter first, then --limit); a batch never "
        "mixes languages. Default: both, as the file holds them",
    )
    parser.add_argument(
        "--require-full-batches",
        action="store_true",
        help="refuse unless the item count is a multiple of the batch size (no short last batch)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help="JSONL dataset that replaces the spec's (recorded in the output as `dataset`)",
    )
    parser.add_argument(
        "--no-block-cache",
        action="store_true",
        help="DIAGNOSTIC for check d, not a speed measure: load the adapter without the sub-block "
        "cache (the file says block_cache false and diagnostic; table 40 refuses it); refused "
        "with --memory-check",
    )
    parser.add_argument("--tau", type=float, default=DEFAULT_TAU)
    parser.add_argument("--finished-rows", choices=["keep", "drop"], default="keep")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--memory-check",
        action="store_true",
        help="forced-length decode of the longest prompts; records peak memory, not speed",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "speed")
    return parser


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    other = other_batched_model(sys.argv[1:] if argv is None else list(argv))
    if other is not None:
        parser.error(
            f"{other!r} has its own batched decoder (models/nemotron_batch.py), which this "
            "Fast-dLLM v2 timing script does not run: its timing path is scripts/nemotron_smoke.py"
        )
    args = parser.parse_args(argv)
    if args.batch is not None:
        batch = args.batch
    else:
        batch = MEMORY_BATCH if args.memory_check else 1
    if batch < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("--batch and --repeats must be >= 1 and --warmup >= 0")
    if args.no_block_cache and args.memory_check:
        parser.error(
            "--no-block-cache is a check-d diagnostic; it cannot be combined with --memory-check"
        )
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    spec = load_spec(args.spec)
    try:
        dataset_items, dataset_info = speed_dataset(spec, args.dataset)
    except (OSError, ValueError) as exc:
        parser.error(f"--dataset: {exc}")
    if args.max_new_tokens is not None:
        max_new = args.max_new_tokens
    else:
        max_new = MEMORY_MAX_NEW_TOKENS if args.memory_check else spec.max_new_tokens
    if max_new < 1:
        parser.error("--max-new-tokens must be >= 1")
    cfg = resolve_defaults(
        RunConfig(
            model=args.model,
            max_new_tokens=max_new,
            dtype=spec.dtype,
            seed=args.seed,
            chat=dataset_items[0].chat,
        )
    )
    problems = validate_config(cfg)
    if problems:
        parser.error(problems[0])
    try:  # the model's own dLLM cells (pairs_with = the model itself selects them)
        alignment = bench_alignment(
            spec,
            args.model,
            args.model,
            limit=args.limit,
            max_new_tokens=None if args.memory_check else args.max_new_tokens,
            dtype=None,
        )
    except ValueError as exc:
        parser.error(str(exc))
    for warning in alignment["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    if args.memory_check:  # the memory check's token count is intended, not a mismatch
        alignment = memory_check_alignment(alignment, max_new)
    torch.manual_seed(args.seed)  # greedy threshold draws nothing; recorded for completeness
    try:
        items = select_speed_items(
            dataset_items,
            lang=args.lang,
            limit=alignment["limit"],
            require_full_batch=batch
            if args.require_full_batches and not args.memory_check
            else None,
        )  # the bench's own selection, after the language filter
    except ValueError as exc:
        parser.error(str(exc))

    entry = get_entry(args.model)
    dtype = resolve_dtype(cfg.dtype)
    batch_loader = PROFILES[args.model].batch_loader
    loader_kwargs = {
        **BATCHED_LOADER_KWARGS,
        **({"block_cache": False} if args.no_block_cache else {}),
    }
    adapter, tokenizer = batch_loader(entry, dtype, **loader_kwargs)  # not timed
    encode = prompt_encoder(cfg, tokenizer, adapter.model.device)
    prompts = {item.id: encode(item.text, item.chat) for item in items}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    if args.memory_check:
        result = memory_check(
            adapter,
            prompts,
            batch=batch,
            max_new_tokens=max_new,
            tau=args.tau,
            lang=args.lang,
            dataset=dataset_info,
        )
        suffix = "memory"
    else:
        result = run_speed_dllm(
            adapter,
            prompts,
            batch=batch,
            max_new_tokens=max_new,
            tau=args.tau,
            finished_rows=args.finished_rows,
            warmup=args.warmup,
            repeats=args.repeats,
            sync=torch.cuda.synchronize,
            clock=time.perf_counter,
            decode_text=lambda ids: tokenizer.decode(ids, clean_up_tokenization_spaces=False),
            lang=args.lang,
            dataset=dataset_info,
            allow_no_block_cache=args.no_block_cache,
        )
        suffix = args.finished_rows + ("-nocache" if args.no_block_cache else "")
    result = {
        **result,
        "model": args.model,
        "revision": entry.get("revision"),
        "dtype": str(dtype).removeprefix("torch."),
        "seed": args.seed,
        "git": git_info(ROOT),
        "spec": {"path": str(args.spec), "name": spec.name, "dataset_sha": spec.dataset_sha},
        "bench_alignment": alignment,
        "loader_kwargs": loader_kwargs,
        # the batch adapter exposes no attribute; the remote model's eval path hard-codes SDPA
        # [sourced: Efficient-Large-Model/Fast_dLLM_v2_7B @ 0661abf5 modeling.py L233-237:
        # `if self.training: flex attention else: ALL_ATTENTION_FUNCTIONS["sdpa"]`]
        "attn_implementation": ATTN_IMPLEMENTATION,
    }
    path = args.out_dir / f"{stamp}-{args.model}-dllm-b{result['batch']}-{suffix}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.memory_check:
        if result["oom"]:
            print(f"memory check batch {result['batch']}: OOM -> {path}")
        else:
            print(
                f"memory check batch {result['batch']}, {max_new} tokens: peak allocated "
                f"{result['peak_allocated_gib']} GiB, reserved {result['peak_reserved_gib']} GiB "
                f"-> {path}"
            )
    else:
        lat = result["latency_s"]
        if result["oom_at_batch"] is not None:
            print(f"batch {result['batch']} ({args.finished_rows}): OOM -> {path}")
        else:
            print(
                f"batch {result['batch']} ({args.finished_rows}): "
                f"{result['tokens_per_s']:.1f} tokens/s, "
                f"latency p50 {lat['p50']:.3f} s p90 {lat['p90']:.3f} s, peak reserved "
                f"{result['peak_reserved_gib']} GiB -> {path}"
            )
    print(f"scope: {SCOPE} (no AR numbers)")


if __name__ == "__main__":
    main()
