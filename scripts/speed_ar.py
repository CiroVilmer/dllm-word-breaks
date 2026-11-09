"""AR-only wall-clock timing of `model.generate` (scope: ar-only). Decodes on GPU: human-run.

Usage:
    uv run python scripts/speed_ar.py --model qwen3-0.6b-ar \
        --spec configs/experiments/h001-smoke.yaml --pairs-with qwen3-0.6b-mdlm \
        --max-batch 8 --warmup 2 --repeats 3
    uv run python scripts/speed_ar.py --model qwen2.5-7b-instruct-ar \
        --pairs-with fast-dllm-v2-7b --memory-check

Scope. Only autoregressive models are timed; no dLLM speed is measured here and no dLLM-vs-AR
number comes out of this script (the batched dLLM side is scripts/speed_dllm.py; a ratio is
computed elsewhere, from both files). Every output file says `"scope": "ar-only"`.

Protocol. Model load is excluded; warmup generates are excluded from every statistic; CUDA is
synced once before and once after each timed `generate` call and nowhere else; batches are the
bench's canonical batches over the item ids (longest prompt first, then id; last batch short;
prompts never cycled or duplicated), left-padded, and only real new tokens (up to the first stop
id) count; each timed batch records its item ids and generated ids (`per_batch`), and words with
the dLLM side's word code; the sweep runs batch 1, 2, 4, ... --max-batch and stops cleanly at the
first OOM or after the first rung that holds every prompt in one batch (`batch` and the file
name are the realized batch size, `batch_requested` the rung). Prompts, `max_new_tokens`, dtype
and stop ids come from the bench spec and the registry pair, so they match the bench cells this
model pairs with: the prompt set is the cell-level `limit` of the spec's autoregressive cell of
the model (else of the paired dLLM's cell), selected by the bench's own `select_items`, not the
whole dataset. `--limit`, `--max-new-tokens` and `--dtype` override that; each override that
differs from the bench cell is warned about and recorded in `bench_alignment`
(`matches_bench: false`). `--fixed-length` forces exactly N tokens (min_new_tokens = N, no eos).

`--memory-check` instead generates once for the --max-batch longest prompts (default 16) with
min_new_tokens = --max-new-tokens (default 1280; forced length, the AR counterpart of the dLLM
stop suppression) and records peak allocated and reserved memory or an OOM. Not timed. Its
`bench_alignment` records the token count used, as an intended override (no warning).

Items and exact batches (checkpoint 0 smoke). `--lang es|en` keeps one language before `--limit`
(`select_speed_items`, the same call in both scripts), so a batch never mixes languages;
`--require-full-batches` refuses an item count that is not a multiple of the batch;
`--dataset PATH` replaces the spec's dataset (recorded as `dataset`). Every output file records
`lang`, `item_ids`, `dataset` and `started_at_utc`; each timed batch records `prompt_lens`; a
memory file records `reached_cap`.
`--batch N` times exactly batch N (no ladder; exclusive with `--max-batch`).

Output (<batch> is the realized batch size): runs/speed/<UTC timestamp>-<model>-b<batch>.json,
one file per batch size, or
<UTC timestamp>-<model>-b<batch>-memory.json (gitignored, never results/). Code:
`dllm_planners.speed.ar`.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before torch/transformers read HF_HOME

import torch  # noqa: E402

from dllm_planners.bench.spec import load_spec  # noqa: E402
from dllm_planners.models.ar import ar_pair  # noqa: E402
from dllm_planners.models.registry import get_entry, load_registry  # noqa: E402
from dllm_planners.runs import RunConfig, prompt_encoder, resolve_dtype  # noqa: E402
from dllm_planners.runs.config import validate_config  # noqa: E402
from dllm_planners.runs.profiles import PROFILES, resolve_defaults  # noqa: E402
from dllm_planners.speed.ar import (  # noqa: E402
    SCOPE,
    ar_keys,
    batch_ladder,
    bench_alignment,
    memory_check_alignment,
    memory_check_ar,
    run_speed,
)
from dllm_planners.speed.batching import select_speed_items, speed_dataset  # noqa: E402
from dllm_planners.trace.manifest import git_info  # noqa: E402

MEMORY_BATCH = 16
MEMORY_MAX_NEW_TOKENS = 1280


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(load_registry()))
    parser.add_argument("--pairs-with", help="the dLLM this AR model is the control of")
    parser.add_argument(
        "--spec",
        type=Path,
        default=ROOT / "configs" / "experiments" / "h001-smoke.yaml",
        help="bench spec: dataset, prompt subset, max_new_tokens and dtype come from it",
    )
    parser.add_argument(
        "--limit", type=int, help="default: the limit of the paired bench cell (override: warned)"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help=f"default: the spec's (override: warned); --memory-check: {MEMORY_MAX_NEW_TOKENS}",
    )
    parser.add_argument(
        "--dtype", choices=["auto", "fp16", "bf16"], help="default: the spec's (override: warned)"
    )
    parser.add_argument("--fixed-length", action="store_true", help="force exactly N new tokens")
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument(
        "--max-batch",
        type=int,
        help="sweep 1, 2, 4, ... this value (default 1); --memory-check: the batch "
        f"(default {MEMORY_BATCH})",
    )
    sizes.add_argument(
        "--batch",
        type=int,
        help="time exactly this batch size, no ladder (with --memory-check: the batch)",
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
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--memory-check",
        action="store_true",
        help="forced-length generate of the longest prompts; records peak memory, not speed",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "speed")
    return parser


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    if get_entry(args.model).get("paradigm") != "autoregressive":
        parser.error(
            f"{args.model!r} is not an autoregressive model; this script is AR-only "
            f"(scope {SCOPE}). AR keys: {', '.join(ar_keys())}"
        )
    if args.batch is not None:
        max_batch = args.batch
    elif args.max_batch is not None:
        max_batch = args.max_batch
    else:
        max_batch = MEMORY_BATCH if args.memory_check else 1
    if max_batch < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("--batch, --max-batch and --repeats must be >= 1 and --warmup >= 0")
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
    dtype_name = args.dtype or spec.dtype
    cfg = resolve_defaults(
        RunConfig(
            model=args.model,
            pairs_with=args.pairs_with,
            max_new_tokens=max_new,
            dtype=dtype_name,
            seed=args.seed,
            chat=dataset_items[0].chat,
        )
    )
    problems = validate_config(cfg)
    if problems:
        parser.error(problems[0])
    try:
        alignment = bench_alignment(
            spec,
            args.model,
            cfg.pairs_with,
            limit=args.limit,
            max_new_tokens=None if args.memory_check else args.max_new_tokens,
            dtype=args.dtype,
        )
    except ValueError as exc:
        parser.error(str(exc))
    for warning in alignment["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    if args.memory_check:  # the memory check's token count is intended, not a mismatch
        alignment = memory_check_alignment(alignment, max_new)
    pair = ar_pair(get_entry(args.model), cfg.pairs_with)
    try:
        items = select_speed_items(
            dataset_items,
            lang=args.lang,
            limit=alignment["limit"],
            require_full_batch=(
                args.batch if args.require_full_batches and not args.memory_check else None
            ),
        )  # the bench's own selection, after the language filter
    except ValueError as exc:
        parser.error(str(exc))
    torch.manual_seed(args.seed)  # greedy draws nothing; recorded for completeness

    profile = PROFILES[cfg.model]
    entry = get_entry(cfg.model)
    dtype = resolve_dtype(cfg.dtype)
    adapter, tokenizer = profile.loader(entry, dtype, **profile.loader_kwargs(cfg))  # not timed
    encode = prompt_encoder(cfg, tokenizer, "cpu")
    prompts = {item.id: encode(item.text, item.chat) for item in items}  # canonical batch keys
    decode_text = (
        None
        if tokenizer is None
        else lambda ids: tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    context = {
        "git": git_info(ROOT),
        "spec": {"path": str(args.spec), "name": spec.name, "dataset_sha": spec.dataset_sha},
        "bench_alignment": alignment,
        "attn_implementation": getattr(adapter, "attn_implementation", None),
    }
    if args.memory_check:
        result = memory_check_ar(
            adapter.model,
            prompts,
            model_key=args.model,
            pair=pair,
            batch=max_batch,
            max_new_tokens=max_new,
            pad_id=adapter.pad_id,
            lang=args.lang,
            dataset=dataset_info,
        )
        result = {
            **result,
            "dtype": str(dtype).removeprefix("torch."),
            "seed": args.seed,
            **context,
        }
        path = args.out_dir / f"{stamp}-{args.model}-b{result['batch']}-memory.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if result["oom"]:
            print(f"memory check batch {result['batch']}: OOM -> {path}")
        else:
            print(
                f"memory check batch {result['batch']}, {max_new} tokens: peak allocated "
                f"{result['peak_allocated_gib']} GiB, reserved {result['peak_reserved_gib']} GiB "
                f"-> {path}"
            )
        print(f"scope: {SCOPE} (no dLLM numbers)")
        return
    for b in [args.batch] if args.batch is not None else batch_ladder(max_batch):
        result = run_speed(
            adapter.model,
            tokenizer,
            prompts,
            model_key=args.model,
            pair=pair,
            batch=b,
            max_new_tokens=max_new,
            fixed_length=args.fixed_length,
            warmup=args.warmup,
            repeats=args.repeats,
            sync=torch.cuda.synchronize,
            dtype=str(dtype).removeprefix("torch."),
            seed=args.seed,
            pad_id=adapter.pad_id,
            decode_text=decode_text,
            lang=args.lang,
            dataset=dataset_info,
        )
        result = {**result, **context}
        realized = result["batch"]  # file names carry the realized batch size
        path = args.out_dir / f"{stamp}-{args.model}-b{realized}.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        tps, lat = result["tokens_per_s"], result["latency_s"]
        if result["oom_at_batch"] is not None:
            print(f"batch {realized}: OOM, stopping the sweep -> {path}")
            break
        print(
            f"batch {realized}: {tps:.1f} tokens/s, latency p50 {lat['p50']:.3f} s "
            f"p90 {lat['p90']:.3f} s, peak allocated {result['peak_allocated_gib']} GiB, "
            f"reserved {result['peak_reserved_gib']} GiB -> {path}"
        )
        if b >= len(prompts):  # every prompt ran in one batch: a larger rung repeats it
            break
    print(f"scope: {SCOPE} (no dLLM numbers)")


if __name__ == "__main__":
    main()
