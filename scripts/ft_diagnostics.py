"""Mechanism diagnostics of the Spanish fine-tune (design §6.3 D1, §6.2 D2b) and its timing.

    uv run python scripts/ft_diagnostics.py commits --runs RUN_DIR... --out CSV [--ar-teacher]
    uv run python scripts/ft_diagnostics.py argmax-compare --a KEY --b KEY --data VAL.jsonl \
        --n-blocks N|all --seed S --out CSV [--batch-size 4] [--dtype bf16]
    uv run python scripts/ft_diagnostics.py timing --spec SPEC --models KEY... --out CSV

- `commits` (D1) reads PARD traces (run directories of the bench) and writes one row per commit
  to CSV, plus `<CSV stem>-summary.csv` with one row per run. No GPU, except `--ar-teacher`:
  one causal pass of the runs' base model (AR mode) per output, on CUDA (GPU: human-run, ask
  first).
- `argmax-compare` (D2b, GPU: human-run, ask first) loads adapter key a, then b (one at a time,
  through the registry and the production loader, fingerprint checked), on the same seeded
  PARD-state canvases from the validation file (N of them, chosen by a seeded shuffle per
  `source`, round-robin across sources, so both Bactrian-X and GSM8K-es are represented; `all`:
  every canvas), and writes one row per canvas plus `<CSV stem>-summary.csv` (fraction of
  masked slots where the argmaxes differ, count and n: one `all` row and one row per source).
  It refuses, before loading anything, a validation file whose sha256 is not the `val_sha256`
  of both adapters' `step.json` (ruling R6), or two adapters that disagree on it.
- `timing` (GPU: human-run, ask first) times, for each model key, every frozen batch of the
  spec's Spanish population (the items of the key's batched cell without `conf_scale`, `lang ==
  es`), the same batches for every key: load outside the timer, one untimed warm-up batch, a
  sync before and after each timed batch (`analysis/commit_diag.time_models`). One row per
  (model, batch): elapsed seconds and sample count.

Every subcommand writes `<CSV stem>-manifest.json` (git sha and dirty flag, arguments, seed,
versions, time). Code: `dllm_planners.analysis.commit_diag`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before huggingface_hub reads HF_HOME / HF_TOKEN

from dllm_planners.analysis.commit_diag import (  # noqa: E402
    D2B_EPOCH,
    F1,
    FORCED_LEFTMOST,
    LATER,
    SELECTION_RULE,
    agreement_from_prefixes,
    ar_mode_argmax,
    ar_prefix_len,
    canvas_argmax,
    check_val_sha256,
    commit_stats,
    commits,
    compare_argmax,
    load_samples,
    pard_canvases,
    time_models,
)

SPANISH = "es"


def _sibling(out: Path, suffix: str) -> Path:
    return out.with_name(f"{out.stem}-{suffix}")


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if row.get(k) is None else row[k] for k in fields})


def _write_manifest(out: Path, command: str, body: dict[str, Any]) -> None:
    import torch
    import transformers

    from dllm_planners.trace.manifest import git_info

    manifest = {
        "command": command,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_info(ROOT),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        **body,
    }
    path = _sibling(out, "manifest.json")
    path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")


def _release(*_objects: Any) -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _require_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required (GPU work: human-run, ask the group first)")


# ---------------------------------------------------------------- commits (D1)

COMMIT_FIELDS = (
    "run",
    "model",
    "sample_id",
    "block",
    "frontier",
    "commit_len",
    "forced_leftmost",
    "frontier_conf",
    "ar_prefix",
    "ar_disagree",
)
SUMMARY_FIELDS = (
    "run",
    "model",
    "n_samples",
    "n_decode_steps",
    "mean_commit_len",
    "forced_leftmost_rate",
    "mean_frontier_conf",
    "frontier_freq",
    "frontier_conf",
    "frac_disagree",
    "mean_ar_prefix",
    "f1_n",
    "f1_frac_disagree",
    "f1_mean_ar_prefix",
    "later_n",
    "later_frac_disagree",
    "later_mean_ar_prefix",
)


def _run_model(run_dir: Path) -> tuple[str | None, str | None]:
    """(model key, effective dtype) from the run's manifest, (None, None) without one."""
    path = Path(run_dir) / "manifest.json"
    if not path.is_file():
        return None, None
    from dllm_planners.trace.io import read_manifest

    manifest = read_manifest(Path(run_dir))
    return manifest["model"]["key"], (manifest.get("dtype") or {}).get("effective")


def run_commits(run_dirs: Sequence[Path], out: Path, *, teacher: Any = None) -> None:
    """D1 over `run_dirs`: per-commit CSV at `out`, per-run summary next to it. `teacher`: the
    model whose AR mode scores the commits (None: no agreement columns)."""
    rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        model_key, _dtype = _run_model(run_dir)
        samples = load_samples(run_dir)
        if not samples:
            raise ValueError(f"{run_dir}: no finished sample")
        pooled = []
        pairs = []
        for s in samples:
            got = commits(s.steps, len(s.prompt_ids), s.output_ids)
            pooled += got
            argmax = (
                ar_mode_argmax(teacher, s.prompt_ids, s.output_ids)
                if teacher is not None and got
                else None
            )
            for c in got:
                prefix = None if argmax is None else ar_prefix_len(c, argmax)
                if prefix is not None:
                    pairs.append((c, prefix))
                rows.append(
                    {
                        "run": run_dir.name,
                        "model": model_key,
                        "sample_id": s.sample_id,
                        "block": c.block,
                        "frontier": c.frontier,
                        "commit_len": len(c.positions),
                        "forced_leftmost": int(FORCED_LEFTMOST in c.reasons),
                        "frontier_conf": c.frontier_conf,
                        "ar_prefix": prefix,
                        "ar_disagree": None if prefix is None else int(prefix < len(c.positions)),
                    }
                )
        stats = commit_stats(pooled)
        line = {
            "run": run_dir.name,
            "model": model_key,
            "n_samples": len(samples),
            "n_decode_steps": stats.n_decode_steps,
            "mean_commit_len": stats.mean_commit_len,
            "forced_leftmost_rate": stats.forced_leftmost_rate,
            "mean_frontier_conf": stats.mean_frontier_conf,
            "frontier_freq": json.dumps(stats.frontier_freq),
            "frontier_conf": json.dumps(stats.frontier_conf),
        }
        if teacher is not None:
            agree = agreement_from_prefixes(pairs)
            line |= {"frac_disagree": agree.frac_disagree, "mean_ar_prefix": agree.mean_ar_prefix}
            for name in (F1, LATER):
                part = agree.by_frontier[name]
                line |= {
                    f"{name}_n": part["n"],
                    f"{name}_frac_disagree": part["frac_disagree"],
                    f"{name}_mean_ar_prefix": part["mean_ar_prefix"],
                }
        summary.append(line)
    _write_csv(out, rows, COMMIT_FIELDS)
    _write_csv(_sibling(out, "summary.csv"), summary, SUMMARY_FIELDS)


DTYPE_NAMES = {"bfloat16": "bf16", "float16": "fp16"}


def teacher_base(run_dirs: Sequence[Path], registry: dict | None = None) -> tuple[str, str]:
    """(base key, dtype name `bf16`/`fp16`) of the AR pass: one base for every run (adapter keys
    resolved to their base) and one recorded dtype. The bench records `dtype.effective` as
    `str(torch dtype)`, e.g. "torch.bfloat16"; the prefix is stripped."""
    from dllm_planners.models.registry import load_registry, resolve_base

    registry = load_registry() if registry is None else registry
    bases, dtypes = set(), set()
    for run_dir in run_dirs:
        key, dtype = _run_model(Path(run_dir))
        if key is None:
            raise ValueError(f"{run_dir}: no manifest.json, so no model to take the AR pass from")
        bases.add(resolve_base(key, registry))
        dtypes.add(str(dtype).removeprefix("torch."))
    if len(bases) != 1 or len(dtypes) != 1:
        raise ValueError(f"the runs need one base model and dtype, got {bases} and {dtypes}")
    base, dtype = bases.pop(), dtypes.pop()
    if dtype not in DTYPE_NAMES:
        raise ValueError(f"the runs record dtype {dtype!r}; the AR pass runs in bf16 or fp16")
    return base, DTYPE_NAMES[dtype]


def load_ar_teacher(run_dirs: Sequence[Path]) -> tuple[Any, dict[str, Any]]:
    """The runs' base model (`teacher_base`), loaded once in their dtype. GPU."""
    base, dtype = teacher_base(run_dirs)
    return load_registry_model(base, dtype), {"base": base, "dtype": dtype}


# ---------------------------------------------------------------- argmax-compare (D2b)

CANVAS_FIELDS = ("example_id", "source", "block", "frontier", "n_masked", "n_disagree")
D2B_FIELDS = (
    "a",
    "b",
    "source",
    "n_canvases",
    "n_masked",
    "n_disagree",
    "frac_disagree",
    "val_sha256",
)
ALL_SOURCES = "all"


def parse_n_blocks(value: str) -> int | None:
    """`--n-blocks`: a positive integer, or `all` (None: every canvas of the pool)."""
    if value == "all":
        return None
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"--n-blocks must be >= 1 or 'all', got {value}")
    return n


def run_argmax_compare(
    key_a: str,
    key_b: str,
    data: Path,
    *,
    n_blocks: int | None,
    seed: int,
    out: Path,
    adapter_dirs: dict[str, Path],
    load: Callable[[str], Any],
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    """D2b: check the validation file (R6) first, then load a, take its argmaxes, release it,
    load b, the same; write the CSVs (summary: one `all` row, then one row per source).
    `load(key)` returns the model (bare, adapter attached). Returns the summary rows."""
    from dllm_planners.training.filter import read_train

    sha = check_val_sha256(data, adapter_dirs[key_a], adapter_dirs[key_b])
    examples = read_train(data)
    canvases = pard_canvases(examples, n_blocks, seed)
    argmax = {}
    for key in (key_a, key_b):
        model = load(key)
        argmax[key] = canvas_argmax(model, examples, canvases, batch_size=batch_size)
        del model
        _release()
    result = compare_argmax(argmax[key_a], argmax[key_b], canvases)
    per = [
        {
            "example_id": c.example_id,
            "source": c.source,
            "block": c.block,
            "frontier": c.frontier,
            "n_masked": len(c.slots),
            "n_disagree": d,
        }
        for c, d in zip(canvases, result.per_canvas, strict=True)
    ]
    sources = sorted({c.source for c in canvases})
    groups = [(ALL_SOURCES, per)] + [(s, [r for r in per if r["source"] == s]) for s in sources]
    lines = []
    for source, rows in groups:
        n_masked = sum(r["n_masked"] for r in rows)
        n_disagree = sum(r["n_disagree"] for r in rows)
        lines.append(
            {
                "a": key_a,
                "b": key_b,
                "source": source,
                "n_canvases": len(rows),
                "n_masked": n_masked,
                "n_disagree": n_disagree,
                "frac_disagree": n_disagree / n_masked if n_masked else None,
                "val_sha256": sha,
            }
        )
    _write_csv(out, per, CANVAS_FIELDS)
    _write_csv(_sibling(out, "summary.csv"), lines, D2B_FIELDS)
    return lines


def registry_adapter_dir(key: str) -> Path:
    from dllm_planners.models.registry import get_entry

    entry = get_entry(key)
    if "adapter_of" not in entry:
        raise ValueError(f"{key} is not an adapter key: D2b compares two adapters")
    path = Path(entry["adapter"]["path"])
    return path if path.is_absolute() else ROOT / path


def load_registry_model(key: str, dtype_name: str) -> Any:
    """The model of a registry key through the production loader (adapter attached and its
    fingerprint checked). GPU."""
    from dllm_planners.models.nemotron import load_nemotron
    from dllm_planners.models.registry import get_entry
    from dllm_planners.runs import resolve_dtype

    _require_cuda()
    model, _tokenizer = load_nemotron(get_entry(key), resolve_dtype(dtype_name))
    return model


# ---------------------------------------------------------------- timing

TIMING_FIELDS = ("model", "batch_index", "n_samples", "elapsed_s", "batch_sig")


def _timing_cell(cells: Sequence[Any], key: str) -> Any:
    from dllm_planners.runs.config import ENGINE_BATCHED

    mine = [
        c
        for c in cells
        if c.model == key and c.config.engine == ENGINE_BATCHED and c.config.conf_scale is None
    ]
    if len(mine) != 1:
        raise ValueError(
            f"{key}: the spec needs exactly one batched cell of this model without conf_scale, "
            f"found {len(mine)}"
        )
    return mine[0]


@dataclass(frozen=True)
class TimingPlan:
    spec: Any
    cells: dict[str, Any]  # model key -> its plain batched cell
    item_ids: list[str]  # the Spanish population, shared by every key
    prompts: dict[str, list[int]]  # item id -> prompt ids (first key's tokenizer)
    batches: list[list[str]]  # frozen batches, the same for every key
    batch_size: int
    batching: str


def encode_population(spec: Any, cell: Any, item_ids: Sequence[str], tokenizer: Any) -> dict:
    """Item id -> prompt ids for `cell`'s model, as the bench encodes them."""
    from dllm_planners.runs import prompt_encoder

    items = {i.id: i for i in spec.items}
    encode = prompt_encoder(cell.run_config, tokenizer, "cpu")
    return {i: encode(items[i].text, items[i].chat).tolist() for i in item_ids}


def timing_plan(
    spec_path: Path, keys: Sequence[str], *, tokenizer_loader: Callable[[str, Any], Any]
) -> TimingPlan:
    """The cells, the Spanish population and the frozen batches of a timing run, before any
    model load. `tokenizer_loader(key, registry entry)` gives the first key's tokenizer (an
    adapter key's entry carries its base's hf_id and revision, resolved by the registry)."""
    from dllm_planners.bench.spec import expand, load_spec, select_items
    from dllm_planners.models.registry import get_entry
    from dllm_planners.speed.batching import batches_for

    if not keys:
        raise ValueError("timing needs at least one model key")
    spec = load_spec(spec_path)
    all_cells = expand(spec)
    cells = {key: _timing_cell(all_cells, key) for key in keys}
    ids = {
        key: [i.id for i in select_items(spec.items, c.limit) if i.lang == SPANISH]
        for key, c in cells.items()
    }
    first = keys[0]
    if not ids[first] or any(v != ids[first] for v in ids.values()):
        raise ValueError("the keys' cells must share one non-empty Spanish population")
    sizes = {(c.config.batch_size, c.config.batching) for c in cells.values()}
    if len(sizes) != 1:
        raise ValueError(f"the keys' cells batch differently: {sizes}")
    batch_size, batching = sizes.pop()
    tokenizer = tokenizer_loader(first, get_entry(first))
    prompts = encode_population(spec, cells[first], ids[first], tokenizer)
    batches = batches_for({k: len(v) for k, v in prompts.items()}, batch_size, batching)
    return TimingPlan(spec, cells, ids[first], prompts, batches, batch_size, batching)


def default_timing_load(key: str, cell: Any) -> tuple[Any, Any]:
    """(batch adapter, tokenizer) through the bench's loader (adapter attached). GPU."""
    from dllm_planners.bench.execute import default_loader
    from dllm_planners.models.registry import get_entry

    return default_loader(key, get_entry(key), cell.run_config)


def default_timing_decode(
    adapter: Any, key: str, cell: Any, prompts: Sequence[list[int]], batch: Sequence[str]
) -> Any:
    """The bench's batched call for `cell` (`PROFILES[key].batch_decode`), without step
    records (no per-forward sync inside the timed call). GPU."""
    import torch

    from dllm_planners.bench.execute import sample_seed
    from dllm_planners.runs import PROFILES, build_planner_for
    from dllm_planners.runs.profiles import BATCHED_FINISHED_ROWS

    cfg = cell.run_config
    scale = {} if cfg.conf_scale is None else {"conf_scale": cfg.conf_scale}
    return PROFILES[key].batch_decode(
        adapter,
        [torch.tensor(p, device=adapter.model.device) for p in prompts],
        cfg.max_new_tokens,
        planner=build_planner_for(cfg),
        finished_rows=BATCHED_FINISHED_ROWS,
        record_steps=False,
        seeds=[sample_seed(cell.seed, i) for i in batch],
        **scale,
    )


def _cuda_sync() -> None:
    import torch

    torch.cuda.synchronize()


def _default_tokenizer_loader(key: str, entry: Any) -> Any:
    from dllm_planners.runs.config import default_tokenizer_loader

    return default_tokenizer_loader(key, entry)


def run_timing(
    spec_path: Path,
    keys: Sequence[str],
    out: Path,
    *,
    load: Callable[[str, Any], tuple[Any, Any]] = default_timing_load,
    decode: Callable[..., Any] = default_timing_decode,
    sync: Callable[[], None] = _cuda_sync,
    clock: Callable[[], float] = time.perf_counter,
    tokenizer_loader: Callable[[str, Any], Any] = _default_tokenizer_loader,
    require_cuda: Callable[[], None] = _require_cuda,
    release: Callable[[], None] = _release,
) -> list[Any]:
    """`timing_plan`, then `time_models` over its frozen batches. Each key's loaded tokenizer
    must give the plan's prompt ids, or the run is refused before any batch of that key.
    `load(key, cell) -> (handle, tokenizer)`; `decode(handle, key, cell, prompt ids, item
    ids)`. The defaults are the bench's loader and batched call, on CUDA."""
    require_cuda()
    tp = timing_plan(spec_path, keys, tokenizer_loader=tokenizer_loader)

    def checked_load(key: str) -> Any:
        handle, tokenizer = load(key, tp.cells[key])
        if encode_population(tp.spec, tp.cells[key], tp.item_ids, tokenizer) != tp.prompts:
            raise ValueError(f"{key}: its tokenizer gives other prompt ids than {keys[0]}'s")
        return handle

    def run_batch(handle: Any, key: str, batch: Sequence[str]) -> Any:
        return decode(handle, key, tp.cells[key], [tp.prompts[i] for i in batch], list(batch))

    rows = time_models(
        keys,
        tp.batches,
        load=checked_load,
        decode=run_batch,
        sync=sync,
        clock=clock,
        release=release,
    )
    _write_csv(out, [r.__dict__ for r in rows], TIMING_FIELDS)
    _write_manifest(
        out,
        "timing",
        {
            "spec": {"path": str(spec_path), "name": tp.spec.name, "spec_sha": tp.spec.spec_sha},
            "models": list(keys),
            "cell_ids": {k: c.cell_id for k, c in tp.cells.items()},
            "lang": SPANISH,
            "batch_size": tp.batch_size,
            "batching": tp.batching,
            "batches": tp.batches,
            "record_steps": False,
            "warmup": "one untimed batch (the first frozen batch) per model load",
        },
    )
    return rows


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("commits", help="D1: PARD commit diagnostics from run directories")
    c.add_argument("--runs", nargs="+", required=True, type=Path)
    c.add_argument("--out", required=True, type=Path)
    c.add_argument("--ar-teacher", action="store_true", help="AR-mode agreement (GPU)")
    d = sub.add_parser("argmax-compare", help="D2b: argmax of two adapters (GPU)")
    d.add_argument("--a", required=True)
    d.add_argument("--b", required=True)
    d.add_argument("--data", required=True, type=Path, help="val-<tag>.jsonl (sha256 sidecar)")
    d.add_argument("--n-blocks", required=True, type=parse_n_blocks, help="N or all")
    d.add_argument("--seed", required=True, type=int)
    d.add_argument("--out", required=True, type=Path)
    d.add_argument("--batch-size", type=int, default=4)
    d.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    t = sub.add_parser("timing", help="seconds per batch on the frozen Spanish batches (GPU)")
    t.add_argument("--spec", required=True, type=Path)
    t.add_argument("--models", nargs="+", required=True)
    t.add_argument("--out", required=True, type=Path)
    return ap


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.command == "commits":
        teacher, info = (None, None)
        if args.ar_teacher:
            teacher, info = load_ar_teacher(args.runs)
        run_commits(args.runs, args.out, teacher=teacher)
        _write_manifest(
            args.out,
            "commits",
            {"runs": [str(r) for r in args.runs], "ar_teacher": info},
        )
        print(f"commits -> {args.out}")
    elif args.command == "argmax-compare":
        lines = run_argmax_compare(
            args.a,
            args.b,
            args.data,
            n_blocks=args.n_blocks,
            seed=args.seed,
            out=args.out,
            adapter_dirs={k: registry_adapter_dir(k) for k in (args.a, args.b)},
            load=lambda key: load_registry_model(key, args.dtype),
            batch_size=args.batch_size,
        )
        _write_manifest(
            args.out,
            "argmax-compare",
            {
                "args": {k: str(v) for k, v in vars(args).items()},
                "seed": args.seed,
                "n_blocks": "all" if args.n_blocks is None else args.n_blocks,
                "selection_rule": SELECTION_RULE,
                "frontier_draw": f"block_generator(seed, {D2B_EPOCH}, example id, block, "
                "'frontier'): f uniform in 1..31",
                "summary": lines,
            },
        )
        for line in lines:
            print(
                f"D2b {args.a} vs {args.b} [{line['source']}]: {line['n_disagree']} / "
                f"{line['n_masked']} masked slots differ ({line['frac_disagree']}) on "
                f"{line['n_canvases']} canvases"
            )
        print(f"-> {args.out}")
    else:
        run_timing(args.spec, args.models, args.out)
        print(f"timing -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
