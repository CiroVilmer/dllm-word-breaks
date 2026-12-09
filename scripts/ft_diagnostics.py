"""Mechanism diagnostics of the Spanish fine-tune (design §6.3 D1, §6.2 D2b) and its timing.

    uv run python scripts/ft_diagnostics.py commits --runs RUN_DIR... --out CSV [--ar-teacher]
    uv run python scripts/ft_diagnostics.py argmax-compare --a KEY --b KEY --data VAL.jsonl \
        --n-blocks N|all --seed S --out CSV [--batch-size 4] [--dtype bf16]
    uv run python scripts/ft_diagnostics.py timing --spec SPEC --models KEY... --out CSV
    uv run python scripts/ft_diagnostics.py timing --spec SPEC --config CFG [--config CFG ...] \
        --out CSV [--passes P] [--batch-size N] [--limit N]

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
- `timing --config` (GPU: human-run, ask first; repeatable, instead of `--models`) times
  configurations `KEY[,lora_impl=IMPL][,decode_rows=all|active][,finished_rows=keep|drop]`
  (defaults: peft-fp32, all, the bench's `BATCHED_FINISHED_ROWS`; IMPL one of
  `models.nemotron_lora.LORA_IMPLS`). Refused before any GPU work: a non-default lora_impl on a
  key without an adapter, `decode_rows=active` outside the Nemotron diffusion profile, a config
  listed twice, and keys whose cells differ in any decoding setting other than the model
  (planner and its parameters, max_new_tokens, dtype, seed, chat, grouping, batching, ...; the
  batch size may differ only with `--batch-size`). `--batch-size N` overrides the cells' batch
  size. `--limit N` keeps the first N ids, sorted, of the Spanish population (each cell's own
  spec `limit` is applied first, by the bench's tag round-robin; `--limit` itself is not that
  round-robin, so it can pick other items than a bench run with `limit: N` would); the frozen
  batches are recomputed from both.
  `--passes P` (default 1): odd passes run the configs in the given order, even passes reversed
  (a warning on stderr for an odd P > 1: the order effects are then not balanced).
  Consecutive configs of one key share a load; the LoRA implementation is switched in place
  (`set_lora_impl`, then gc and `torch.cuda.empty_cache`, read back, restored to peft-fp32
  before the release); one model resident at a time; one untimed warm-up batch after every load
  and every change of implementation or policy (`analysis/commit_diag.time_configs`). The CSV
  has one row per (pass, config, batch), with the peak allocated CUDA memory of that batch
  (`peak_mem_gib`, empty on CPU); `<CSV stem>-pass<P>-config<I>.jsonl` (I: the config's 0-based
  position) one line per item: pass, config id, output ids (prompt included), prompt length,
  stop reason, NFE by role, tokens processed and the batch forward counters, so speed, tokens
  per forward, NFE, accuracy and output identity can be read later without the GPU. After every
  batch the result is checked (finished_rows and batch size as requested, the output starts
  with the plan's prompt ids); a mismatch stops the run. At the start the previous
  `<CSV stem>-manifest.json` and the exact `<CSV stem>-pass<N>-config<I>.jsonl` names are
  deleted (after the refusals above, so a refused run keeps them) and a provisional manifest
  with `"complete": false` is written; the batches' rows are written as they finish and the
  manifest is rewritten at the end with `"complete": true` (a missing file or `false` means a
  crashed run). The manifest's `provenance` holds the GPU, driver, CUDA, torch, transformers
  and peft versions, each key's model id and revision, the adapter's registry entry and loaded
  `adapter_info`; `cells` holds each cell's run config; `spec` holds the spec's path, name and
  sha256 and the scoring dataset's name and sha256 (`dataset_sha256`). `--passes`,
  `--batch-size` and `--limit` are refused
  with `--models`.

Every subcommand writes `<CSV stem>-manifest.json` (git sha and dirty flag, arguments, seed,
versions, time). Code: `dllm_planners.analysis.commit_diag`.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import json
import os
import re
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
    CONFIG_WARMUP_RULE,
    D2B_EPOCH,
    DECODE_ROWS,
    DEFAULT_LORA_IMPL,
    F1,
    FINISHED_ROWS,
    FORCED_LEFTMOST,
    LATER,
    SELECTION_RULE,
    TimingConfig,
    agreement_from_prefixes,
    ar_mode_argmax,
    ar_prefix_len,
    canvas_argmax,
    check_val_sha256,
    commit_stats,
    commits,
    compare_argmax,
    item_records,
    load_samples,
    pard_canvases,
    round_trip,
    time_configs,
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
    spec_path: Path,
    keys: Sequence[str],
    *,
    tokenizer_loader: Callable[[str, Any], Any],
    batch_size: int | None = None,
    limit: int | None = None,
) -> TimingPlan:
    """The cells, the Spanish population and the frozen batches of a timing run, before any
    model load. `tokenizer_loader(key, registry entry)` gives the first key's tokenizer (an
    adapter key's entry carries its base's hf_id and revision, resolved by the registry).
    `batch_size` overrides the cells' batch size (they must then share only their batching);
    `limit` keeps the first N ids, sorted, of the population (after each cell's own spec `limit`,
    which `select_items` applies by tag round-robin; `limit` here is a plain prefix of the sorted
    Spanish ids, so it need not equal the items of a bench run with `limit: N`). The frozen
    batches are computed after both."""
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
    if batch_size is not None and batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {batch_size}")
    sizes = {
        (c.config.batch_size if batch_size is None else batch_size, c.config.batching)
        for c in cells.values()
    }
    if len(sizes) != 1:
        raise ValueError(f"the keys' cells batch differently: {sizes}")
    size, batching = sizes.pop()
    population = ids[first]
    if limit is not None:
        if not 1 <= limit <= len(population):
            raise ValueError(
                f"--limit must be in 1..{len(population)} (the Spanish population), got {limit}"
            )
        population = population[:limit]
    tokenizer = tokenizer_loader(first, get_entry(first))
    prompts = encode_population(spec, cells[first], population, tokenizer)
    batches = batches_for({k: len(v) for k, v in prompts.items()}, size, batching)
    return TimingPlan(spec, cells, population, prompts, batches, size, batching)


def default_timing_load(key: str, cell: Any) -> tuple[Any, Any]:
    """(batch adapter, tokenizer) through the bench's loader (adapter attached). GPU."""
    from dllm_planners.bench.execute import default_loader
    from dllm_planners.models.registry import get_entry

    return default_loader(key, get_entry(key), cell.run_config)


def default_timing_decode(
    adapter: Any,
    key: str,
    cell: Any,
    prompts: Sequence[list[int]],
    batch: Sequence[str],
    *,
    finished_rows: str | None = None,
    decode_rows: str = "all",
) -> Any:
    """The bench's batched call for `cell` (`PROFILES[key].batch_decode`), without step
    records (no per-forward sync inside the timed call). `finished_rows`: None is the bench's
    `BATCHED_FINISHED_ROWS`; `decode_rows` is passed only when not "all" (the Nemotron
    diffusion decoder's option). GPU."""
    import torch

    from dllm_planners.bench.execute import sample_seed
    from dllm_planners.runs import PROFILES, build_planner_for
    from dllm_planners.runs.profiles import BATCHED_FINISHED_ROWS

    cfg = cell.run_config
    extra = {} if cfg.conf_scale is None else {"conf_scale": cfg.conf_scale}
    if decode_rows != "all":
        extra["decode_rows"] = decode_rows
    return PROFILES[key].batch_decode(
        adapter,
        [torch.tensor(p, device=adapter.model.device) for p in prompts],
        cfg.max_new_tokens,
        planner=build_planner_for(cfg),
        finished_rows=BATCHED_FINISHED_ROWS if finished_rows is None else finished_rows,
        record_steps=False,
        seeds=[sample_seed(cell.seed, i) for i in batch],
        **extra,
    )


def _cuda_sync() -> None:
    import torch

    torch.cuda.synchronize()


def _default_tokenizer_loader(key: str, entry: Any) -> Any:
    from dllm_planners.runs.config import default_tokenizer_loader

    return default_tokenizer_loader(key, entry)


def _checked_loader(
    tp: TimingPlan, load: Callable[[str, Any], tuple[Any, Any]], first: str
) -> Callable[[str], Any]:
    """`load(key, cell)`, refused when the loaded tokenizer gives other prompt ids than the
    plan's (encoded with `first`'s tokenizer)."""

    def checked_load(key: str) -> Any:
        handle, tokenizer = load(key, tp.cells[key])
        if encode_population(tp.spec, tp.cells[key], tp.item_ids, tokenizer) != tp.prompts:
            raise ValueError(f"{key}: its tokenizer gives other prompt ids than {first}'s")
        return handle

    return checked_load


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
    checked_load = _checked_loader(tp, load, keys[0])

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
            "spec": {
                "path": str(spec_path),
                "name": tp.spec.name,
                "spec_sha": tp.spec.spec_sha,
                "dataset_name": tp.spec.dataset_name,
                "dataset_sha256": tp.spec.dataset_sha,
            },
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


# ---------------------------------------------------------------- timing: configurations

CONFIG_TIMING_FIELDS = (
    "pass",
    "config_id",
    "model",
    "lora_impl",
    "decode_rows",
    "finished_rows",
    "batch_size",
    "batch_index",
    "n_samples",
    "elapsed_s",
    "batch_sig",
    "peak_mem_gib",
)
CONFIG_OPTIONS = {"lora_impl", "decode_rows", "finished_rows"}


def parse_config(text: str) -> TimingConfig:
    """`--config KEY[,lora_impl=IMPL][,decode_rows=all|active][,finished_rows=keep|drop]`.
    Defaults: peft-fp32, all, the bench's `BATCHED_FINISHED_ROWS`. Checks the syntax and the
    values only; `check_configs` checks them against the registry and the profiles."""
    from dllm_planners.models.nemotron_lora import LORA_IMPLS
    from dllm_planners.runs.profiles import BATCHED_FINISHED_ROWS

    key, *parts = [p.strip() for p in text.split(",")]
    if not key or "=" in key:
        raise argparse.ArgumentTypeError(f"--config {text!r}: it must start with a model key")
    options: dict[str, str] = {}
    for part in parts:
        name, sep, value = part.partition("=")
        if not sep or name not in CONFIG_OPTIONS:
            raise argparse.ArgumentTypeError(
                f"--config {text!r}: {part!r} is not one of {sorted(CONFIG_OPTIONS)}=VALUE"
            )
        if name in options:
            raise argparse.ArgumentTypeError(f"--config {text!r}: {name} given twice")
        options[name] = value
    allowed = {"lora_impl": LORA_IMPLS, "decode_rows": DECODE_ROWS, "finished_rows": FINISHED_ROWS}
    for name, value in options.items():
        if value not in allowed[name]:
            raise argparse.ArgumentTypeError(
                f"--config {text!r}: {name}={value!r} is not one of {allowed[name]}"
            )
    return TimingConfig(
        model=key,
        lora_impl=options.get("lora_impl", DEFAULT_LORA_IMPL),
        decode_rows=options.get("decode_rows", "all"),
        finished_rows=options.get("finished_rows", BATCHED_FINISHED_ROWS),
    )


def check_configs(configs: Sequence[TimingConfig]) -> None:
    """Refuse, before any GPU work: no config; a config listed twice; a non-default lora_impl on
    a key without an adapter (`adapter_of`); `decode_rows=active` on a key whose profile is not
    the Nemotron diffusion one; a key without a batched decoder."""
    from dllm_planners.models.registry import get_entry
    from dllm_planners.runs import PROFILES
    from dllm_planners.runs.profiles import NEMOTRON_PROFILE

    if not configs:
        raise ValueError("timing needs at least one --config")
    ids = [c.config_id for c in configs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"a --config is listed twice: {ids}")
    for c in configs:
        profile = PROFILES.get(c.model)
        if profile is None or profile.batch_decode is None:
            raise ValueError(f"{c.config_id}: {c.model} has no batched decoder to time")
        if c.lora_impl != DEFAULT_LORA_IMPL and "adapter_of" not in get_entry(c.model):
            raise ValueError(
                f"{c.config_id}: lora_impl={c.lora_impl} needs an adapter key, and {c.model} "
                "has no adapter"
            )
        if c.decode_rows != "all" and profile is not NEMOTRON_PROFILE:
            raise ValueError(
                f"{c.config_id}: decode_rows={c.decode_rows} applies to the Nemotron diffusion "
                "decoder only"
            )


def _default_set_impl(adapter: Any, impl: str) -> None:
    from dllm_planners.models.nemotron_lora import set_lora_impl

    set_lora_impl(adapter.model, impl)


def _default_read_impl(adapter: Any) -> str:
    from dllm_planners.models.nemotron_lora import lora_impl

    return lora_impl(adapter.model)


def _default_adapter_info(adapter: Any) -> dict[str, Any] | None:
    """`nemotron_lora.adapter_info` of the loaded model (None: no adapter, or not a model)."""
    from dllm_planners.models.nemotron_lora import adapter_info

    model = getattr(adapter, "model", None)
    return None if model is None else adapter_info(model)


def _reset_peak() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _read_peak() -> float | None:
    """Peak allocated CUDA memory since the last reset, GiB; None without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 1024**3, 3)


def _provenance(keys: Sequence[str]) -> dict[str, Any]:
    """Hardware (GPU, driver), versions (python, torch, transformers, CUDA, peft, harness) and
    each key's registry identity (model id, revision SHA, adapter entry), for the manifest."""
    from importlib import metadata

    from dllm_planners.models.registry import get_entry
    from dllm_planners.trace.manifest import hardware_info, version_info

    try:
        peft_version = metadata.version("peft")
    except metadata.PackageNotFoundError:
        peft_version = None
    models = {}
    for key in keys:
        entry = get_entry(key)
        models[key] = {
            "hf_id": entry.get("hf_id"),
            "revision": entry.get("revision"),
            "adapter_of": entry.get("adapter_of"),
            "adapter": entry.get("adapter"),
        }
    return {
        "hardware": hardware_info(),
        "versions": {**version_info(), "peft": peft_version},
        "models": models,
    }


CELL_COMPARE_SKIP = ("model", "batch_size")  # the model is what differs; batch size: own check


def cell_settings(cell: Any) -> dict[str, Any]:
    """Everything of a cell that changes decoding except the model: its run config (planner and
    parameters, max_new_tokens, dtype, seed, chat, grouping, batching, conf_scale, ...), the rate
    kind and the eos-suppress setting. `batch_size` is left out: `timing_plan` already refuses
    cells that batch differently unless `--batch-size` overrides it for all of them."""
    settings = dataclasses.asdict(cell.run_config)
    for name in CELL_COMPARE_SKIP:
        settings.pop(name)
    settings["rate_kind"] = cell.rate_kind
    settings["eos_suppress"] = cell.eos_suppress
    return settings


def check_cells_comparable(cells: dict[str, Any]) -> None:
    """Refuse (before any GPU work) keys whose cells differ in any decoding setting other than
    the model, listing each difference: their times would compare different decodes."""
    settings = {key: cell_settings(cell) for key, cell in cells.items()}
    differences = []
    for name in next(iter(settings.values()), {}):
        values = {key: s[name] for key, s in settings.items()}
        if len({repr(v) for v in values.values()}) > 1:
            differences.append(f"{name}: " + ", ".join(f"{k}={v!r}" for k, v in values.items()))
    if differences:
        raise ValueError(
            "the keys' cells differ in decoding settings other than the model, so their times "
            "would not compare like with like: " + "; ".join(differences)
        )


def check_result(
    row: Any, batch: Sequence[str], result: Any, prompts: dict[str, list[int]]
) -> None:
    """Read back what the decoder reports, after one timed batch: the finished_rows policy and
    the batch size it ran, one row per item, and each row's output starting with the plan's
    prompt ids. A mismatch raises ValueError (the run stops: the timing is not of what was
    asked)."""
    where = f"{row.config_id}, batch {row.batch_index}"
    if result.finished_rows != row.finished_rows:
        raise ValueError(
            f"{where}: the decoder ran finished_rows={result.finished_rows!r}, "
            f"asked {row.finished_rows!r}"
        )
    if result.batch_size != len(batch):
        raise ValueError(f"{where}: the decoder ran {result.batch_size} rows, asked {len(batch)}")
    if len(result.rows) != len(batch):
        raise ValueError(f"{where}: {len(batch)} items but {len(result.rows)} result rows")
    for item_id, out in zip(batch, result.rows, strict=True):
        want = prompts[item_id]
        got = [int(t) for t in out.output_ids[: len(want)]]
        if int(out.prompt_len) != len(want) or got != want:
            raise ValueError(f"{where}: item {item_id}: the output does not start with its prompt")


def config_outputs(out: Path, configs: Sequence[TimingConfig], passes: int) -> dict:
    """(pass, config_id) -> the JSONL of its per-item outputs, next to the CSV:
    `<stem>-pass<P>-config<I>.jsonl` (P 1-based, I the config's 0-based position in the list)."""
    return {
        (p, c.config_id): _sibling(out, f"pass{p}-config{i}.jsonl")
        for p in range(1, passes + 1)
        for i, c in enumerate(configs)
    }


def _clear_previous_outputs(out: Path, normcase: Callable[[str], str] = os.path.normcase) -> None:
    """Delete the manifest and every per-config JSONL a previous run left next to `out` (also
    those of a run with more configs or passes), so the files of one stem are of one run. Only
    the names the writer produces go: `<stem>-pass<P>-config<I>.jsonl` with P and I canonical
    ASCII decimals (P >= 1 without leading zeros, I >= 0 without leading zeros; `config_outputs`
    numbering) and `<stem>-manifest.json`; a neighbour such as `<stem>-pass1-config0-backup.jsonl`
    or `<stem>-pass01-config0.jsonl` stays. Names are compared through `normcase` (case-folded on
    Windows, where `Timing.csv` and `timing.csv` are the same stem)."""
    _sibling(out, "manifest.json").unlink(missing_ok=True)
    generated = re.compile(
        rf"{re.escape(normcase(out.stem))}-pass[1-9][0-9]*-config(?:0|[1-9][0-9]*)\.jsonl"
    )
    for path in out.parent.iterdir():
        if generated.fullmatch(normcase(path.name)) and path.is_file():
            path.unlink()


def run_timing_configs(
    spec_path: Path,
    configs: Sequence[TimingConfig],
    out: Path,
    *,
    passes: int = 1,
    batch_size: int | None = None,
    limit: int | None = None,
    load: Callable[[str, Any], tuple[Any, Any]] = default_timing_load,
    decode: Callable[..., Any] = default_timing_decode,
    set_impl: Callable[[Any, str], None] = _default_set_impl,
    read_impl: Callable[[Any], str] = _default_read_impl,
    adapter_info_of: Callable[[Any], dict[str, Any] | None] = _default_adapter_info,
    sync: Callable[[], None] = _cuda_sync,
    clock: Callable[[], float] = time.perf_counter,
    reset_peak: Callable[[], None] = _reset_peak,
    read_peak: Callable[[], float | None] = _read_peak,
    tokenizer_loader: Callable[[str, Any], Any] = _default_tokenizer_loader,
    require_cuda: Callable[[], None] = _require_cuda,
    release: Callable[[], None] = _release,
) -> list[Any]:
    """`check_configs`, `timing_plan` and `check_cells_comparable` (all before any GPU work), then
    `time_configs` over the frozen batches. Writes, as it goes, one CSV row per (pass, config,
    batch) at `out` and one JSONL per (pass, config) with one line per item (`item_records`
    plus `pass` and `config_id`); the manifest is written provisionally (`"complete": false`)
    before the first load and rewritten at the end (`"complete": true`). The manifest and JSONLs
    of a previous run of the same stem are deleted first (not on a refusal). `decode` is called
    as `decode(handle, key, cell, prompt ids, item ids, finished_rows=..., decode_rows=...)`;
    `set_impl(handle, impl)` / `read_impl(handle)` switch and read back the LoRA implementation;
    `adapter_info_of(handle)` the loaded adapter's identity. The defaults are the bench's loader
    and batched call, on CUDA."""
    from dllm_planners.models.registry import get_entry

    check_configs(configs)
    order = round_trip(configs, passes)
    keys = list(dict.fromkeys(c.model for c in configs))
    tp = timing_plan(
        spec_path, keys, tokenizer_loader=tokenizer_loader, batch_size=batch_size, limit=limit
    )
    check_cells_comparable(tp.cells)
    require_cuda()
    if passes > 1 and passes % 2:
        print(
            f"warning: --passes {passes} is odd: the round trip (given order, then reversed) "
            "ends on the given order, so order effects are not balanced across configs; use an "
            "even number of passes",
            file=sys.stderr,
        )
    base_load = _checked_loader(tp, load, keys[0])
    adapters: dict[str, Any] = {}

    def checked_load(key: str) -> Any:
        handle = base_load(key)
        if "adapter_of" in get_entry(key):
            adapters[key] = adapter_info_of(handle)
        return handle

    files = config_outputs(out, configs, passes)
    provenance = _provenance(keys)

    def run_batch(handle: Any, cfg: TimingConfig, batch: Sequence[str]) -> Any:
        return decode(
            handle,
            cfg.model,
            tp.cells[cfg.model],
            [tp.prompts[i] for i in batch],
            list(batch),
            finished_rows=cfg.finished_rows,
            decode_rows=cfg.decode_rows,
        )

    def manifest_body(complete: bool, rows: Sequence[Any] = ()) -> dict[str, Any]:
        read_back = {
            p: {r.config_id: r.lora_impl for r in rows if r.pass_index == p}
            for p in range(1, passes + 1)
        }
        peaks = {
            p: {
                c.config_id: max(
                    (
                        r.peak_mem_gib
                        for r in rows
                        if r.pass_index == p
                        and r.config_id == c.config_id
                        and r.peak_mem_gib is not None
                    ),
                    default=None,
                )
                for c in configs
            }
            for p in range(1, passes + 1)
        }
        return {
            "complete": complete,
            "spec": {
                "path": str(spec_path),
                "name": tp.spec.name,
                "spec_sha": tp.spec.spec_sha,
                "dataset_name": tp.spec.dataset_name,
                "dataset_sha256": tp.spec.dataset_sha,
            },
            "configs": [
                {
                    "index": i,
                    "config_id": c.config_id,
                    "model": c.model,
                    "lora_impl": c.lora_impl,
                    "decode_rows": c.decode_rows,
                    "finished_rows": c.finished_rows,
                    "outputs": {p: files[(p, c.config_id)].name for p in range(1, passes + 1)},
                }
                for i, c in enumerate(configs)
            ],
            "cells": {
                k: {
                    "cell_id": cell.cell_id,
                    "rate_kind": cell.rate_kind,
                    "eos_suppress": cell.eos_suppress,
                    "run_config": dataclasses.asdict(cell.run_config),
                }
                for k, cell in tp.cells.items()
            },
            "provenance": {**provenance, "adapter_info": dict(adapters)},
            "lora_impl_read_back": read_back,
            "peak_mem_gib": peaks,
            "peak_mem_rule": "max over the batches of a (pass, config) of the peak allocated "
            "CUDA memory of each batch (reset before it); null without CUDA",
            "passes": passes,
            "order": [[c.config_id for c in pass_configs] for pass_configs in order],
            "order_rule": "odd passes in the given order, even passes reversed",
            "cell_ids": {k: c.cell_id for k, c in tp.cells.items()},
            "lang": SPANISH,
            "batch_size": tp.batch_size,
            "batch_size_override": batch_size,
            "limit": limit,
            "n_items": len(tp.item_ids),
            "batching": tp.batching,
            "batches": tp.batches,
            "record_steps": False,
            "warmup": CONFIG_WARMUP_RULE,
        }

    out.parent.mkdir(parents=True, exist_ok=True)
    _clear_previous_outputs(out)
    _write_manifest(out, "timing", manifest_body(False))
    opened: set[tuple[int, str]] = set()
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CONFIG_TIMING_FIELDS))
        writer.writeheader()

        def on_batch(row: Any, batch: Sequence[str], result: Any) -> None:
            check_result(row, batch, result, tp.prompts)
            line = {k: v for k, v in row.__dict__.items() if k != "pass_index"}
            writer.writerow({"pass": row.pass_index, "batch_size": tp.batch_size, **line})
            fh.flush()
            tags = {"pass": row.pass_index, "config_id": row.config_id}
            records = item_records(row.batch_index, batch, result)
            key = (row.pass_index, row.config_id)
            # the first batch of a (pass, config) truncates its file, so a stale one never
            # receives appended duplicates
            mode = "a" if key in opened else "w"
            opened.add(key)
            with files[key].open(mode, encoding="utf-8") as jf:
                jf.writelines(json.dumps({**tags, **r}) + "\n" for r in records)

        rows = time_configs(
            configs,
            tp.batches,
            passes=passes,
            load=checked_load,
            decode=run_batch,
            set_impl=set_impl,
            read_impl=read_impl,
            sync=sync,
            clock=clock,
            release=release,
            on_batch=on_batch,
            reset_peak=reset_peak,
            read_peak=read_peak,
        )
    _write_manifest(out, "timing", manifest_body(True, rows))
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
    which = t.add_mutually_exclusive_group(required=True)
    which.add_argument("--models", nargs="+", help="model keys, bench defaults (one pass)")
    which.add_argument(
        "--config",
        action="append",
        type=parse_config,
        dest="configs",
        metavar="KEY[,lora_impl=IMPL][,decode_rows=all|active][,finished_rows=keep|drop]",
        help="one timed configuration (repeatable)",
    )
    t.add_argument("--out", required=True, type=Path)
    t.add_argument("--passes", type=int, default=None, help="--config only (default 1)")
    t.add_argument("--batch-size", type=int, default=None, help="--config only")
    t.add_argument("--limit", type=int, default=None, help="--config only")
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
    elif args.models is not None:
        extra = [
            f"--{n.replace('_', '-')}"
            for n in ("passes", "batch_size", "limit")
            if getattr(args, n) is not None
        ]
        if extra:
            raise SystemExit(f"{', '.join(extra)}: --config only (--config KEY is the default)")
        run_timing(args.spec, args.models, args.out)
        print(f"timing -> {args.out}")
    else:
        run_timing_configs(
            args.spec,
            args.configs,
            args.out,
            passes=1 if args.passes is None else args.passes,
            batch_size=args.batch_size,
            limit=args.limit,
        )
        print(f"timing -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
