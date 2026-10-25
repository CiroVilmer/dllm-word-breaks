"""Run a spec: one model load per group of cells, resumable per sample.

Order: `plan` first (any problem aborts before a model loads); then, per group of cells that load
the model the same way (model, dtype, loader kwargs), load once, encode every dataset item, check
each prompt against the model's context (aborting before the first decode), decode the missing
samples cell by cell, and free the model.

Seeding: the seed of a sample is derived from the cell seed and the item id,
`int.from_bytes(sha256(f"{cell_seed}:{item_id}")[:4], "big")` (not Python's salted `hash`), and
`random`, `torch` (and CUDA, if present) are seeded with it right before the decode. So a sample's
output does not depend on item order, on resuming, or on what ran before it. The trace schema has
no per-sample seed field: `manifest.sampling.seed` holds the cell seed and the per-sample seed is
recomputed from it with `sample_seed`.

`limit` (per session) decodes only the first N items of each cell; it does not change the cell,
so a later run without it continues. `max_hours` stops after the sample in progress once the
session has run that long. Either way no partial sample is left behind.
"""

from __future__ import annotations

import gc
import hashlib
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from dllm_planners.bench.plan import DEFAULT_RUNS_DIR, Plan, PlannedCell, done_ids, plan
from dllm_planners.bench.spec import ExperimentSpec
from dllm_planners.models.registry import get_entry
from dllm_planners.runner import RunWriter, decode_one
from dllm_planners.runs import (
    PROFILES,
    RunConfig,
    build_planner_for,
    build_windows_for,
    encode_prompt,
    make_manifest,
    resolve_dtype,
)

Loader = Callable[[str, dict[str, Any], RunConfig], tuple[Any, Any]]
"""(model key, registry entry, run config) -> (adapter, tokenizer)."""


class BenchError(RuntimeError):
    """The spec cannot run: plan problems or prompts that do not fit. Raised before decoding."""


@dataclass(frozen=True)
class RunReport:
    decoded: int
    loads: int
    stopped_by: str  # "done" or "max_hours"


def default_loader(model_key: str, entry: dict[str, Any], cfg: RunConfig) -> tuple[Any, Any]:
    profile = PROFILES[model_key]
    return profile.loader(entry, resolve_dtype(cfg.dtype), **profile.loader_kwargs(cfg))


def sample_seed(cell_seed: int, item_id: str) -> int:
    digest = hashlib.sha256(f"{cell_seed}:{item_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def seed_everything(seed: int) -> None:
    random.seed(seed)  # numpy is not a direct dependency
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _release_memory() -> None:
    """Collect after the caller dropped its model references, and return cached CUDA blocks."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _groups(cells: list[PlannedCell]) -> list[list[PlannedCell]]:
    groups: dict[str, list[PlannedCell]] = {}
    for cell in cells:
        groups.setdefault(cell.group_key, []).append(cell)
    return list(groups.values())


def _todo(cell: PlannedCell, limit: int | None) -> tuple:
    return cell.items[:limit] if limit is not None else cell.items


def _encode_all(spec: ExperimentSpec, cell: PlannedCell, adapter, tokenizer) -> dict:
    profile = PROFILES[cell.model]
    device = adapter.model.device
    return {
        item.id: encode_prompt(tokenizer, item.text, item.chat, device, profile.chat_kwargs)
        for item in spec.items
    }


def _context_problems(cells: list[PlannedCell], ids: dict, limit: int | None) -> list[str]:
    problems = []
    for cell in cells:
        check = PROFILES[cell.model].check_context
        if check is None:
            continue
        for item in _todo(cell, limit):
            problem = check(int(ids[item.id].numel()), cell.cell.config.max_new_tokens)
            if problem:
                problems.append(f"{cell.run_id} item {item.id}: {problem}")
    return problems


def _manifest(spec: ExperimentSpec, cell: PlannedCell, entry, adapter, tokenizer, ids: dict):
    cfg = cell.cell.run_config
    profile = PROFILES[cell.model]
    prompt_ids = [ids[item.id].tolist() for item in spec.items]
    manifest = make_manifest(
        cfg,
        profile,
        entry,
        adapter,
        tokenizer,
        build_planner_for(cfg),
        ids[spec.items[0].id],
        dataset={
            "name": spec.dataset_name,
            "split": None,
            "n": len(spec.items),
            "prompt_ids": prompt_ids,
            "sha256": spec.dataset_sha,
        },
        experiment={"name": spec.name, "cell_id": cell.cell.cell_id, "spec_sha": spec.spec_sha},
    )
    return {**manifest, "run_id": cell.run_id}


def run(
    spec: ExperimentSpec,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    only_model: str | None = None,
    max_hours: float | None = None,
    limit: int | None = None,
    loader: Loader | None = None,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = lambda _msg: None,
) -> RunReport:
    runs_dir = Path(runs_dir)
    loader = loader or default_loader
    p: Plan = plan(spec, runs_dir=runs_dir)
    if p.problems:
        raise BenchError("the spec has problems:\n" + "\n".join(p.problems))
    cells = p.cells
    if only_model is not None:
        cells = [c for c in cells if c.model == only_model]
        if not cells:
            raise BenchError(f"no cell of {spec.name} uses model {only_model!r}")
    start = clock()
    decoded = loads = 0
    for group in _groups(cells):
        todo_ids = {
            cell.run_id: {i.id for i in _todo(cell, limit)} - done_ids(cell.run_dir)
            for cell in group
        }
        if not any(todo_ids.values()):
            continue
        first = group[0]
        entry = get_entry(first.model)
        log(f"loading {first.model} for {len(group)} cell(s)")
        adapter, tokenizer = loader(first.model, entry, first.cell.run_config)
        loads += 1
        try:
            ids = _encode_all(spec, first, adapter, tokenizer)
            problems = _context_problems(group, ids, limit)
            if problems:
                raise BenchError("prompts do not fit the context:\n" + "\n".join(problems))
            for cell in group:
                if not todo_ids[cell.run_id]:
                    continue
                writer = RunWriter.open(
                    cell.run_dir, _manifest(spec, cell, entry, adapter, tokenizer, ids)
                )
                n, out_of_time = _run_cell(
                    cell, writer, adapter, tokenizer, ids, limit, start, max_hours, clock, log
                )
                decoded += n
                if out_of_time:
                    return RunReport(decoded=decoded, loads=loads, stopped_by="max_hours")
        finally:
            del adapter, tokenizer
            ids = None
            _release_memory()
    return RunReport(decoded=decoded, loads=loads, stopped_by="done")


def _run_cell(cell, writer, adapter, tokenizer, ids, limit, start, max_hours, clock, log):
    cfg = cell.cell.run_config
    profile = PROFILES[cell.model]
    n = 0
    for item in _todo(cell, limit):
        if writer.has_sample(item.id):
            continue
        seed_everything(sample_seed(cell.cell.seed, item.id))
        # Fresh planner, windows and stop per sample: no state carries over between decodes.
        result, sample = decode_one(
            adapter=adapter,
            tokenizer=tokenizer,
            planner=build_planner_for(cfg),
            windows=build_windows_for(cfg),
            stop=profile.make_stop(adapter),
            prompt_ids=ids[item.id],
            prompt_text=item.text,
            max_new_tokens=cfg.max_new_tokens,
            sample_id=item.id,
        )
        writer.write_sample(item.id, result.steps, sample)
        n += 1
        log(f"{cell.run_id} {item.id}: {result.n_generated} tokens, {result.wall_s:.1f} s")
        if max_hours is not None and clock() - start >= max_hours * 3600:
            log(f"stopping: --max-hours {max_hours} reached")
            return n, True
    return n, False
