"""Run a spec: one model load per group of cells, resumable per sample.

Order: `plan` first (any problem aborts before a model loads); then the prompts still to decode
are checked against their model's context with the tokenizer alone (`plan.prompt_problems`, no
weights), again before any model loads; then, per group of cells that load the model the same way
(model, dtype, loader kwargs), load once, encode every dataset item, decode the missing samples
cell by cell, and free the model.

Seeding: the seed of a sample is derived from the cell seed and the item id,
`int.from_bytes(sha256(f"{cell_seed}:{item_id}")[:4], "big")` (not Python's salted `hash`), and
`random`, `torch` (and CUDA, if present) are seeded with it right before the decode. So the RNG
state a sample starts from does not depend on item order, on resuming, or on what ran before it
[measured: RNG state only, with the fake adapter on CPU, `test_seed_per_item_order_independent`].
That the OUTPUT is then identical on a real model on GPU is a hypothesis: GPU kernel numerics
(non-deterministic reductions, autotuned kernels, allocator state) are not controlled here.
`manifest.sampling.seed` holds the cell seed; each sample's own seed is written to its
result.json (`seed`) and can also be recomputed from the cell seed with `sample_seed`.

Finalize: with `results_root`, `run` ends (also after a `--max-hours` stop) by scoring and
aggregating the experiment (`finalize`: `score_experiment`, then `analysis.aggregate.aggregate`,
which writes summary.csv, paired.csv and report.json). Any error there is printed to stderr and
never raised, so the outcome of `run` is the decode's.

`limit` (per session) decodes only N items of each cell, a tag-stratified subset
(`spec.select_items`, the same rule as a cell's `limit`); it does not change the cell, so a later
run without it continues. `max_hours` stops after the sample in progress once the
session has run that long. Either way no partial sample is left behind.
"""

from __future__ import annotations

import gc
import hashlib
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from dllm_planners.bench.plan import (
    DEFAULT_RUNS_DIR,
    Plan,
    PlannedCell,
    TokenizerLoader,
    done_ids,
    plan,
    prompt_problems,
)
from dllm_planners.bench.spec import ExperimentSpec, select_items
from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT
from dllm_planners.metrics.broken_words import score_experiment, spec_cells
from dllm_planners.models.registry import get_entry
from dllm_planners.runner import ProvenanceChanged, RunWriter, decode_one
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
    return select_items(cell.items, limit)


def _encode_all(spec: ExperimentSpec, cell: PlannedCell, adapter, tokenizer) -> dict:
    profile = PROFILES[cell.model]
    device = adapter.model.device
    return {
        item.id: encode_prompt(tokenizer, item.text, item.chat, device, profile.chat_kwargs)
        for item in spec.items
    }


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


def finalize(
    spec: ExperimentSpec,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    log: Callable[[str], None] = print,
) -> Path | None:
    """Score every cell, then aggregate (summary.csv, paired.csv, report.json). Returns the
    report path, or None when it did not finish: the reason goes to stderr, never up to the
    caller (a decode that finished must not look failed because of its scoring).

    Rule (also the `report` CLI's): a run directory that belongs to another cell (mismatched) is
    not scored and REFUSES the aggregate; runs that do not exist yet are only logged (their cells
    show `done: 0` in the report). Whenever it does not finish, the previous report.json is
    deleted, so an old report never looks current; summary.csv and paired.csv are left as they
    were."""
    from dllm_planners.analysis.aggregate import aggregate

    stale = Path(results_root) / spec.name / "report.json"

    def fail(reason: str) -> None:
        removed = stale.is_file()
        stale.unlink(missing_ok=True)
        note = f"; removed the previous {stale}" if removed else ""
        print(f"finalize failed: {reason}{note}", file=sys.stderr)

    try:
        scored = score_experiment(spec, runs_dir=runs_dir, results_root=results_root)
        log(f"scored {len(scored.scored)} run(s), {scored.n_samples} sample(s)")
        for run_id in scored.missing:
            log(f"  no run directory yet: {run_id}")
        for run_id in scored.mismatched:
            log(f"  NOT scored, belongs to another cell: {run_id}")
        if scored.mismatched:
            fail(f"{len(scored.mismatched)} run directory(ies) belong to another cell")
            return None
        aggregate(
            spec.name,
            results_root=results_root,
            cells=spec_cells(spec),
            log=log,
            spec=spec,
            runs_dir=runs_dir,
        )
    except Exception as err:  # noqa: BLE001 - see the docstring
        fail(f"({type(err).__name__}) {err}")
        return None
    path = stale
    log(f"wrote {path}")
    return path


def run(
    spec: ExperimentSpec,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    only_model: str | None = None,
    max_hours: float | None = None,
    limit: int | None = None,
    allow_provenance_change: bool = False,
    loader: Loader | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = lambda _msg: None,
    results_root: Path | None = None,
) -> RunReport:
    """Decode the missing samples. With `results_root`, finalize afterwards (see the module doc);
    without it nothing is scored or written outside `runs_dir`."""
    report = _run(
        spec,
        runs_dir=Path(runs_dir),
        only_model=only_model,
        max_hours=max_hours,
        limit=limit,
        allow_provenance_change=allow_provenance_change,
        loader=loader,
        tokenizer_loader=tokenizer_loader,
        clock=clock,
        log=log,
    )
    if results_root is not None:
        finalize(spec, runs_dir=Path(runs_dir), results_root=Path(results_root), log=log)
    return report


def _run(
    spec: ExperimentSpec,
    *,
    runs_dir: Path,
    only_model: str | None,
    max_hours: float | None,
    limit: int | None,
    allow_provenance_change: bool,
    loader: Loader | None,
    tokenizer_loader: TokenizerLoader | None,
    clock: Callable[[], float],
    log: Callable[[str], None],
) -> RunReport:
    loader = loader or default_loader
    p: Plan = plan(spec, runs_dir=runs_dir)
    if p.problems:
        raise BenchError("the spec has problems:\n" + "\n".join(p.problems))
    cells = p.cells
    if only_model is not None:
        cells = [c for c in cells if c.model == only_model]
        if not cells:
            raise BenchError(f"no cell of {spec.name} uses model {only_model!r}")
    todo = {c.run_id: {i.id for i in _todo(c, limit)} - done_ids(c.run_dir) for c in cells}
    problems = prompt_problems(spec, [c.cell for c in cells], tokenizer_loader, item_ids=todo)
    if problems:
        raise BenchError("prompts do not fit the context:\n" + "\n".join(problems))
    start = clock()
    decoded = loads = 0
    for group in _groups(cells):
        todo_ids = {cell.run_id: todo[cell.run_id] for cell in group}
        if not any(todo_ids.values()):
            continue
        first = group[0]
        entry = get_entry(first.model)
        log(f"loading {first.model} for {len(group)} cell(s)")
        adapter, tokenizer = loader(first.model, entry, first.cell.run_config)
        loads += 1
        try:
            ids = _encode_all(spec, first, adapter, tokenizer)
            for cell in group:
                if not todo_ids[cell.run_id]:
                    continue
                try:
                    writer = RunWriter.open(
                        cell.run_dir,
                        _manifest(spec, cell, entry, adapter, tokenizer, ids),
                        allow_provenance_change=allow_provenance_change,
                    )
                except ProvenanceChanged as err:
                    raise BenchError(str(err)) from err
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
        seed = sample_seed(cell.cell.seed, item.id)
        seed_everything(seed)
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
        writer.write_sample(item.id, result.steps, {**sample, "seed": seed})
        n += 1
        log(f"{cell.run_id} {item.id}: {result.n_generated} tokens, {result.wall_s:.1f} s")
        if max_hours is not None and clock() - start >= max_hours * 3600:
            log(f"stopping: --max-hours {max_hours} reached")
            return n, True
    return n, False
