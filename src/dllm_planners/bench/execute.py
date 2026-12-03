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
result.json (`seed`) and can also be recomputed from the cell seed with `sample_seed`. The same
seed also goes to the decoder (`decode(seed=)`, `decode_batch(seeds=)` with one per row), for
every cell: planners that draw random numbers (`random-paced`) derive their generator from it, so
their generator seed does not depend on the batch or the session (under the sub-block cache the
view itself can still depend on the batch, check d); the others ignore it.

Finalize: with `results_root`, `run` ends (also after a `--max-hours` stop) by scoring and
aggregating the experiment (`finalize`: `score_experiment`, then `analysis.aggregate.aggregate`,
which writes summary.csv, paired.csv and report.json). Any error there is printed to stderr and
never raised, so the outcome of `run` is the decode's. A finalize that fails or refuses never
deletes report.json: it writes results/<exp>/finalize_failed.json (the API reports that as
stale), and a successful one removes that file. It also refuses to overwrite committed results
with fewer scored cells or samples than the existing report.json (a clone without runs/, or with
only some of them) unless `allow_shrink` (`--allow-shrink`).

`only_cells` (`--only-cell CELL_ID`, repeatable; the ids `bench.py plan` prints) runs only those
cells of the frozen spec, in the spec's order, whole cells only; an unknown id is refused before
any model load. It composes with `only_model` (both must match) and changes no cell id or run id.

`limit` (per session) decodes only N items of each cell, a tag-stratified subset
(`spec.select_items`, the same rule as a cell's `limit`); it does not change the cell, so a later
run without it continues. `max_hours` stops after the sample in progress once the
session has run that long. Either way no partial sample is left behind.

Engine `hf-generate` (AR cells; models/ar_generate.py): the cell's items are cut into its
canonical batches (`speed.batching.canonical_batches`, recorded in `manifest.regime.engine.
batches`; a resume with other batches is refused). A batch with any missing sample is generated
whole, with the same composition; only the missing rows are written, and a regenerated row that
differs from the stored sample is appended to `regen_mismatch.jsonl` in the run directory (never
overwritten). At batch size 1 a raised cell `limit` resumes (recorded single-item batches that
are all in the new list; the manifest's list is replaced); any other batch change is refused,
by `run` before any model load (`plan.batch_problems`). With batch size > 1 a session `limit` N
runs the first ceil(N / B) batches, the longest prompts (mostly Spanish), so it is not a
stratified pilot; `max_hours` is checked between batches. A CUDA out-of-memory error ends
that cell only: it is recorded in `oom.json` in the run directory (a result, like the speed
ladder's OOM batch), the run goes on with the other cells, and later sessions skip the cell until
that file is removed.
Engine `batched` (`_run_batched_cell`; Fast-dLLM v2 cells first): the same batch rules (canonical
batches, whole-batch resume, `regen_mismatch.jsonl`, session `limit` by batches, `max_hours`
between batches, `oom.json`), with `decoding.batch_loop.decode_batch(selection="planner",
finished_rows="keep", record_steps=True)` on the batch adapter (`load_fast_dllm_v2_batch`, sub-block
cache on, sub-block 8) in place of HF `generate`. A fresh planner (`build_planner_for`: threshold
or top-k) per batch. Every row's result.json is built before any is written, so a crash inside a
batch leaves none of its rows on disk. A short last batch runs at its real size (never padded with
duplicated items); each sample's `totals.batch` records that size and its `wall_s` is the batch
wall clock over it.
Engine `batched` on the Nemotron keys (both): the same rules, with the profile's `batch_decode`
(`NemotronBatchAdapter.decode`, i.e. `decode_batch_nemotron` in the adapter's mode: diffusion or
AR) in place of `decode_batch`, called with the same planner, `finished_rows="keep"`,
`record_steps=True` and per-row seeds, plus the cell's `conf_scale` when it has one (D2: passed
per call, so cells with different scales share one model load); it returns the same per-row result
type. The batch loader
gets the profile's `batch_loader_kwargs` (Fast-dLLM v2: the sub-block cache; Nemotron AR: the
pair). A cell with `batching: length-bucketed` cuts its items with
`speed.batching.length_bucketed_batches` instead of `canonical_batches` (recorded the same way).
Derived cells (`derive_from`) load no model: see `bench/derive.py`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from dllm_planners.bench.derive import (
    derive_sample,
    derived_manifest,
    fresh_provenance,
    is_derived,
    source_of,
)
from dllm_planners.bench.plan import (
    DEFAULT_RUNS_DIR,
    Plan,
    PlannedCell,
    TokenizerLoader,
    batch_problems,
    batches_problem,
    done_ids,
    plan,
    prompt_problems,
    resolve_tokenizer_loader,
)
from dllm_planners.bench.spec import ExperimentSpec, expand, select_items
from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT
from dllm_planners.metrics.broken_words import score_experiment, spec_cells
from dllm_planners.models.ar import ar_pair
from dllm_planners.models.ar_generate import generate_batch
from dllm_planners.models.nemotron_lora import AdapterError, adapter_info, verify_adapter_entry
from dllm_planners.models.registry import get_entry
from dllm_planners.runner import ProvenanceChanged, RunWriter, decode_one, replay_one
from dllm_planners.runs import (
    PROFILES,
    RunConfig,
    build_planner_for,
    build_windows_for,
    make_manifest,
    prompt_encoder,
    resolve_dtype,
)
from dllm_planners.runs.config import BATCH_ENGINES, ENGINE_BATCHED, ENGINE_HF_GENERATE
from dllm_planners.runs.profiles import BATCHED_FINISHED_ROWS
from dllm_planners.speed.batching import batches_for
from dllm_planners.trace.sample import build_result

Loader = Callable[[str, dict[str, Any], RunConfig], tuple[Any, Any]]
"""(model key, registry entry, run config) -> (adapter, tokenizer)."""


class BenchError(RuntimeError):
    """The spec cannot run: plan problems or prompts that do not fit. Raised before decoding."""


OOM_NAME = "oom.json"
# Messages that mean the GPU ran out of memory when the error is a plain RuntimeError instead of
# torch.cuda.OutOfMemoryError (cuBLAS / cuDNN workspace allocation fails that way). A documented
# heuristic: lower-cased message contains one of these.
OOM_MESSAGE_MARKERS = (
    "cuda out of memory",
    "cuda error: out of memory",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
)


def is_cuda_oom(err: BaseException) -> bool:
    """torch.cuda.OutOfMemoryError, or a RuntimeError whose message names a CUDA allocation
    failure (`OOM_MESSAGE_MARKERS`)."""
    if isinstance(err, torch.cuda.OutOfMemoryError):
        return True
    text = str(err).lower()
    return isinstance(err, RuntimeError) and any(m in text for m in OOM_MESSAGE_MARKERS)


REGEN_MISMATCH_NAME = "regen_mismatch.jsonl"


@dataclass(frozen=True)
class RunReport:
    decoded: int
    loads: int
    stopped_by: str  # "done" or "max_hours"
    oom: tuple[str, ...] = ()  # run ids of hf-generate or batched cells that ran out of memory


def default_loader(model_key: str, entry: dict[str, Any], cfg: RunConfig) -> tuple[Any, Any]:
    profile = PROFILES[model_key]
    if cfg.engine == ENGINE_BATCHED:  # `plan` allows it only on a profile with a batch loader
        kwargs = profile.batch_loader_kwargs(cfg)
        return profile.batch_loader(entry, resolve_dtype(cfg.dtype), **kwargs)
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


def _encode_all(
    spec: ExperimentSpec,
    cell: PlannedCell,
    adapter,
    tokenizer,
    tokenizer_loader: TokenizerLoader | None = None,
) -> dict:
    """Prompt ids of every dataset item for the group of `cell`. `prompt_encoder` picks the route:
    a dLLM encodes with its own tokenizer; an AR cell gets the ids of its paired dLLM (paired
    tokenizer loaded tokenizer-only) or its own template, as its registry pair says."""
    encode = prompt_encoder(
        cell.cell.run_config,
        tokenizer,
        adapter.model.device,
        resolve_tokenizer_loader(tokenizer_loader),
    )
    return {item.id: encode(item.text, item.chat) for item in spec.items}


def _manifest(spec: ExperimentSpec, cell: PlannedCell, entry, adapter, tokenizer, ids: dict):
    manifest = _base_manifest(spec, cell, entry, adapter, tokenizer, ids)
    if cell.cell.config.engine in BATCH_ENGINES:
        engine = {**manifest["regime"]["engine"], "batches": cell_batches(cell, ids)}
        manifest["regime"] = {**manifest["regime"], "engine": engine}
    return manifest


def check_batches(cell: PlannedCell, manifest: dict) -> bool:
    """Refuse to resume an hf-generate or batched run whose recorded batches the cell cannot
    resume with
    (`plan.batches_problem`; `run` checks the same before any model load). Returns True when
    the recorded list must be replaced by the cell's (batch size 1, raised limit)."""
    config = cell.cell.config
    if config.engine not in BATCH_ENGINES or not (cell.run_dir / "manifest.json").is_file():
        return False
    from dllm_planners.trace.io import read_manifest

    regime = read_manifest(cell.run_dir).get("regime") or {}
    recorded = (regime.get("engine") or {}).get("batches")
    new = manifest["regime"]["engine"]["batches"]
    problem = batches_problem(cell.run_id, recorded, new, config.batch_size)
    if problem:
        raise BenchError(problem)
    return recorded != new


def _update_batches(cell: PlannedCell, batches: list) -> None:
    """Record the cell's (grown) canonical batches in the run's manifest (batch size 1 only)."""
    from dllm_planners.trace.io import read_manifest, rewrite_manifest

    manifest = read_manifest(cell.run_dir)
    engine = {**manifest["regime"]["engine"], "batches": batches}
    rewrite_manifest(cell.run_dir, {**manifest, "regime": {**manifest["regime"], "engine": engine}})


def _base_manifest(spec: ExperimentSpec, cell: PlannedCell, entry, adapter, tokenizer, ids: dict):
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


def _mark_failed(marker: Path, reason: str, spec_sha: str) -> None:
    """Best effort: record why the last finalize did not finish. An OSError is printed, never
    raised (the decode's outcome must not depend on bookkeeping)."""
    body = {
        "reason": reason,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "spec_sha": spec_sha,
    }
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError as err:
        print(f"could not write {marker} ({type(err).__name__}: {err})", file=sys.stderr)


def _clear_failed(marker: Path) -> None:
    try:
        marker.unlink(missing_ok=True)
    except OSError as err:
        print(f"could not remove {marker} ({type(err).__name__}: {err})", file=sys.stderr)


def shrink_problems(spec: ExperimentSpec, *, runs_dir: Path, report_path: Path) -> list[str]:
    """Cells for which the runs on this machine hold fewer samples than the existing report.json
    scored (a cell with no run directory counts as 0). A run directory of another cell is not
    compared (`score_experiment` reports it). Empty when there is no readable report.json."""
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        before = {c["cell_id"]: c["n_scored"] for c in data["cells"]}
    except (OSError, ValueError, KeyError, TypeError):
        return []
    problems = []
    for cell in expand(spec):
        scored = before.get(cell.cell_id)
        if isinstance(scored, bool) or not isinstance(scored, int) or scored <= 0:
            continue
        run_dir = Path(runs_dir) / cell.run_id
        try:
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = None
        if manifest is not None:
            experiment = manifest.get("experiment") if isinstance(manifest, dict) else None
            if not isinstance(experiment, dict) or experiment.get("cell_id") != cell.cell_id:
                continue
        have = len(done_ids(run_dir)) if manifest is not None else 0
        if have < scored:
            problems.append(f"{cell.run_id}: {have} sample(s) here, {scored} scored in the report")
    return problems


def finalize(
    spec: ExperimentSpec,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    log: Callable[[str], None] = print,
    allow_shrink: bool = False,
    mark_refusal: bool = True,
) -> Path | None:
    """Score every cell, then aggregate (summary.csv, paired.csv, report.json). Returns the
    report path, or None when it did not finish: the reason goes to stderr, never up to the
    caller (a decode that finished must not look failed because of its scoring).

    Rules (also the `report` CLI's):
    - A run directory that belongs to another cell (mismatched) is not scored and REFUSES the
      aggregate; runs that do not exist yet are only logged (their cells show `done: 0`).
    - Unless `allow_shrink`, it also REFUSES, before scoring anything, when the runs here cover
      fewer samples of a cell than the existing report.json scored (`shrink_problems`): results/
      is committed and runs/ is not, so a fresh or partial clone would otherwise rewrite them.
    - Whenever it does not finish, report.json, summary.csv and paired.csv are left as they were
      and results/<exp>/finalize_failed.json {reason, at, spec_sha} is written (best effort); the
      API reports it as stale. A finish removes that file. The `report` CLI passes
      `mark_refusal=False`: a shrink refusal there decoded nothing new, so the committed report
      is still right and must not be flagged stale (after `run` it may miss the new samples)."""
    from dllm_planners.analysis.aggregate import aggregate
    from dllm_planners.analysis.report import FINALIZE_FAILED_NAME, REPORT_NAME

    exp_dir = Path(results_root) / spec.name
    path = exp_dir / REPORT_NAME
    marker = exp_dir / FINALIZE_FAILED_NAME

    def fail(reason: str) -> None:
        print(f"finalize failed: {reason}; {path} was left as it was", file=sys.stderr)
        _mark_failed(marker, reason, spec.spec_sha)

    try:
        if not allow_shrink:
            problems = shrink_problems(spec, runs_dir=Path(runs_dir), report_path=path)
            if problems:
                reason = (
                    "the runs here cover fewer samples than the existing report.json ("
                    + "; ".join(problems)
                    + "); this looks like a fresh or partial clone: not overwriting "
                    "(--allow-shrink to overwrite)"
                )
                if mark_refusal:
                    fail(reason)
                else:
                    print(f"refused: {reason}; {path} was left as it was", file=sys.stderr)
                return None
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
    _clear_failed(marker)
    log(f"wrote {path}")
    return path


def run(
    spec: ExperimentSpec,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    only_model: str | None = None,
    only_cells: Sequence[str] | None = None,
    max_hours: float | None = None,
    limit: int | None = None,
    allow_provenance_change: bool = False,
    loader: Loader | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = lambda _msg: None,
    results_root: Path | None = None,
    allow_shrink: bool = False,
) -> RunReport:
    """Decode the missing samples. With `results_root`, finalize afterwards (see the module doc and
    `allow_shrink`); without it nothing is scored or written outside `runs_dir`."""
    report = _run(
        spec,
        runs_dir=Path(runs_dir),
        only_model=only_model,
        only_cells=only_cells,
        max_hours=max_hours,
        limit=limit,
        allow_provenance_change=allow_provenance_change,
        loader=loader,
        tokenizer_loader=tokenizer_loader,
        clock=clock,
        log=log,
    )
    if results_root is not None:
        finalize(
            spec,
            runs_dir=Path(runs_dir),
            results_root=Path(results_root),
            log=log,
            allow_shrink=allow_shrink,
        )
    return report


def _run(
    spec: ExperimentSpec,
    *,
    runs_dir: Path,
    only_model: str | None,
    only_cells: Sequence[str] | None,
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
    if only_cells:
        # the frozen spec stays whole: cell ids and run ids are the full spec's, so a later run
        # (or the report) of the other cells continues the same experiment
        known = {c.cell.cell_id for c in p.cells}
        unknown = sorted(set(only_cells) - known)
        if unknown:
            raise BenchError(
                f"unknown cell id(s) {unknown} for {spec.name} (cell ids: {sorted(known)}; "
                "`bench.py plan` prints them)"
            )
        cells = [c for c in cells if c.cell.cell_id in set(only_cells)]
        if not cells:
            raise BenchError(f"no cell of {spec.name} matches --only-cell with --only-model")
    todo = {c.run_id: {i.id for i in _todo(c, limit)} - done_ids(c.run_dir) for c in cells}
    problems = prompt_problems(spec, [c.cell for c in cells], tokenizer_loader, item_ids=todo)
    if problems:
        raise BenchError("prompts do not fit the context:\n" + "\n".join(problems))
    problems = batch_problems(
        spec, [c.cell for c in cells], runs_dir, tokenizer_loader, use_tokenizer=True
    )
    if problems:  # before any model load
        raise BenchError("runs that cannot resume:\n" + "\n".join(problems))
    start = clock()
    decoded = loads = 0
    oom: list[str] = []
    for cell in cells:
        if (cell.run_dir / OOM_NAME).is_file():
            log(f"{cell.run_id}: skipped, ran out of memory before ({cell.run_dir / OOM_NAME})")
            oom.append(cell.run_id)
            todo[cell.run_id] = set()
    derived = [c for c in cells if is_derived(c.cell)]
    stopped_by = _run_groups(
        spec,
        [c for c in cells if not is_derived(c.cell)],
        todo,
        oom,
        counts := {"decoded": 0, "loads": 0},
        loader=loader,
        tokenizer_loader=tokenizer_loader,
        limit=limit,
        allow_provenance_change=allow_provenance_change,
        start=start,
        max_hours=max_hours,
        clock=clock,
        log=log,
    )
    decoded, loads = counts["decoded"], counts["loads"]
    for cell in derived:  # no GPU work: also after a --max-hours stop
        decoded += _run_derived_cell(
            spec, cell, p.cells, tokenizer_loader, limit, allow_provenance_change, log
        )
    return RunReport(decoded=decoded, loads=loads, stopped_by=stopped_by, oom=tuple(oom))


def _check_adapter_loaded(key: str, entry, adapter) -> None:
    """Fail closed: an adapter key must have loaded exactly the registry's adapter. A loader that
    ignored it would evaluate the base weights under the adapter key (and fingerprint)."""
    block = entry.get("adapter")
    if block is None:
        return
    info = adapter_info(adapter.model)
    if info is None or info.get("fingerprint") != block["fingerprint"]:
        raise BenchError(
            f"{key}: the loaded model does not carry the registry's adapter (registry "
            f"fingerprint {block['fingerprint']!r}, loaded "
            f"{None if info is None else info.get('fingerprint')!r}); refusing to decode"
        )


def _run_groups(
    spec,
    cells,
    todo,
    oom,
    counts,
    *,
    loader,
    tokenizer_loader,
    limit,
    allow_provenance_change,
    start,
    max_hours,
    clock,
    log,
) -> str:
    """Decode the model-loading cells group by group; returns "done" or "max_hours"."""
    for group in _groups(cells):
        todo_ids = {cell.run_id: todo[cell.run_id] for cell in group}
        first = group[0]
        try:  # before a completed adapter cell is skipped: changed files are refused
            verify_adapter_entry(first.model)
        except AdapterError as err:
            raise BenchError(str(err)) from err
        if not any(todo_ids.values()):
            continue
        entry = get_entry(first.model)
        log(f"loading {first.model} for {len(group)} cell(s)")
        adapter, tokenizer = loader(first.model, entry, first.cell.run_config)
        counts["loads"] += 1
        try:
            _check_adapter_loaded(first.model, entry, adapter)
            ids = _encode_all(spec, first, adapter, tokenizer, tokenizer_loader)
            for cell in group:
                if not todo_ids[cell.run_id]:
                    continue
                manifest = _manifest(spec, cell, entry, adapter, tokenizer, ids)
                grown = check_batches(cell, manifest)
                try:
                    writer = RunWriter.open(
                        cell.run_dir,
                        manifest,
                        allow_provenance_change=allow_provenance_change,
                    )
                except ProvenanceChanged as err:
                    raise BenchError(str(err)) from err
                if grown:
                    _update_batches(cell, manifest["regime"]["engine"]["batches"])
                if cell.cell.config.engine == ENGINE_HF_GENERATE:
                    n, out_of_time, ran_oom = _run_generate_cell(
                        cell, writer, adapter, tokenizer, ids, limit, start, max_hours, clock, log
                    )
                    if ran_oom:
                        oom.append(cell.run_id)
                elif cell.cell.config.engine == ENGINE_BATCHED:
                    n, out_of_time, ran_oom = _run_batched_cell(
                        cell, writer, adapter, tokenizer, ids, limit, start, max_hours, clock, log
                    )
                    if ran_oom:
                        oom.append(cell.run_id)
                else:
                    n, out_of_time = _run_cell(
                        cell, writer, adapter, tokenizer, ids, limit, start, max_hours, clock, log
                    )
                counts["decoded"] += n
                if out_of_time:
                    return "max_hours"
        finally:
            del adapter, tokenizer
            ids = None
            _release_memory()
    return "done"


def _run_derived_cell(spec, cell, planned, tokenizer_loader, limit, allow_provenance_change, log):
    """Build the missing samples of a derived cell from its source run (bench/derive.py)."""
    from dllm_planners.trace.io import read_manifest

    source_cell = source_of(cell.cell, [c.cell for c in planned])
    source = next(c for c in planned if c.cell is source_cell)
    if not (source.run_dir / "manifest.json").is_file():
        log(f"{cell.run_id}: source {source.run_id} has no run yet; nothing to derive")
        return 0
    src_manifest = read_manifest(source.run_dir)
    if (src_manifest.get("experiment") or {}).get("cell_id") != source.cell.cell_id:
        raise BenchError(f"{cell.run_id}: {source.run_dir} belongs to another cell")
    own_stops = set(ar_pair(get_entry(cell.model), cell.cell.run_config.pairs_with).stop_ids)
    if not set(src_manifest["model"]["stop_ids"]) <= own_stops:
        raise BenchError(
            f"{cell.run_id}: the source run stopped on {src_manifest['model']['stop_ids']}, not "
            f"a subset of this cell's stop set {sorted(own_stops)}: it cannot be derived"
        )
    load_tok = resolve_tokenizer_loader(tokenizer_loader)
    entry = get_entry(cell.model)
    tokenizer = load_tok(cell.model, entry)
    encode = prompt_encoder(cell.cell.run_config, tokenizer, "cpu", load_tok)
    ids = {item.id: encode(item.text, item.chat) for item in spec.items}
    recorded = src_manifest["dataset"]["prompt_ids"]
    bad = [i.id for i, rec in zip(spec.items, recorded, strict=True) if ids[i.id].tolist() != rec]
    if bad:
        raise BenchError(
            f"{cell.run_id}: prompt ids differ from the source run {source.run_id} on "
            f"{len(bad)} item(s) ({', '.join(bad[:5])}): it cannot be derived"
        )
    batches = cell_batches(cell, ids)
    src_batches = src_manifest["regime"]["engine"]["batches"]
    if batches_problem(cell.run_id, src_batches, batches, cell.cell.config.batch_size):
        raise BenchError(f"{cell.run_id}: its batches differ from the source run's")
    experiment = {"name": spec.name, "cell_id": cell.cell.cell_id, "spec_sha": spec.spec_sha}
    manifest = derived_manifest(
        src_manifest, cell.cell, run_id=cell.run_id, experiment=experiment, fresh=fresh_provenance()
    )
    manifest["regime"]["engine"]["batches"] = batches
    grown = check_batches(cell, manifest)
    try:
        writer = RunWriter.open(
            cell.run_dir, manifest, allow_provenance_change=allow_provenance_change
        )
    except ProvenanceChanged as err:
        raise BenchError(str(err)) from err
    if grown:
        _update_batches(cell, batches)
    cfg = cell.cell.run_config
    stop_ids = tuple(manifest["model"]["stop_ids"])
    items = {item.id: item for item in cell.items}
    n = waiting = 0
    for batch in session_batches(cell, batches, limit):
        for item_id in batch:
            if writer.has_sample(item_id):
                continue
            src_dir = source.run_dir / "samples" / item_id
            if not (src_dir / "result.json").is_file():
                waiting += 1
                continue
            result, sample = derive_sample(
                src_dir,
                stop_ids=stop_ids,
                vocab_size=int(manifest["model"]["mask_id"]),
                name=entry["hf_id"],
                tokenizer=tokenizer,
                prompt_ids=ids[item_id],
                prompt_text=items[item_id].text,
                max_new_tokens=cfg.max_new_tokens,
                sample_id=item_id,
                replay=replay_one,
            )
            writer.write_sample(
                item_id, result.steps, {**sample, "seed": sample_seed(cell.cell.seed, item_id)}
            )
            n += 1
    log(f"{cell.run_id}: derived {n} sample(s) from {source.run_id}; {waiting} not generated yet")
    return n


def cell_batches(cell: PlannedCell, ids: dict) -> list[list[str]]:
    """The batches of an hf-generate or batched cell (its whole item set, not a session's):
    the canonical batches, or the length-bucketed ones (`batching: length-bucketed`)."""
    lens = {item.id: int(ids[item.id].numel()) for item in cell.items}
    config = cell.cell.config
    return batches_for(lens, config.batch_size, config.batching)


def session_batches(cell: PlannedCell, batches: list[list[str]], limit: int | None) -> list:
    """The batches a session runs: all; with a session `limit` at batch size 1 the stratified
    subset (`select_items`, as the loop engine); at batch size > 1 the first ceil(N / B), which
    are the longest prompts (mostly Spanish): not a stratified subset
    (`plan.SESSION_LIMIT_NOTE`)."""
    if limit is None:
        return batches
    size = cell.cell.config.batch_size
    if size == 1:
        keep = {i.id for i in select_items(cell.items, limit)}
        return [b for b in batches if b[0] in keep]
    return batches[: math.ceil(limit / size)]


def _record_oom(
    cell: PlannedCell, batch_index: int, batch: list[str], err: BaseException, kept: int
) -> None:
    body = {
        "oom_at_batch_size": cell.cell.config.batch_size,
        "batch_index": batch_index,
        "batch_items": batch,
        "kept_items": kept,  # samples of this cell written before the OOM
        "total_items": len(cell.items),
        "error": f"{type(err).__name__}: {err}"[:2000],
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "peak_memory_allocated_gib": None,
        "peak_memory_reserved_gib": None,
    }
    if torch.cuda.is_available():
        body["peak_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
        body["peak_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
    path = cell.run_dir / OOM_NAME
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _note_mismatch(cell: PlannedCell, item_id: str, stored: dict, regenerated: dict) -> None:
    line = {
        "item_id": item_id,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "stored_output_ids": stored.get("output_ids"),
        "regenerated_output_ids": regenerated.get("output_ids"),
    }
    with open(cell.run_dir / REGEN_MISMATCH_NAME, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, ensure_ascii=False) + "\n")


def _decode_or_oom(cell, index, batch, decode, log):
    """`decode()` for one batch of an hf-generate or batched cell, or None after a CUDA
    out-of-memory error, which is recorded in `oom.json` (other errors are raised)."""
    out_of_memory = False
    try:
        return decode()
    except RuntimeError as err:  # torch.cuda.OutOfMemoryError is a RuntimeError
        if not is_cuda_oom(err):
            raise
        _record_oom(cell, index, batch, err, len(done_ids(cell.run_dir)))
        out_of_memory = True
    if out_of_memory:  # outside the except: its traceback no longer holds the decode's frames
        _release_memory()
        log(f"{cell.run_id}: out of memory at batch {index} (size {len(batch)}); recorded")
    return None


def _write_or_note(cell, writer, missing, item_id, steps, sample) -> int:
    """Write a regenerated row that is missing (returns 1); for a row already on disk, append
    a `regen_mismatch.jsonl` line when its output differs (returns 0, never overwrites)."""
    from dllm_planners.trace.io import read_result

    if item_id in missing:
        writer.write_sample(item_id, steps, sample)
        return 1
    stored = read_result(cell.run_dir / "samples" / item_id)
    if stored.get("output_ids") != sample["output_ids"]:
        _note_mismatch(cell, item_id, stored, sample)
    return 0


def _out_of_time(start, max_hours, clock, log) -> bool:
    if max_hours is not None and clock() - start >= max_hours * 3600:
        log(f"stopping: --max-hours {max_hours} reached")
        return True
    return False


def _run_generate_cell(cell, writer, adapter, tokenizer, ids, limit, start, max_hours, clock, log):
    """Engine hf-generate: batch by batch (see the module doc). Returns (decoded, out_of_time,
    ran_out_of_memory)."""
    cfg = cell.cell.run_config
    batches = cell_batches(cell, ids)
    chosen = session_batches(cell, batches, limit)
    items = {item.id: item for item in cell.items}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()  # so oom.json reports this cell's peaks
    n = 0
    for index, batch in enumerate(batches):
        if batch not in chosen:
            continue
        missing = [i for i in batch if not writer.has_sample(i)]
        if not missing:
            continue
        seed_everything(sample_seed(cell.cell.seed, batch[0]))
        out = _decode_or_oom(
            cell,
            index,
            batch,
            lambda batch=batch: generate_batch(
                adapter.model,
                [ids[i] for i in batch],
                stop_ids=adapter.spec.stop_ids,
                pad_id=adapter.pad_id,
                max_new_tokens=cfg.max_new_tokens,
            ),
            log,
        )
        if out is None:
            return n, False, True
        rows, wall = out
        for item_id, row in zip(batch, rows, strict=True):
            result, sample = replay_one(
                row=row,
                name=adapter.spec.name,
                stop_ids=adapter.spec.stop_ids,
                vocab_size=adapter.spec.mask_id,
                tokenizer=tokenizer,
                prompt_ids=ids[item_id],
                prompt_text=items[item_id].text,
                max_new_tokens=cfg.max_new_tokens,
                sample_id=item_id,
                wall_s=wall / len(batch),
            )
            sample = {**sample, "seed": sample_seed(cell.cell.seed, item_id)}
            n += _write_or_note(cell, writer, missing, item_id, result.steps, sample)
        log(f"{cell.run_id} batch {index}: {len(missing)} written, {wall:.1f} s")
        if _out_of_time(start, max_hours, clock, log):
            return n, True, False
    return n, False, False


def _run_batched_cell(cell, writer, adapter, tokenizer, ids, limit, start, max_hours, clock, log):
    """Engine batched: batch by batch, as `_run_generate_cell` (see the module doc), except that
    every row's sample is built before any is written. Returns (decoded, out_of_time,
    ran_out_of_memory)."""
    cfg = cell.cell.run_config
    batches = cell_batches(cell, ids)
    chosen = session_batches(cell, batches, limit)
    items = {item.id: item for item in cell.items}
    special_ids = frozenset(adapter.spec.stop_ids)
    batch_decode = PROFILES[cell.model].batch_decode
    # D2 (`conf_scale`, Nemotron diffusion only, checked by `plan`): passed per call, not through
    # the loader, so cells with different scales share one load; absent, the call is as before
    scale = {} if cfg.conf_scale is None else {"conf_scale": cfg.conf_scale}
    if scale and batch_decode is None:
        raise BenchError(f"{cell.run_id}: conf_scale needs the Nemotron batch decoder")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()  # so oom.json reports this cell's peaks
    n = 0
    for index, batch in enumerate(batches):
        if batch not in chosen:
            continue
        missing = [i for i in batch if not writer.has_sample(i)]
        if not missing:
            continue
        seed_everything(sample_seed(cell.cell.seed, batch[0]))
        if batch_decode is None:  # Fast-dLLM v2

            def decode(batch=batch):
                return decode_batch(
                    adapter,
                    [ids[i] for i in batch],
                    cfg.max_new_tokens,
                    selection="planner",
                    planner=build_planner_for(cfg),  # fresh per batch: no state carries over
                    finished_rows=BATCHED_FINISHED_ROWS,
                    record_steps=True,
                    # per row: the generator seed does not depend on the batch or the session (the
                    # view itself can under the sub-block cache, check d)
                    seeds=[sample_seed(cell.cell.seed, i) for i in batch],
                )

        else:  # the profile's own batch decoder (Nemotron: NemotronBatchAdapter.decode)

            def decode(batch=batch):
                return batch_decode(
                    adapter,
                    [ids[i] for i in batch],
                    cfg.max_new_tokens,
                    planner=build_planner_for(cfg),  # fresh per batch
                    finished_rows=BATCHED_FINISHED_ROWS,
                    record_steps=True,
                    seeds=[sample_seed(cell.cell.seed, i) for i in batch],
                    **scale,
                )

        out = _decode_or_oom(cell, index, batch, decode, log)
        if out is None:
            return n, False, True
        # every row's sample first, then the writes: a failure here leaves none of them on disk
        built = []
        for slot, (item_id, row, stats) in enumerate(zip(batch, out.rows, out.stats, strict=True)):
            sample = build_result(
                row,
                tokenizer=tokenizer,
                sample_id=item_id,
                prompt_text=items[item_id].text,
                special_ids=special_ids,
                batch=stats,
                batch_meta={
                    "batch_size": len(batch),  # the real size: a short last batch stays short
                    "batch_index": index,
                    "slot": slot,
                    "finished_rows": out.finished_rows,
                },
            )
            built.append((item_id, row, {**sample, "seed": sample_seed(cell.cell.seed, item_id)}))
        for item_id, row, sample in built:
            n += _write_or_note(cell, writer, missing, item_id, row.steps, sample)
        log(f"{cell.run_id} batch {index}: {len(missing)} written, {out.wall_s:.1f} s")
        if _out_of_time(start, max_hours, clock, log):
            return n, True, False
    return n, False, False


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
            seed=seed,
        )
        writer.write_sample(item.id, result.steps, {**sample, "seed": seed})
        n += 1
        log(f"{cell.run_id} {item.id}: {result.n_generated} tokens, {result.wall_s:.1f} s")
        if max_hours is not None and clock() - start >= max_hours * 3600:
            log(f"stopping: --max-hours {max_hours} reached")
            return n, True
    return n, False
