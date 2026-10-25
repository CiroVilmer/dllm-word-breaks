"""Validate every cell of a spec before any model loads, count what is done, estimate the hours.

Read-only: it never creates, cleans or writes a run directory. A sample is done iff
`samples/<item id>/result.json` exists (the rule `RunWriter` and the trace API use).
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from dllm_planners.api.paths import RUN_ID_PATTERN
from dllm_planners.bench.spec import Cell, ExperimentSpec, expand
from dllm_planners.data.schema import DatasetItem
from dllm_planners.models.registry import ROOT, load_registry
from dllm_planners.runs import PROFILES, validate_config

# Seconds per sample at 256 new tokens with one token per step. [hypothesis: rough linear
# extrapolations from a few measured wall times in runs/ (only Dream at 256 tokens is measured,
# about 37 s on the L4); not a benchmark.] Schedule models scale linearly with `steps`; threshold
# models use the same constant for every tau (their step count is not known before decoding).
FALLBACK_S_PER_SAMPLE = {
    "dream-7b-instruct": 37.0,
    "llada-8b-instruct": 25.0,
    "fast-dllm-v2-7b": 45.0,
    "fast-dllm-v2-1.5b": 20.0,
    "qwen3-0.6b-mdlm": 15.0,
}
FALLBACK_REFERENCE_TOKENS = 256
DEFAULT_RUNS_DIR = ROOT / "runs"
UNKNOWN_MODEL_S_PER_SAMPLE = 60.0  # [hypothesis: a pessimistic guess for a model not listed]


@dataclass(frozen=True)
class PlannedCell:
    cell: Cell
    run_dir: Path
    items: tuple[DatasetItem, ...]  # what the cell decodes (after its limit)
    done: int
    group_key: str  # cells with the same key share one model load
    s_per_sample: float
    estimate_source: str  # "measured" (median wall_s of finished samples) or "fallback"

    @property
    def run_id(self) -> str:
        return self.cell.run_id

    @property
    def model(self) -> str:
        return self.cell.model

    @property
    def total(self) -> int:
        return len(self.items)

    @property
    def remaining(self) -> int:
        return self.total - self.done


@dataclass(frozen=True)
class Plan:
    spec: ExperimentSpec
    cells: list[PlannedCell]
    problems: list[str] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return sum(c.remaining for c in self.cells)

    @property
    def hours(self) -> float:
        return sum(c.remaining * c.s_per_sample for c in self.cells) / 3600


def group_key(cell: Cell) -> str:
    """Cells that load the model the same way: model, dtype and the profile's loader kwargs."""
    cfg = cell.run_config
    profile = PROFILES.get(cell.model)
    kwargs = profile.loader_kwargs(cfg) if profile is not None else {}
    return json.dumps([cell.model, cfg.dtype, kwargs], sort_keys=True)


def done_ids(run_dir: Path) -> set[str]:
    samples = run_dir / "samples"
    if not samples.is_dir():
        return set()
    return {p.name for p in samples.iterdir() if (p / "result.json").is_file()}


def _wall_times(run_dir: Path, ids: set[str]) -> list[float]:
    times = []
    for sample_id in sorted(ids):
        try:
            data = json.loads((run_dir / "samples" / sample_id / "result.json").read_text("utf-8"))
            times.append(float(data["totals"]["wall_s"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return times


def fallback_s_per_sample(cell: Cell) -> float:
    cfg = cell.config
    base = FALLBACK_S_PER_SAMPLE.get(cell.model, UNKNOWN_MODEL_S_PER_SAMPLE)
    work = cfg.steps if cfg.steps is not None else cfg.max_new_tokens
    return base * work / FALLBACK_REFERENCE_TOKENS


def _dataset_problems(spec: ExperimentSpec) -> list[str]:
    problems = []
    if len({item.chat for item in spec.items}) > 1:
        problems.append(f"dataset {spec.dataset_path.name}: items disagree on `chat`")
    with_system = [item.id for item in spec.items if item.system is not None]
    if with_system:
        problems.append(
            f"dataset {spec.dataset_path.name}: system prompts are not supported yet "
            f"(items {', '.join(with_system[:5])})"
        )
    return problems


def _existing_run_problem(cell: Cell, run_dir: Path) -> str | None:
    if not run_dir.exists():
        return None
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return f"{cell.run_id}: {run_dir} exists but has no manifest.json"
    try:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_cell = existing["experiment"]["cell_id"]
    except (OSError, ValueError, KeyError, TypeError):
        existing_cell = None
    if existing_cell != cell.cell_id:
        return (
            f"{cell.run_id}: {run_dir} belongs to another cell ({existing_cell!r}, not "
            f"{cell.cell_id!r}); the dataset or config changed: rename the experiment or move "
            "the old run"
        )
    return None


def _cell_problems(cell: Cell, run_dir: Path, registry: dict, n_items: int) -> list[str]:
    problems = [f"{cell.run_id}: {p}" for p in validate_config(cell.run_config)]
    if cell.model not in registry:
        problems.append(f"{cell.run_id}: model {cell.model!r} is not in configs/models.yaml")
    if not RUN_ID_PATTERN.fullmatch(cell.run_id) or ".." in cell.run_id:
        problems.append(f"{cell.run_id}: not a valid run id for the trace API")
    if cell.limit is not None and cell.limit > n_items:
        problems.append(f"{cell.run_id}: limit {cell.limit} exceeds the {n_items} dataset items")
    existing = _existing_run_problem(cell, run_dir)
    if existing:
        problems.append(existing)
    return problems


def plan(spec: ExperimentSpec, *, runs_dir: Path = DEFAULT_RUNS_DIR) -> Plan:
    runs_dir = Path(runs_dir)
    registry = load_registry()
    cells = expand(spec)
    problems = _dataset_problems(spec)
    for run_id, count in Counter(c.run_id for c in cells).items():
        if count > 1:
            problems.append(f"{run_id}: {count} cells share this run id (add a `tag`)")
    staged = []
    for cell in cells:
        run_dir = runs_dir / cell.run_id
        problems += _cell_problems(cell, run_dir, registry, len(spec.items))
        items = spec.items[: cell.limit] if cell.limit is not None else spec.items
        ok = _existing_run_problem(cell, run_dir) is None
        done = (done_ids(run_dir) & {i.id for i in items}) if ok else set()
        staged.append((cell, run_dir, items, done))

    measured: dict[tuple[str, str], list[float]] = {}
    for cell, run_dir, _items, done in staged:
        measured.setdefault((cell.model, cell.slug), []).extend(_wall_times(run_dir, done))

    planned = []
    for cell, run_dir, items, done in staged:
        times = measured[(cell.model, cell.slug)]
        planned.append(
            PlannedCell(
                cell=cell,
                run_dir=run_dir,
                items=items,
                done=len(done),
                group_key=group_key(cell),
                s_per_sample=statistics.median(times) if times else fallback_s_per_sample(cell),
                estimate_source="measured" if times else "fallback",
            )
        )
    return Plan(spec=spec, cells=planned, problems=problems)


def status_lines(p: Plan) -> list[str]:
    lines = [f"{c.done:>4}/{c.total:<4} {c.run_id}  {c.run_dir}" for c in p.cells]
    lines.append(f"done {sum(c.done for c in p.cells)}/{sum(c.total for c in p.cells)} samples")
    return lines


def plan_lines(p: Plan) -> list[str]:
    spec = p.spec
    lines = [
        f"experiment {spec.name}  spec sha256 {spec.spec_sha[:12]}",
        f"dataset {spec.dataset_path.name}: {len(spec.items)} items, "
        f"sha256 {spec.dataset_sha[:12]}",
        f"{'cell_id':<12}  {'done':>9}  {'s/sample':>8}  {'source':<8}  run_id",
    ]
    for c in p.cells:
        lines.append(
            f"{c.cell.cell_id:<12}  {c.done:>4}/{c.total:<4}  {c.s_per_sample:>8.1f}  "
            f"{c.estimate_source:<8}  {c.run_id}"
        )
    n_loads = len({c.group_key for c in p.cells if c.remaining})
    lines.append(
        f"cells {len(p.cells)}, model loads {n_loads}, samples left {p.remaining}, "
        f"estimated {p.hours:.2f} h [hypothesis: fallback constants are rough extrapolations]"
    )
    if p.problems:
        lines.append(f"{len(p.problems)} problem(s):")
        lines += [f"  - {problem}" for problem in p.problems]
    else:
        lines.append("no problems")
    return lines
