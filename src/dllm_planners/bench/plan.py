"""Validate every cell of a spec before any model loads, count what is done, estimate the hours.

Read-only: it never creates, cleans or writes a run directory. A sample is done iff
`samples/<item id>/result.json` exists (the rule `RunWriter` and the trace API use).

Prompt lengths against a model's context (Dream: prompt + max_new <= 2048) need the tokenizer:
`prompt_problems` loads only the tokenizer at the pinned revision (no weights). `run` always calls
it before the first model load; `plan` does it only with `check_prompts=True`
(`bench.py plan --check-prompts`), since it may read the HF cache or the network.

Time estimates pool the finished samples of every run under `runs_dir` (any spec, and CLI runs)
with the same setting: model key, planner description, max_new_tokens, block size and Dream alg.
An autoregressive cell has no fallback constant (none was measured, and none is invented): with
no finished run of its setting its source is `unmeasured`, `s_per_sample` is None and it adds
nothing to the estimated hours, which therefore cover the other cells only. The exception is an AR
key listed in `FALLBACK_S_PER_SAMPLE` (the Nemotron AR key, a placeholder the design note
states, until the smoke measures it). Engine
`hf-generate` cells pool only with runs of the same engine and batch size (their `wall_s` is the
batch wall clock over its rows); a derived cell (`derive_from`) does no GPU work: 0 s per sample,
source `derived`. A cell whose run directory holds `oom.json` is marked `OOM` in the plan lines.
Engine `batched` cells (Fast-dLLM v2) pool the same way, by engine and batch size; with no
finished run they use the batch-1 fallback constant [hypothesis, Fast-dLLM v2 only: it ignores
any batching gain, so it should overestimate; it does not hold for the Nemotron constants, which
were derived at B = 16, so no direction is claimed for them]. Their plan rows print `batch=<B>`.
Their resume rules (canonical batches) are hf-generate's: `batch_problems` covers both engines
(`BATCH_ENGINES`), with each cell's own batching rule (`batching: length-bucketed` cells:
`length_bucketed_batches`). Batched cells of the two batching modes do not pool (`setting_key`
reads `regime.engine.batching`).
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from dllm_planners.api.paths import RUN_ID_PATTERN
from dllm_planners.bench.derive import (
    derive_problems,
    is_derived,
    prompt_id_problems,
    source_of,
)
from dllm_planners.bench.spec import (
    AR_KIND,
    TOPK_KIND,
    Cell,
    ExperimentSpec,
    expand,
    select_items,
)
from dllm_planners.data.schema import DatasetItem
from dllm_planners.ids import SAMPLE_ID_PATTERN
from dllm_planners.models import dream
from dllm_planners.models.nemotron_lora import AdapterError, verify_adapter_entry
from dllm_planners.models.registry import ROOT, load_registry, resolve_base
from dllm_planners.runs import PROFILES, build_planner_for, prompt_encoder, validate_config
from dllm_planners.runs.config import BATCH_ENGINES, DTYPES, ENGINE_BATCHED
from dllm_planners.speed.batching import batches_for

TokenizerLoader = Callable[[str, dict[str, Any]], Any]
"""(model key, registry entry) -> tokenizer (no weights)."""

# Seconds per sample at 256 new tokens at the reference setting (about one token per step: Dream's
# 256-step schedule has one 0-reveal and one 2-reveal forward). [hypothesis: rough linear
# extrapolations from a few measured wall times in runs/ (only Dream at 256 tokens is measured,
# about 37 s on the L4); not a benchmark.] Schedule models scale linearly with `steps`, fixed
# top-k cells with `max_new_tokens / k`; threshold models use the same constant for every tau
# (their step count is not known before decoding).
FALLBACK_S_PER_SAMPLE = {
    "dream-7b-instruct": 37.0,
    "llada-8b-instruct": 25.0,
    "fast-dllm-v2-7b": 45.0,
    "fast-dllm-v2-1.5b": 20.0,
    "qwen3-0.6b-mdlm": 15.0,
    # Nemotron: placeholders of the design note (2026-11-26-nemotron-language-curve-design.md
    # §11), not measured on Nemotron [hypothesis]. Their base: Fast-dLLM v2 7B at B = 16 on MGSM,
    # 512 new tokens, 3.7 s (L2R) and 2.8 s (PARD) per sample [measured: the median wall_s that
    # `bench.py plan` reads from the cp4-dllm-mgsm runs, read 2026-11-28; the cells and the job
    # times are committed in results/cp4-dllm-mgsm/ and results/comparison-final/checkpoint-4/,
    # the per-sample wall_s are only in the gitignored runs/ of that VM], times f = 0.6 for the
    # 3B; AR mode about 2 s per MGSM sample (the design note's guess). Stated per 256 tokens like
    # the rest: 0.6 * 3.7 * 256 / 512 = 1.11 (L2R; PARD would be 0.84) and 2 * 256 / 512 = 1.0.
    # The GPU smoke (scripts/nemotron_smoke.py) replaces them.
    "nemotron-labs-diffusion-3b": 1.11,
    "nemotron-labs-diffusion-3b-ar": 1.0,
}
FALLBACK_REFERENCE_TOKENS = 256
DEFAULT_RUNS_DIR = ROOT / "runs"
SESSION_LIMIT_NOTE = (
    "note: a session --limit N on an hf-generate or batched cell with batch size B > 1 runs its "
    "first "
    "ceil(N / B) canonical batches, i.e. the longest prompts (mostly Spanish): not a stratified "
    "subset, so not a pilot"
)
UNKNOWN_MODEL_S_PER_SAMPLE = 60.0  # [hypothesis: a pessimistic guess for a model not listed]


@dataclass(frozen=True)
class PlannedCell:
    cell: Cell
    run_dir: Path
    items: tuple[DatasetItem, ...]  # what the cell decodes (after its limit)
    done: int
    group_key: str  # cells with the same key share one model load
    s_per_sample: float | None  # None when unmeasured (AR cell without history)
    # "measured" (median wall_s of finished samples), "fallback", "unmeasured", "derived"
    estimate_source: str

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
        return sum(c.remaining * c.s_per_sample for c in self.cells if c.s_per_sample) / 3600

    @property
    def unmeasured(self) -> list[PlannedCell]:
        """Cells with samples left that the estimated hours leave out (AR without history)."""
        return [c for c in self.cells if c.s_per_sample is None and c.remaining]


def group_key(cell: Cell) -> str:
    """Cells that load the model the same way: model, dtype and the profile's loader kwargs.
    Engine `batched` loads another adapter (the batch adapter), so it is part of the key; the
    other engines share a load (hf-generate uses the loop's AR adapter)."""
    cfg = cell.run_config
    profile = PROFILES.get(cell.model)
    kwargs = profile.loader_kwargs(cfg) if profile is not None else {}
    key = [cell.model, cfg.dtype, kwargs]
    if cfg.engine == ENGINE_BATCHED:
        key.append(ENGINE_BATCHED)
    return json.dumps(key, sort_keys=True)


def done_ids(run_dir: Path) -> set[str]:
    samples = run_dir / "samples"
    if not samples.is_dir():
        return set()
    return {
        p.name
        for p in samples.iterdir()
        # The id check skips a writer's in-flight `<sid>.tmp` directory (api/service.py rule).
        if SAMPLE_ID_PATTERN.fullmatch(p.name) and (p / "result.json").is_file()
    }


def _wall_times(run_dir: Path, ids: set[str]) -> list[float]:
    times = []
    for sample_id in sorted(ids):
        try:
            data = json.loads((run_dir / "samples" / sample_id / "result.json").read_text("utf-8"))
            times.append(float(data["totals"]["wall_s"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return times


def default_tokenizer_loader(model_key: str, entry: dict[str, Any]) -> Any:
    from dllm_planners.api.tokenizers import load_registry_tokenizer

    return load_registry_tokenizer(entry["hf_id"], entry["revision"], entry["trust_remote_code"])


def resolve_tokenizer_loader(loader: TokenizerLoader | None) -> TokenizerLoader:
    """The given loader, else the module default (looked up at call time: a test can patch it)."""
    return loader or default_tokenizer_loader


def setting_key(model_key: str, planner: Any, regime: dict[str, Any]) -> str:
    """What sets the cost of a sample, read the same way from a cell and from a manifest."""
    engine = regime.get("engine") or {}
    return json.dumps(
        [
            model_key,
            planner,
            regime.get("max_new_tokens"),
            regime.get("block_size"),
            regime.get("alg"),
            engine.get("name"),
            engine.get("batch_size"),
            regime.get("derived_from") is not None,
            engine.get("batching"),  # None for every engine but Nemotron's batched cells
        ],
        sort_keys=True,
    )


def cell_setting_key(cell: Cell) -> str | None:
    """None when the cell is invalid (it gets no estimate from measured runs)."""
    cfg = cell.run_config
    try:
        if _sampling_problems(cell) or validate_config(cfg):
            return None
        regime = PROFILES[cell.model].regime(cfg)
        if cfg.derive_from is not None:
            regime = {**regime, "derived_from": {"pairs_with": cfg.derive_from}}
        return setting_key(cell.model, build_planner_for(cfg).describe(), regime)
    except (KeyError, TypeError, ValueError):
        return None


def measured_wall_times(runs_dir: Path) -> dict[str, list[float]]:
    """{setting key: wall_s of every finished sample} over all runs under `runs_dir`."""
    pooled: dict[str, list[float]] = {}
    if not runs_dir.is_dir():
        return pooled
    for run_dir in sorted(runs_dir.iterdir()):
        try:
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            key = setting_key(manifest["model"]["key"], manifest["planner"], manifest["regime"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        pooled.setdefault(key, []).extend(_wall_times(run_dir, done_ids(run_dir)))
    return pooled


def prompt_problems(
    spec: ExperimentSpec,
    cells: list[Cell],
    tokenizer_loader: TokenizerLoader | None = None,
    item_ids: dict[str, set[str]] | None = None,
) -> list[str]:
    """Prompts that do not fit the context of their model, checked with the tokenizer only.
    `item_ids` ({run_id: ids}) restricts each cell to the items still to decode."""
    loader = resolve_tokenizer_loader(tokenizer_loader)
    registry = load_registry()
    problems: list[str] = []
    tokenizers: dict[str, Any] = {}
    for cell in cells:
        profile = PROFILES.get(cell.model)
        if profile is None or profile.check_context is None:
            continue
        items = select_items(spec.items, cell.limit)
        if item_ids is not None:
            items = tuple(i for i in items if i.id in item_ids.get(cell.run_id, set()))
        if not items:
            continue
        if cell.model not in tokenizers:
            try:
                tokenizers[cell.model] = loader(cell.model, registry[cell.model])
            except Exception as err:  # missing cache, no network, remote code
                problems.append(f"{cell.model}: cannot load the tokenizer to check prompts: {err}")
                tokenizers[cell.model] = None
        tokenizer = tokenizers[cell.model]
        if tokenizer is None:
            continue
        # An AR cell is encoded by its pairing route (the paired dLLM's ids), as `run` does.
        encode = prompt_encoder(cell.run_config, tokenizer, "cpu", loader)
        for item in items:
            ids = encode(item.text, item.chat)
            problem = profile.check_context(int(ids.numel()), cell.config.max_new_tokens)
            if problem:
                problems.append(f"{cell.run_id} item {item.id}: {problem}")
    return problems


def derived_prompt_problems(
    spec: ExperimentSpec, cells: list[Cell], tokenizer_loader: TokenizerLoader | None = None
) -> list[str]:
    """Derived cells whose prompt ids differ from their source's on any of their items
    (tokenizer only). `run` checks it again against the ids the source run recorded."""
    loader = resolve_tokenizer_loader(tokenizer_loader)
    registry = load_registry()
    problems: list[str] = []
    for cell in cells:
        source = source_of(cell, cells) if is_derived(cell) else None
        if source is None:
            continue
        try:
            tokenizer = loader(cell.model, registry[cell.model])
        except Exception as err:  # missing cache, no network
            problems.append(f"{cell.model}: cannot load the tokenizer to check prompts: {err}")
            continue
        mine = prompt_encoder(cell.run_config, tokenizer, "cpu", loader)
        theirs = prompt_encoder(source.run_config, tokenizer, "cpu", loader)
        problems += prompt_id_problems(
            cell,
            source,
            select_items(spec.items, cell.limit),
            lambda i, f=mine: f(i.text, i.chat),
            lambda i, f=theirs: f(i.text, i.chat),
        )
    return problems


def batches_problem(run_id: str, recorded: Any, new: list, batch_size: int) -> str | None:
    """Why an hf-generate run cannot resume with the cell's canonical batches `new`, or None.
    Equal batches resume. At batch size 1 a batch has no composition, so recorded single-item
    batches whose items are all in `new` also resume (a raised cell `limit`, like the loop
    engine); the run's recorded list is then replaced by `new`. Any other difference at batch
    size > 1 is refused: the outputs may depend on the batch composition."""
    if recorded == new:
        return None
    if (
        batch_size == 1
        and isinstance(recorded, list)
        and all(isinstance(b, list) and len(b) == 1 for b in recorded)
        and {b[0] for b in recorded} <= {b[0] for b in new}
    ):
        return None
    return (
        f"{run_id}: the run was written with other batches than the cell's canonical batches "
        f"(batch size {batch_size}; dataset, item set or prompt ids changed): rename the "
        "experiment or move the run"
    )


def _run_manifest(run_dir: Path, cell: Cell) -> dict[str, Any] | None:
    """The run's manifest when it exists and belongs to `cell`, else None."""
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    experiment = manifest.get("experiment") if isinstance(manifest, dict) else None
    if not isinstance(experiment, dict) or experiment.get("cell_id") != cell.cell_id:
        return None
    return manifest


def batch_problems(
    spec: ExperimentSpec,
    cells: list[Cell],
    runs_dir: Path,
    tokenizer_loader: TokenizerLoader | None = None,
    *,
    use_tokenizer: bool,
) -> list[str]:
    """hf-generate and batched cells whose existing run recorded batches the cell cannot resume
    with
    (`batches_problem`), found before any model load. With `use_tokenizer` the prompt ids are
    re-encoded (tokenizer only; `run` does this, and `plan --check-prompts`); without it the
    prompt ids the run recorded are used, which catches item-set and batching-rule changes."""
    problems: list[str] = []
    loader = resolve_tokenizer_loader(tokenizer_loader)
    registry = load_registry()
    for cell in cells:
        if cell.config.engine not in BATCH_ENGINES:
            continue
        manifest = _run_manifest(Path(runs_dir) / cell.run_id, cell)
        if manifest is None:
            continue
        recorded = ((manifest.get("regime") or {}).get("engine") or {}).get("batches")
        items = select_items(spec.items, cell.limit)
        if use_tokenizer:
            try:
                tokenizer = loader(cell.model, registry[cell.model])
            except Exception as err:  # missing cache, no network
                problems.append(f"{cell.model}: cannot load the tokenizer to check batches: {err}")
                continue
            encode = prompt_encoder(cell.run_config, tokenizer, "cpu", loader)
            lens = {i.id: int(encode(i.text, i.chat).numel()) for i in items}
        else:
            ids = (manifest.get("dataset") or {}).get("prompt_ids") or []
            if len(ids) != len(spec.items):
                continue  # not comparable without a tokenizer
            by_id = dict(zip((i.id for i in spec.items), ids, strict=True))
            lens = {i.id: len(by_id[i.id]) for i in items}
        new = batches_for(lens, cell.config.batch_size, cell.config.batching)
        problem = batches_problem(cell.run_id, recorded, new, cell.config.batch_size)
        if problem:
            problems.append(problem)
    return problems


def _number_problem(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        flag = "--" + name.replace("_", "-")
        return f"{flag} must be a finite number, got {value!r}"
    return None


def _sampling_problems(cell: Cell) -> list[str]:
    """Checks argparse does for the CLI (types, `--alg` choices) and `validate_config` cannot."""
    cfg = cell.config
    numbers = (_number_problem("temperature", cfg.temperature), _number_problem("top_p", cfg.top_p))
    problems = [p for p in numbers if p]
    if cfg.alg is not None and cfg.alg not in dream.ALGS:
        problems.append(f"--alg must be one of {', '.join(dream.ALGS)}, got {cfg.alg!r}")
    return problems


def fallback_s_per_sample(cell: Cell) -> float:
    """Schedule cells scale with `steps`, fixed top-k cells with `max_new_tokens / k`
    [hypothesis: forwards ~ tokens / k; more when k does not divide the window]; threshold cells
    use the reference constant."""
    cfg = cell.config
    # an adapter key takes its base's placeholder [hypothesis: the unmerged LoRA adds little]
    base = FALLBACK_S_PER_SAMPLE.get(resolve_base(cell.model), UNKNOWN_MODEL_S_PER_SAMPLE)
    if cfg.steps is not None:
        work = cfg.steps
    elif cfg.planner == "topk" and cfg.k is not None:
        work = math.ceil(cfg.max_new_tokens / cfg.k)
    else:
        work = cfg.max_new_tokens
    return base * work / FALLBACK_REFERENCE_TOKENS


def _eos_problems(cell: Cell) -> list[str]:
    """`eos_suppress` is a spec key only for a profile with the suppression. `validate_config`
    catches `false` (`--no-eos-suppress`) but not `true`, which is the RunConfig default."""
    profile = PROFILES.get(cell.model)
    if cell.eos_suppress is None or profile is None or profile.supports_eos_suppress:
        return []
    return [f"eos_suppress does not apply to {cell.model} (it has no EOS-confidence suppression)"]


CONF_SCALE_BASE = "nemotron-labs-diffusion-3b"  # the only base key whose decoder takes conf_scale


def _conf_scale_problems(cell: Cell, registry: dict) -> list[str]:
    """`conf_scale` is the D2 key of the Nemotron diffusion decoder (or an adapter key of it), and
    only its batched engine takes it per call (`decode_batch_nemotron`); the loop engine's adapter
    is built by the loader, so a loop cell would silently decode with the official softmax."""
    cfg = cell.config
    if cfg.conf_scale is None:
        return []
    if resolve_base(cell.model, registry) != CONF_SCALE_BASE:
        return [
            f"conf_scale does not apply to {cell.model} (the {CONF_SCALE_BASE} diffusion decoder "
            "and its adapter keys only)"
        ]
    if cfg.engine != ENGINE_BATCHED:
        return [f"conf_scale needs engine {ENGINE_BATCHED} (it is passed per batched decode call)"]
    return []


def _rate_problems(cell: Cell) -> list[str]:
    """`validate_config` on the cell with the EOS key left at its default (`_eos_problems` reports
    that key), worded for the spec where the CLI wording would mislead: a `topk` cell on a model
    that runs only its step schedule, and a k above the model's window (from the profile's
    regime), which repeats the k = window decode under another name."""
    cfg = replace(cell.run_config, no_eos_suppress=False)
    found = validate_config(cfg)
    if not found and cell.rate_kind == TOPK_KIND:
        window = PROFILES[cell.model].regime(cfg).get("window_size")
        if window is not None and cfg.k > window:
            found = [
                f"k {cfg.k} exceeds the {window}-position window of {cell.model}: every step "
                f"would reveal the whole window, the same decode as k = {window}"
            ]
    elif found and cell.rate_kind == TOPK_KIND:
        schedule = replace(cfg, k=None, steps=cfg.max_new_tokens)
        if not validate_config(schedule):
            found = [
                f"rate kind {TOPK_KIND!r} does not apply to {cell.model} (it runs only its "
                "official step schedule: use rate kind 'steps_fraction')"
            ]
    return found


def eos_note(cell: Cell) -> str | None:
    """The effective EOS-confidence suppression of a cell whose profile has it, and whether the
    spec set it: `eos_suppress=on (default)`, `eos_suppress=on` or `eos_suppress=off`."""
    profile = PROFILES.get(cell.model)
    if profile is None or not profile.supports_eos_suppress:
        return None
    note = f"eos_suppress={'off' if cell.config.no_eos_suppress else 'on'}"
    return f"{note} (default)" if cell.eos_suppress is None else note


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
    # validate_config compares numbers, so it runs only once the types are right.
    # The rate first, then the EOS key, so a cell wrong in both reports both.
    found = _sampling_problems(cell) or (_rate_problems(cell) + _eos_problems(cell))
    found += _conf_scale_problems(cell, registry)
    problems = [f"{cell.run_id}: {p}" for p in found]
    if cell.model not in registry:
        problems.append(f"{cell.run_id}: model {cell.model!r} is not in configs/models.yaml")
    try:  # an adapter key: the files on disk must still hash to the registry fingerprint
        verify_adapter_entry(cell.model, registry=registry)
    except AdapterError as err:
        problems.append(f"{cell.run_id}: {err}")
    profile = PROFILES.get(cell.model)
    if profile is not None and profile.autoregressive != (cell.rate_kind == AR_KIND):
        problems.append(
            f"{cell.run_id}: rate kind {cell.rate_kind!r} does not fit {cell.model} "
            f"({'an autoregressive' if profile.autoregressive else 'a diffusion'} model: "
            f"{'use' if profile.autoregressive else 'not'} rate kind {AR_KIND!r})"
        )
    if not RUN_ID_PATTERN.fullmatch(cell.run_id) or ".." in cell.run_id:
        problems.append(f"{cell.run_id}: not a valid run id for the trace API")
    if cell.limit is not None and cell.limit > n_items:
        problems.append(f"{cell.run_id}: limit {cell.limit} exceeds the {n_items} dataset items")
    existing = _existing_run_problem(cell, run_dir)
    if existing:
        problems.append(existing)
    return problems


def plan(
    spec: ExperimentSpec,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    check_prompts: bool = False,
    tokenizer_loader: TokenizerLoader | None = None,
) -> Plan:
    runs_dir = Path(runs_dir)
    registry = load_registry()
    cells = expand(spec)
    problems = _dataset_problems(spec)
    if spec.dtype != "auto" and spec.dtype not in DTYPES:
        problems.append(f"dtype must be auto or one of {', '.join(DTYPES)}, got {spec.dtype!r}")
    for run_id, count in Counter(c.run_id for c in cells).items():
        if count > 1:
            problems.append(f"{run_id}: {count} cells share this run id (add a `tag`)")
    staged = []
    for cell in cells:
        run_dir = runs_dir / cell.run_id
        problems += _cell_problems(cell, run_dir, registry, len(spec.items))
        items = select_items(spec.items, cell.limit)
        ok = _existing_run_problem(cell, run_dir) is None
        done = (done_ids(run_dir) & {i.id for i in items}) if ok else set()
        staged.append((cell, run_dir, items, done))

    problems += derive_problems(cells)
    problems += batch_problems(spec, cells, runs_dir, use_tokenizer=False)
    if check_prompts and not problems:
        problems += prompt_problems(spec, cells, tokenizer_loader)
        problems += derived_prompt_problems(spec, cells, tokenizer_loader)
        problems += batch_problems(spec, cells, runs_dir, tokenizer_loader, use_tokenizer=True)

    measured = measured_wall_times(runs_dir)
    planned = []
    for cell, run_dir, items, done in staged:
        key = cell_setting_key(cell)
        times = measured.get(key, []) if key is not None else []
        if is_derived(cell):
            s_per_sample, source = 0.0, "derived"
        elif times:
            s_per_sample, source = statistics.median(times), "measured"
        elif cell.rate_kind == AR_KIND and resolve_base(cell.model) not in FALLBACK_S_PER_SAMPLE:
            s_per_sample, source = None, "unmeasured"
        else:
            s_per_sample, source = fallback_s_per_sample(cell), "fallback"
        planned.append(
            PlannedCell(
                cell=cell,
                run_dir=run_dir,
                items=items,
                done=len(done),
                group_key=group_key(cell),
                s_per_sample=s_per_sample,
                estimate_source=source,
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
        f"sha256 {spec.dataset_sha[:12]}"
        + ("" if spec.langs is None else f", langs {','.join(spec.langs)}"),
        f"{'cell_id':<12}  {'done':>9}  {'s/sample':>8}  {'source':<10}  run_id",
    ]
    for c in p.cells:
        rate = "       -" if c.s_per_sample is None else f"{c.s_per_sample:>8.1f}"
        note = eos_note(c.cell)
        if c.cell.config.engine == ENGINE_BATCHED:
            batch = f"batch={c.cell.config.batch_size}"
            note = batch if note is None else f"{note}  {batch}"
        if (c.run_dir / "oom.json").is_file():
            note = "OOM (oom.json)" if note is None else f"{note}  OOM (oom.json)"
        lines.append(
            f"{c.cell.cell_id:<12}  {c.done:>4}/{c.total:<4}  {rate}  "
            f"{c.estimate_source:<10}  {c.run_id}" + (f"  {note}" if note else "")
        )
    n_loads = len({c.group_key for c in p.cells if c.remaining})
    lines.append(
        f"cells {len(p.cells)}, model loads {n_loads}, samples left {p.remaining}, "
        f"estimated {p.hours:.2f} h [hypothesis: fallback constants are rough extrapolations]"
    )
    if any(c.cell.config.engine in BATCH_ENGINES and c.cell.config.batch_size > 1 for c in p.cells):
        lines.append(SESSION_LIMIT_NOTE)
    if p.unmeasured:
        lines.append(
            f"{len(p.unmeasured)} AR cell(s) unmeasured: no finished run to estimate from, so "
            "their hours are not in the total"
        )
    if p.problems:
        lines.append(f"{len(p.problems)} problem(s):")
        lines += [f"  - {problem}" for problem in p.problems]
    else:
        lines.append("no problems")
    return lines
