"""Task quality of one bench cell's samples, per item, for the results rows (`analysis/items.py`).

Routing per dataset item (`data/schema.py`):
- `task` set: lm-eval 0.4.13 through the replay model (`scoring.lm_eval_replay.score_results`),
  one call per task, with the doc key built from the items' `(task, doc_id)`;
- no `task` but a `reference` (FLORES+): chrF++ (`scoring.flores`);
- neither: no scorer (null quality, status `no_scorer`).
A task the replay refuses (`lm_eval_replay.UNSUPPORTED_TASKS`, empty since IFEval_es became
scorable) gives null quality with status `unsupported` and the reason, never a zero.

Primary and secondary metric per benchmark: decisions/02 §1.1 (decided). The MMLU-ProX secondary
(a case-insensitive regex symmetric across languages) is not built: null. IFEval
instruction-level counts are stored as (followed, instructions) so the contrast pools them, and
again without the `language:*` and `length_constraints:*` instructions (`CORE_EXCLUDED_KINDS`,
the es-en sensitivity decided in 02 §1.1), with the prompt-level scores of that subset and two
flags; instruction kinds come from `lm_eval_replay.instruction_kind` (IFEval_es's `es:` prefix
stripped).

The dataset revision of a registered task is read from `DatasetItem.source` (`repo@<sha>:...`,
written by `data/benchmarks.py`); tests pass inline lm-eval task configs (`task_configs`, keyed
by `DatasetItem.task`, whose `task:` name must equal it). lm-eval is imported only when a task
item is scored; it reseeds Python, numpy and torch, so never call this in a decode process.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dllm_planners.data.schema import DatasetItem

INVALID = "[invalid]"  # lm-eval regex filter output when nothing matched
_SOURCE_SHA = re.compile(r"@([0-9a-f]{40})(?::|$)")


@dataclass(frozen=True)
class LmEvalMetrics:
    primary: str  # "metric,filter" key of ItemScore.scores
    secondary: str | None
    extract_filter: str | None  # filter whose output is the extracted answer


# decisions/02 §1.1 [decided: Ciro, 2026-11-02]
BENCHMARK_METRICS: dict[str, LmEvalMetrics] = {
    "mgsm": LmEvalMetrics(
        "exact_match,flexible-extract", "exact_match,strict-match", "flexible-extract"
    ),
    "mmluprox": LmEvalMetrics("exact_match,custom-extract", None, "custom-extract"),
    "ifeval": LmEvalMetrics("prompt_level_strict_acc,none", "prompt_level_loose_acc,none", None),
}
FLORES_METRIC = "chrf++,corpus"  # per row: the sentence statistics; the score is corpus-level

CORE_EXCLUDED_KINDS = ("language", "length_constraints")

STATUS_SCORED = "scored"
STATUS_UNSUPPORTED = "unsupported"
STATUS_NO_SCORER = "no_scorer"


@dataclass(frozen=True)
class ItemQuality:
    item_id: str
    status: str
    note: str | None = None
    scorer: str | None = None  # e.g. "lm-eval@0.4.13:mgsm_native_cot_es", "sacrebleu@2.6.0"
    revision: str | None = None  # dataset revision the scorer loaded (None: inline / FLORES)
    metric: str | None = None
    primary: float | None = None
    metric_secondary: str | None = None
    secondary: float | None = None
    extracted: str | None = None
    extraction_failed: bool | None = None
    until_hit: str | None = None  # earliest lm-eval `until` string in the scored text
    inst_n: int | None = None
    inst_strict_followed: int | None = None
    inst_loose_followed: int | None = None
    has_language_instr: bool | None = None
    has_length_instr: bool | None = None
    core_inst_n: int | None = None  # instructions left without CORE_EXCLUDED_KINDS
    core_inst_strict_followed: int | None = None
    core_inst_loose_followed: int | None = None
    core_prompt_strict: float | None = None  # all() over the kept subset; None when it is empty
    core_prompt_loose: float | None = None
    chrf_stats: tuple[int, ...] | None = None
    chrf_sentence: float | None = None
    chrf_signature: str | None = None
    newline_cut: bool | None = None
    newline_chars_dropped: int | None = None
    empty: bool | None = None


def source_revision(item: DatasetItem) -> str | None:
    """The dataset commit SHA inside `item.source` (`repo@<sha>:...`), or None."""
    match = _SOURCE_SHA.search(item.source)
    return match.group(1) if match else None


def _doc_key(items: Sequence[DatasetItem]):
    by_doc: dict[tuple[str | None, int | None], str] = {}
    for item in items:
        if item.doc_id is None:
            raise ValueError(f"item {item.id!r} has a task but no doc_id")
        if (item.task, item.doc_id) in by_doc:
            other = by_doc[(item.task, item.doc_id)]
            raise ValueError(
                f"items {other!r} and {item.id!r} are both {item.task} doc {item.doc_id}"
            )
        by_doc[(item.task, item.doc_id)] = item.id

    def key(task: str, doc_id: int, _doc: Mapping[str, Any]) -> str:
        # every eval doc needs a unique id; docs outside our dataset get a placeholder
        return by_doc.get((task, doc_id), f"_unused:{task}:{doc_id}")

    return key


def _float(value: Any) -> float | None:
    return None if value is None else float(value)


def _from_item_score(row, metrics: LmEvalMetrics, scorer: str) -> ItemQuality:
    extracted = row.extracted.get(metrics.extract_filter) if metrics.extract_filter else None
    inst_strict = row.scores.get("inst_level_strict_acc,none")
    inst_loose = row.scores.get("inst_level_loose_acc,none")
    if metrics.primary not in row.scores:
        raise KeyError(
            f"{row.task}: lm-eval gave no {metrics.primary!r} for {row.item_id!r} "
            f"(it gave {sorted(row.scores)})"
        )
    ifeval: dict[str, Any] = {}
    if inst_strict is not None:
        from dllm_planners.scoring.lm_eval_replay import ifeval_instructions, instruction_kind

        kinds = {instruction_kind(i) for i in row.doc["instruction_id_list"]}
        core = ifeval_instructions(row, exclude_kinds=CORE_EXCLUDED_KINDS)
        ifeval = {
            "has_language_instr": "language" in kinds,
            "has_length_instr": "length_constraints" in kinds,
            "core_inst_n": len(core),
            "core_inst_strict_followed": sum(1 for _, s, _ in core if s),
            "core_inst_loose_followed": sum(1 for _, _, lo in core if lo),
            "core_prompt_strict": float(all(s for _, s, _ in core)) if core else None,
            "core_prompt_loose": float(all(lo for _, _, lo in core)) if core else None,
        }
    return ItemQuality(
        **ifeval,
        item_id=row.item_id,
        status=STATUS_SCORED,
        scorer=scorer,
        revision=row.revision,
        metric=metrics.primary,
        primary=_float(row.scores[metrics.primary]),
        metric_secondary=metrics.secondary,
        secondary=_float(row.scores.get(metrics.secondary)) if metrics.secondary else None,
        extracted=None if extracted is None else str(extracted),
        extraction_failed=None if metrics.extract_filter is None else extracted == INVALID,
        until_hit=row.stop_cut,
        inst_n=None if inst_strict is None else len(inst_strict),
        inst_strict_followed=None if inst_strict is None else sum(map(bool, inst_strict)),
        inst_loose_followed=None if inst_loose is None else sum(map(bool, inst_loose)),
    )


def score_cell(
    items: Mapping[str, DatasetItem],
    samples: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    benchmark: str,
    *,
    task_configs: Mapping[str, Mapping[str, Any]] | None = None,
    task_manager=None,
) -> dict[str, ItemQuality]:
    """Quality of every sample of ONE cell (item ids are unique within a run), keyed by item id.
    Every sample's `sample_id` must be a dataset item."""
    by_task: dict[str, list] = {}
    flores: list = []
    out: dict[str, ItemQuality] = {}
    for result, manifest in samples:
        sid = result["sample_id"]
        if sid not in items:
            raise KeyError(f"sample {sid!r} is not an item of the dataset")
        item = items[sid]
        if item.task is not None:
            by_task.setdefault(item.task, []).append((result, manifest))
        elif item.reference is not None:
            flores.append((result, manifest))
        else:
            out[sid] = ItemQuality(
                sid, STATUS_NO_SCORER, note="item has neither task nor reference"
            )
    if by_task:
        out.update(_score_lm_eval(items, by_task, benchmark, task_configs, task_manager))
    if flores:
        out.update(_score_flores(items, flores))
    return out


def _score_lm_eval(items, by_task, benchmark, task_configs, task_manager):
    """One replay call per inline config, and one per dataset revision for registered tasks
    (MMLU-ProX's 28 leaf tasks of a cell, 14 per language at one revision, go through a single
    lm-eval pass)."""
    from dllm_planners.scoring.lm_eval_replay import (
        LM_EVAL_VERSION,
        UNSUPPORTED_TASKS,
        score_results,
    )

    if benchmark not in BENCHMARK_METRICS:
        known = sorted(BENCHMARK_METRICS)
        raise ValueError(f"no lm-eval metrics for benchmark {benchmark!r}: {known}")
    metrics = BENCHMARK_METRICS[benchmark]
    out: dict[str, ItemQuality] = {}
    calls: list[tuple[Any, str | None, list[str], list]] = []  # (tasks, revision, names, samples)
    registered: dict[str, tuple[list[str], list]] = {}  # revision -> (task names, samples)
    for task, samples in sorted(by_task.items()):
        if task in UNSUPPORTED_TASKS:
            for result, _ in samples:
                sid = result["sample_id"]
                out[sid] = ItemQuality(sid, STATUS_UNSUPPORTED, note=UNSUPPORTED_TASKS[task])
            continue
        config = (task_configs or {}).get(task)
        if config is not None:
            if config.get("task") != task:
                raise ValueError(f"inline config for {task!r} names task {config.get('task')!r}")
            calls.append((config, None, [task], samples))
            continue
        revisions = {source_revision(items[r["sample_id"]]) for r, _ in samples}
        if len(revisions) != 1 or None in revisions:
            raise ValueError(f"{task}: items carry no single dataset revision: {revisions}")
        names, grouped = registered.setdefault(revisions.pop(), ([], []))
        names.append(task)
        grouped.extend(samples)
    calls.extend((names, rev, names, grouped) for rev, (names, grouped) in registered.items())
    for tasks, revision, names, samples in calls:
        task_items = [i for i in items.values() if i.task in names]
        rows = score_results(
            tasks, samples, key=_doc_key(task_items), revision=revision, task_manager=task_manager
        )
        for row in rows:
            out[row.item_id] = _from_item_score(
                row, metrics, f"lm-eval@{LM_EVAL_VERSION}:{row.task}"
            )
        missing = sorted({r["sample_id"] for r, _ in samples} - {r.item_id for r in rows})
        if missing:
            raise RuntimeError(f"{names}: lm-eval returned no row for {missing[:10]}")
    return out


def _score_flores(items, samples):
    from importlib.metadata import version

    from dllm_planners.scoring.flores import score_flores

    refs = {r["sample_id"]: items[r["sample_id"]].reference for r, _ in samples}
    score = score_flores(samples, refs)
    scorer = f"sacrebleu@{version('sacrebleu')}"
    return {
        row.item_id: ItemQuality(
            item_id=row.item_id,
            status=STATUS_SCORED,
            scorer=scorer,
            metric=FLORES_METRIC,
            chrf_stats=row.chrf_stats,
            chrf_sentence=row.chrf,
            chrf_signature=score.signature,
            newline_cut=row.newline_cut,
            newline_chars_dropped=row.newline_chars_dropped,
            empty=row.empty,
        )
        for row in score.rows
    }


__all__ = [
    "BENCHMARK_METRICS",
    "CORE_EXCLUDED_KINDS",
    "FLORES_METRIC",
    "INVALID",
    "ItemQuality",
    "LmEvalMetrics",
    "STATUS_NO_SCORER",
    "STATUS_SCORED",
    "STATUS_UNSUPPORTED",
    "score_cell",
    "source_revision",
]
