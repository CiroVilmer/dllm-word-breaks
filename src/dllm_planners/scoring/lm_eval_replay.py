"""Score stored outputs with lm-evaluation-harness task definitions (a "replay" model).

`ReplayLM` is an lm-eval `LM` whose `generate_until` returns the output we already stored for
each request instead of generating. Requests are matched by task and selected doc (and checked
against the doc we expect), never by the rendered prompt: our models apply their own chat
templates, and the score of a generate_until task depends only on the doc and the response
(filters + metrics), not on the prompt. `score_outputs` loads the task pinned to a dataset
revision (and checks the data really comes from that revision), selects the docs we have
outputs for, runs `lm_eval.simple_evaluate` with the replay model and returns one row per item
with lm-eval's per-sample metric values, for a paired bootstrap.

Entry points:
- `score_results(tasks, samples, ...)`: from `result.json` + manifest pairs. Applies the project
  rule (cut before the first stop token, `metrics.words.cut_at_stop`, same for dLLM and AR), so
  the stop-token string never reaches the filters.
- `score_outputs(tasks, outputs, ...)`: from text that already follows that rule.
lm-eval's `until` stop strings are applied only with `apply_until=True` (lm-eval's own
`postprocess_generated_text`); every row reports which `until` string occurs (`stop_cut`).

Side effects: `simple_evaluate` reseeds Python, numpy and torch globally, and this module seeds
langdetect globally (IFEval). Never call it inside a decode process. lm-eval's environment
report (`add_env_info`, ~9 s of subprocesses per call, nothing we read) is skipped.

IFEval_es (`ifeval_es`) needs spaCy with `es_core_news_sm`, `xx_sent_ud_sm` and `ca_core_news_sm`
(lm-eval's multilingual registry imports the Catalan checkers too) and `iso639-lang` (`from iso639
import Lang`), all in the `scoring` group; every model is a pip wheel, so it runs offline. Its
instruction ids carry a language prefix (`es:language:response_language`): `instruction_kind`
and `ifeval_instructions` strip it, e.g. to drop `language:*` / `length_constraints:*`.
Research note: vault/10-research/investigations/2026-11-02-lm-eval-replay.md.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Any

from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

LM_EVAL_VERSION = "0.4.13"
REPLAY_MODEL_NAME = "dllm-planners-replay"

# (task_name, doc_id, doc) -> our dataset item id
DocKey = Callable[[str, int, Mapping[str, Any]], str]

# Tasks this module refuses, with the reason (none today; ifeval_es was here until its
# dependencies were approved on 2026-11-02).
UNSUPPORTED_TASKS: dict[str, str] = {}

# IFEval / IFEval_es per-instruction metrics (one bool per entry of the doc's instruction_id_list)
IFEVAL_INST_METRICS = ("inst_level_strict_acc", "inst_level_loose_acc")

_SHA = re.compile(r"[0-9a-f]{40}")


class RevisionMismatchError(RuntimeError):
    """The loaded dataset does not come from the requested revision (datasets falls back to the
    latest cached revision on any Hub error, offline mode included)."""


@register_model(REPLAY_MODEL_NAME)
class ReplayLM(LM):
    """Serves stored responses keyed by (task_name, request doc_id); generates nothing. With
    `expected_docs` (same keys), each request's doc must equal the expected one."""

    def __init__(
        self,
        responses: Mapping[tuple[str, int], str],
        expected_docs: Mapping[tuple[str, int], Mapping[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        self._responses = dict(responses)
        self._expected = dict(expected_docs) if expected_docs is not None else None

    def generate_until(self, requests, disable_tqdm: bool = False) -> list[str]:
        out = []
        for req in requests:
            key = (req.task_name, req.doc_id)
            if key not in self._responses:
                raise KeyError(f"no stored output for task {req.task_name!r} doc_id {req.doc_id}")
            if self._expected is not None and req.doc != self._expected[key]:
                raise RuntimeError(
                    f"task {req.task_name!r} request doc_id {req.doc_id} carries another doc "
                    "than the one selected for it: replay alignment broken"
                )
            out.append(self._responses[key])
        return out

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("the replay model only serves generate_until tasks")

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("the replay model only serves generate_until tasks")


@dataclass(frozen=True)
class ItemScore:
    item_id: str
    task: str
    doc_id: int  # index in the task's eval docs at the pinned revision
    response: str  # the text the filters saw
    stop_cut: str | None  # earliest lm-eval `until` string in the input (cut only with apply_until)
    scores: dict[str, Any]  # "metric,filter" -> lm-eval's per-sample value
    extracted: dict[str, Any]  # filter -> filtered response ("[invalid]" when nothing matched)
    doc: dict[str, Any]  # lm-eval's doc (e.g. IFEval instruction_id_list, MMLU-ProX category)
    revision: str | None = None  # dataset revision the doc was loaded from (None: inline data)


def _until_list(until: str | Sequence[str] | None) -> list[str]:
    """`until` as a list, the way lm-eval normalises it (models/utils.py handle_stop_sequences)."""
    if until is None:
        return []
    if isinstance(until, str):
        return [until]
    return list(until)


def cut_at_until(text: str, until: str | Sequence[str] | None) -> tuple[str, str | None]:
    """Text before the earliest lm-eval `until` string, and that string (None if none occurs).
    String-level; not the project's stop-token rule (that is `metrics.words.cut_at_stop`)."""
    best: tuple[int, str] | None = None
    for stop in _until_list(until):
        if not stop:
            continue
        pos = text.find(stop)
        if pos >= 0 and (best is None or pos < best[0]):
            best = (pos, stop)
    if best is None:
        return text, None
    return text[: best[0]], best[1]


cut_at_stops = cut_at_until  # deprecated alias (first version of this module)


def scoring_text(result: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    """The output text of one `result.json` under the project rule: everything before the first
    stop token of the run (`manifest.model.stop_ids`), the stop token itself excluded."""
    from dllm_planners.metrics.words import cut_at_stop

    _, text = cut_at_stop(result, set(manifest["model"]["stop_ids"]))
    return text


def pinned_spec(task_names: Sequence[str], revision: str, group: str = "pinned") -> dict:
    """An inline lm-eval group that loads each registered leaf task with its full YAML and
    `dataset_kwargs.revision` overridden. Pass leaf tasks, not groups or tags: overriding a group
    (e.g. `mmlu_prox_lite_es`) renames its subtasks to the group name in lm-eval 0.4.13
    (`load_tasks` refuses them)."""
    if not _SHA.fullmatch(revision):
        raise ValueError(f"revision must be a 40-character commit SHA, got {revision!r}")
    return {
        "group": group,
        "task": [{"task": name, "dataset_kwargs": {"revision": revision}} for name in task_names],
    }


@lru_cache(maxsize=1)
def default_task_manager():
    """One TaskManager per process: building its index of every task YAML takes ~10 s."""
    from lm_eval.tasks import TaskManager

    return TaskManager()


def _check_version() -> None:
    installed = version("lm-eval")
    if installed != LM_EVAL_VERSION:
        raise RuntimeError(f"lm-eval {LM_EVAL_VERSION} required, {installed} installed")


def leaf_tasks(name: str, task_manager=None) -> list[str]:
    """The leaf task names of a registered task, group or tag (a task is its own leaf)."""
    tm = task_manager or default_task_manager()
    entry = tm.task_index.get(name)
    if entry is None:
        raise KeyError(f"{name!r} is not a registered lm-eval task, group or tag")
    if name in tm.all_tags:
        members: Iterable[Any] = sorted(entry.tags)
    elif name in tm.all_groups:
        members = (entry.cfg or {}).get("task", [])
    else:
        return [name]
    leaves: list[str] = []
    for member in members:
        sub = member if isinstance(member, str) else member.get("task")
        if not isinstance(sub, str):
            raise ValueError(f"group {name!r} has an inline member; list its leaves by hand")
        leaves.extend(leaf_tasks(sub, tm))
    return leaves


def loaded_revision(task) -> str:
    """The dataset revision a loaded lm-eval task's data comes from, read from its Arrow cache
    path (`.../<config>/<version>/<commit sha>/*.arrow`, datasets 5.0.1)."""
    files = [c["filename"] for split in task.dataset.values() for c in split.cache_files]
    if not files:
        raise RevisionMismatchError(
            f"{task.config.task}: dataset has no cache files, its revision cannot be checked"
        )
    revisions = {Path(f).parent.name for f in files}
    if len(revisions) != 1:
        raise RevisionMismatchError(f"{task.config.task}: data from several revisions {revisions}")
    return revisions.pop()


def _check_revision(task, revision: str) -> None:
    got = loaded_revision(task)
    if got != revision:
        raise RevisionMismatchError(
            f"{task.config.task}: requested dataset revision {revision} but the loaded data comes "
            f"from {got} (datasets fell back to a cached revision, e.g. offline or a Hub error)"
        )


def load_tasks(
    tasks: str | Mapping[str, Any] | Sequence[str],
    *,
    revision: str | None = None,
    task_manager=None,
) -> dict[str, Any]:
    """Leaf lm-eval Task objects by name. `tasks` is a registered leaf task name, a list of them,
    or an inline task config dict. With `revision` (registered names only) each leaf is pinned to
    that dataset revision and the loaded data is checked to come from it; groups and tags are
    refused then (list their leaves, see `leaf_tasks`). An inline config that sets
    `dataset_kwargs.revision` is checked the same way."""
    if isinstance(tasks, Mapping):
        if revision is not None:
            raise ValueError("pin the revision inside an inline config (dataset_kwargs)")
        tm = task_manager or default_task_manager()
        expected = (tasks.get("dataset_kwargs") or {}).get("revision")
        loaded = dict(tm.load([dict(tasks)])["tasks"])
        if expected is not None:
            for task in loaded.values():
                _check_revision(task, expected)
        return loaded
    names = [tasks] if isinstance(tasks, str) else list(tasks)
    for name in names:
        if name in UNSUPPORTED_TASKS:
            raise NotImplementedError(UNSUPPORTED_TASKS[name])
    tm = task_manager or default_task_manager()
    if revision is None:
        return dict(tm.load(names)["tasks"])
    not_leaves = [n for n in names if n in tm.all_groups or n in tm.all_tags]
    if not_leaves:
        detail = "; ".join(f"{n}: {leaf_tasks(n, tm)}" for n in not_leaves)
        raise ValueError(f"pinning a revision needs leaf task names, not groups/tags ({detail})")
    loaded = dict(tm.load([pinned_spec(names, revision)])["tasks"])
    if sorted(loaded) != sorted(set(names)):
        raise ValueError(
            f"asked for leaf tasks {sorted(set(names))}, lm-eval loaded {sorted(loaded)}"
        )
    for task in loaded.values():
        _check_revision(task, revision)
    return loaded


@contextmanager
def _without_env_report():
    """`simple_evaluate` ends with `add_env_info` (torch's collect_env: ~9 s of subprocesses on
    Windows); its output is not used here. Swap it for a no-op during the call."""
    import lm_eval.evaluator as ev

    original = ev.add_env_info
    ev.add_env_info = lambda results: None
    try:
        yield
    finally:
        ev.add_env_info = original


def score_outputs(
    tasks: str | Mapping[str, Any] | Sequence[str],
    outputs: Mapping[str, str],
    *,
    key: DocKey,
    revision: str | None = None,
    apply_until: bool = False,
    task_manager=None,
) -> list[ItemScore]:
    """Per-item lm-eval scores for `outputs` (our item id -> output text already cut before the
    first stop token; from traces use `score_results`, which does that cut).

    `revision` (a commit SHA) is required for registered task names; only an inline config
    (local data) may omit it. `key(task_name, doc_id, doc)` maps every test doc of the task(s) to
    our item id; only docs whose id is in `outputs` are scored. An output whose id matches no
    doc, or two docs mapping to one id, is an error. Rows come in task order, then doc_id order."""
    import lm_eval
    from lm_eval.models.utils import postprocess_generated_text

    _check_version()
    if revision is None and not isinstance(tasks, Mapping):
        raise ValueError("revision is required: pass the frozen dataset commit SHA")
    tm = task_manager or default_task_manager()
    loaded = load_tasks(tasks, revision=revision, task_manager=tm)
    row_revision = revision
    if isinstance(tasks, Mapping):
        row_revision = (tasks.get("dataset_kwargs") or {}).get("revision")

    # Under `samples=`, lm-eval 0.4.13 iterates the selected docs in ascending original order
    # (`task.py` doc_iterator: `enumerate(x for i, x in enumerate(eval_docs) if i in samples)`)
    # and gives the request of the k-th one doc_id k, while the logged sample keeps the original
    # doc_id. Precondition: `selected` lists are sorted and unique, which this loop guarantees.
    # Replay keys are positions, ReplayLM checks each request's doc, rows are keyed by the
    # original doc_id and each logged doc is checked again.
    responses: dict[tuple[str, int], str] = {}  # (task, position) -> text served
    expected_docs: dict[tuple[str, int], Any] = {}  # (task, position) -> doc
    meta: dict[tuple[str, int], tuple[str, str, str | None]] = {}  # (task, doc_id) -> ...
    selected: dict[str, list[int]] = {}
    owner: dict[str, tuple[str, int]] = {}
    for name, task in loaded.items():
        until = _until_list((task.config.generation_kwargs or {}).get("until"))
        for doc_id, doc in enumerate(task.eval_docs):
            item_id = key(name, doc_id, doc)
            if item_id in owner:
                raise ValueError(
                    f"{owner[item_id]} and {(name, doc_id)} map to the same item id {item_id!r}"
                )
            owner[item_id] = (name, doc_id)
            if item_id not in outputs:
                continue
            raw = outputs[item_id]
            _, stop = cut_at_until(raw, until)
            text = postprocess_generated_text(raw, until, None) if apply_until else raw
            position = len(selected.setdefault(name, []))
            selected[name].append(doc_id)
            responses[(name, position)] = text
            expected_docs[(name, position)] = doc
            meta[(name, doc_id)] = (item_id, text, stop)
    unknown = sorted(set(outputs) - set(owner))
    if unknown:
        raise ValueError(f"outputs for ids that match no doc: {unknown[:10]}")
    if not selected:
        return []

    # IFEval's `language:response_language` checks call langdetect, which is random unless
    # seeded (langdetect README); lm-eval 0.4.13 does not seed it.
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    with _without_env_report():
        result = lm_eval.simple_evaluate(
            model=ReplayLM(responses, expected_docs),
            tasks=[loaded[name] for name in selected],
            samples=selected,
            num_fewshot=0,  # the prompt does not change the score; skip few-shot sampling
            log_samples=True,
            bootstrap_iters=0,
            apply_chat_template=False,
            task_manager=tm,
        )

    rows: dict[tuple[str, int], ItemScore] = {}
    for name in selected:
        metric_names = [m["metric"] for m in loaded[name].config.metric_list or []]
        docs = loaded[name].eval_docs
        for sample in result["samples"][name]:
            doc_id = sample["doc_id"]
            doc_key = (name, doc_id)
            item_id, text, stop = meta[doc_key]
            if sample["doc"] != docs[doc_id]:
                raise RuntimeError(f"{name}: logged doc of {item_id!r} is not doc {doc_id}")
            row = rows.setdefault(
                doc_key,
                ItemScore(
                    item_id=item_id,
                    task=name,
                    doc_id=doc_id,
                    response=text,
                    stop_cut=stop,
                    scores={},
                    extracted={},
                    doc=docs[doc_id],
                    revision=row_revision,
                ),
            )
            flt = sample["filter"]
            for metric in metric_names:
                if metric in sample:
                    row.scores[f"{metric},{flt}"] = sample[metric]
            resp = sample["filtered_resps"]
            row.extracted[flt] = resp[0] if isinstance(resp, list) and len(resp) == 1 else resp
    missing = sorted(set(meta) - set(rows))
    if missing:
        raise RuntimeError(f"lm-eval logged no sample for {missing[:10]}")
    return [rows[k] for name in selected for k in sorted(k for k in rows if k[0] == name)]


def score_results(
    tasks: str | Mapping[str, Any] | Sequence[str],
    samples: Iterable[tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    key: DocKey,
    revision: str | None = None,
    apply_until: bool = False,
    task_manager=None,
    item_id: Callable[[Mapping[str, Any]], str] | None = None,
) -> list[ItemScore]:
    """`score_outputs` over (`result.json`, manifest) pairs: each output is cut before the first
    stop token of its run (`scoring_text`). The item id is the result's `sample_id` (our dataset
    item id) unless `item_id(result)` says otherwise. Every result needs `char_span` on its
    tokens (old traces: `metrics.broken_words.ensure_char_spans`)."""
    outputs: dict[str, str] = {}
    for result, manifest in samples:
        sid = item_id(result) if item_id is not None else result["sample_id"]
        if sid in outputs:
            raise ValueError(f"two results for item {sid!r}")
        outputs[sid] = scoring_text(result, manifest)
    return score_outputs(
        tasks,
        outputs,
        key=key,
        revision=revision,
        apply_until=apply_until,
        task_manager=task_manager,
    )


def instruction_kind(instruction_id: str) -> str:
    """The family of an IFEval instruction id, without IFEval_es's language prefix:
    `es:length_constraints:number_words` and `length_constraints:number_words` both give
    `length_constraints`."""
    parts = instruction_id.split(":")
    if len(parts) == 3:
        parts = parts[1:]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"not an IFEval instruction id: {instruction_id!r}")
    return parts[0]


def ifeval_instructions(
    row: ItemScore, *, exclude_kinds: Iterable[str] = (), filter_name: str = "none"
) -> list[tuple[str, bool, bool]]:
    """(instruction id, strict, loose) for each instruction of an IFEval / IFEval_es row, in the
    doc's order, without the instructions whose `instruction_kind` is in `exclude_kinds` (e.g.
    `("language", "length_constraints")`). The prompt-level score of the kept subset is
    `all(...)` over it; an empty list means no instruction is left."""
    ids = row.doc["instruction_id_list"]
    strict, loose = (row.scores[f"{m},{filter_name}"] for m in IFEVAL_INST_METRICS)
    if not (len(ids) == len(strict) == len(loose)):
        raise ValueError(f"{row.item_id}: {len(ids)} instructions but {len(strict)} scores")
    drop = set(exclude_kinds)
    return [
        (iid, bool(s), bool(lo))
        for iid, s, lo in zip(ids, strict, loose, strict=True)
        if instruction_kind(iid) not in drop
    ]


__all__ = [
    "IFEVAL_INST_METRICS",
    "LM_EVAL_VERSION",
    "REPLAY_MODEL_NAME",
    "UNSUPPORTED_TASKS",
    "DocKey",
    "ItemScore",
    "ReplayLM",
    "RevisionMismatchError",
    "cut_at_stops",
    "cut_at_until",
    "default_task_manager",
    "ifeval_instructions",
    "instruction_kind",
    "leaf_tasks",
    "load_tasks",
    "loaded_revision",
    "pinned_spec",
    "score_outputs",
    "score_results",
    "scoring_text",
]
