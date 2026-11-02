"""Score stored outputs with lm-evaluation-harness task definitions (a "replay" model).

`ReplayLM` is an lm-eval `LM` whose `generate_until` returns the output we already stored for
each request instead of generating. Requests are matched by `(task_name, doc_id)`, never by the
rendered prompt: our models apply their own chat templates, and the score of a generate_until
task depends only on the doc and the response (filters + metrics), not on the prompt.
`score_outputs` loads the task (optionally pinned to a dataset revision), selects the docs we
have outputs for, runs `lm_eval.simple_evaluate` with the replay model and returns one row per
item with lm-eval's per-sample metric values, for a paired bootstrap.

Input contract: the caller passes text already cut at the first end-of-text token (the project
rule, same for dLLM and AR). lm-eval's `until` stop strings are applied only with
`apply_until=True`; every row reports which stop string it contains either way (`stop_cut`).
Research note: vault/10-research/investigations/2026-11-02-lm-eval-replay.md.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from typing import Any

from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

LM_EVAL_VERSION = "0.4.13"
REPLAY_MODEL_NAME = "dllm-planners-replay"

# (task_name, doc_id, doc) -> our dataset item id
DocKey = Callable[[str, int, Mapping[str, Any]], str]

_SHA = re.compile(r"[0-9a-f]{40}")


@register_model(REPLAY_MODEL_NAME)
class ReplayLM(LM):
    """Serves stored responses keyed by (task_name, doc_id); generates nothing."""

    def __init__(self, responses: Mapping[tuple[str, int], str]) -> None:
        super().__init__()
        self._responses = dict(responses)

    def generate_until(self, requests, disable_tqdm: bool = False) -> list[str]:
        out = []
        for req in requests:
            key = (req.task_name, req.doc_id)
            if key not in self._responses:
                raise KeyError(f"no stored output for task {req.task_name!r} doc_id {req.doc_id}")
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
    doc_id: int
    response: str  # the text the filters saw
    stop_cut: str | None  # earliest lm-eval `until` string in the input (cut only with apply_until)
    scores: dict[str, Any]  # "metric,filter" -> lm-eval's per-sample value
    extracted: dict[str, Any]  # filter -> filtered response ("[invalid]" when nothing matched)
    doc: dict[str, Any]  # lm-eval's doc (e.g. IFEval instruction_id_list, MMLU-ProX category)


def cut_at_stops(text: str, stops: Sequence[str]) -> tuple[str, str | None]:
    """Text before the earliest stop string, and that string (None when no stop occurs)."""
    best: tuple[int, str] | None = None
    for stop in stops:
        if not stop:
            continue
        pos = text.find(stop)
        if pos >= 0 and (best is None or pos < best[0]):
            best = (pos, stop)
    if best is None:
        return text, None
    return text[: best[0]], best[1]


def pinned_spec(task_names: Sequence[str], revision: str, group: str = "pinned") -> dict:
    """An inline lm-eval group that loads each registered leaf task with its full YAML and
    `dataset_kwargs.revision` overridden. Pass leaf tasks, not groups: overriding a group (e.g.
    `mmlu_prox_lite_es`) renames its subtasks to the group name in lm-eval 0.4.13."""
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


def load_tasks(
    tasks: str | Mapping[str, Any] | Sequence[str],
    *,
    revision: str | None = None,
    task_manager=None,
) -> dict[str, Any]:
    """Leaf lm-eval Task objects by name. `tasks` is a registered task name, a list of them, or
    an inline task config dict; `revision` (registered names only) pins the dataset."""
    tm = task_manager or default_task_manager()
    if isinstance(tasks, Mapping):
        if revision is not None:
            raise ValueError("pin the revision inside an inline config (dataset_kwargs)")
        specs: list[Any] = [dict(tasks)]
    else:
        names = [tasks] if isinstance(tasks, str) else list(tasks)
        specs = [pinned_spec(names, revision)] if revision is not None else names
    return dict(tm.load(specs)["tasks"])


def score_outputs(
    tasks: str | Mapping[str, Any] | Sequence[str],
    outputs: Mapping[str, str],
    *,
    key: DocKey,
    revision: str | None = None,
    apply_until: bool = False,
    task_manager=None,
) -> list[ItemScore]:
    """Per-item lm-eval scores for `outputs` (our item id -> output text cut at the first EOS).

    `key(task_name, doc_id, doc)` maps every test doc of the task(s) to our item id; only docs
    whose id is in `outputs` are scored. An output whose id matches no doc, or two docs mapping
    to one id, is an error. Rows come in task order, then doc_id order."""
    import lm_eval

    _check_version()
    tm = task_manager or default_task_manager()
    loaded = load_tasks(tasks, revision=revision, task_manager=tm)

    # Under `samples=`, lm-eval 0.4.13 gives the request for the k-th selected doc (ascending
    # original order) doc_id k, while the logged sample keeps the original doc_id. So replay
    # keys are positions, rows are keyed by the original doc_id, and every logged doc is checked
    # against the doc we selected.
    responses: dict[tuple[str, int], str] = {}  # (task, position) -> text served
    meta: dict[tuple[str, int], tuple[str, str, str | None]] = {}  # (task, doc_id) -> ...
    selected: dict[str, list[int]] = {}
    owner: dict[str, tuple[str, int]] = {}
    for name, task in loaded.items():
        stops = list((task.config.generation_kwargs or {}).get("until") or [])
        for doc_id, doc in enumerate(task.eval_docs):
            item_id = key(name, doc_id, doc)
            if item_id in owner:
                raise ValueError(
                    f"{owner[item_id]} and {(name, doc_id)} map to the same item id {item_id!r}"
                )
            owner[item_id] = (name, doc_id)
            if item_id not in outputs:
                continue
            cut, stop = cut_at_stops(outputs[item_id], stops)
            position = len(selected.setdefault(name, []))
            selected[name].append(doc_id)
            text = cut if apply_until else outputs[item_id]
            responses[(name, position)] = text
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
    result = lm_eval.simple_evaluate(
        model=ReplayLM(responses),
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
