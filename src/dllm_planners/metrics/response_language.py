"""The language a dataset item explicitly asks the answer to be in, for `language_fidelity@1`.

Only IFEval and IFEval_es carry it: an instruction `language:response_language` (IFEval_es:
`es:language:response_language`) whose kwargs give `language` (an ISO 639-1 code). The docs are
read through lm-eval (`scoring.lm_eval_replay.load_tasks`), by the item's `task` and `doc_id`,
at the dataset revision written in the item's `source` ("<repo>@<sha>:<file>"), and each doc's
prompt is checked against the item text. In `datasets/ifeval-v1.jsonl` 62 of 1,082 items ask
for another language than their own (31 en, 31 es; none asks for its own) [measured:
2026-11-02, by this code's rule and by an independent probe]. Other items are not checked:
`(None, None)`."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

IFEVAL_TASKS = ("ifeval", "ifeval_es")
SOURCE = "ifeval_doc"
RESPONSE_LANGUAGE = ("language", "response_language")
_SOURCE_RE = re.compile(r"^[^@\s]+@(?P<rev>[0-9a-f]{40})(?::|$)")

# (language or None, source or None)
Requested = tuple[str | None, str | None]
# (task, revision) -> the task's eval docs, indexable by doc_id
DocLoader = Callable[[str, str], Sequence[Mapping[str, Any]]]


def lm_eval_docs(task: str, revision: str) -> Sequence[Mapping[str, Any]]:
    from dllm_planners.scoring.lm_eval_replay import load_tasks

    return list(load_tasks(task, revision=revision)[task].eval_docs)


def requested_language(doc: Mapping[str, Any]) -> str | None:
    """The `language` kwarg of the doc's response-language instruction, or None."""
    for iid, kwargs in zip(doc["instruction_id_list"], doc["kwargs"], strict=True):
        parts = iid.split(":")
        if tuple(parts[-2:]) == RESPONSE_LANGUAGE:
            return (kwargs or {}).get("language")
    return None


def source_revision(source: str) -> str:
    m = _SOURCE_RE.match(source)
    if not m:
        raise ValueError(f"cannot read a dataset revision from source {source!r}")
    return m.group("rev")


def requested_languages(
    items: Iterable[Any], *, doc_loader: DocLoader | None = None
) -> dict[str, Requested]:
    """{item id: (requested language or None, source)} for every IFEval / IFEval_es item."""
    load = doc_loader or lm_eval_docs
    cache: dict[tuple[str, str], Sequence[Mapping[str, Any]]] = {}
    out: dict[str, Requested] = {}
    for item in items:
        if item.task not in IFEVAL_TASKS:
            continue
        if item.doc_id is None:
            raise ValueError(f"{item.id}: an {item.task} item without doc_id")
        key = (item.task, source_revision(item.source))
        if key not in cache:
            try:
                cache[key] = load(*key)
            except Exception as err:  # datasets / lm-eval errors, RevisionMismatchError, ...
                raise OSError(
                    f"cannot read the {item.task} docs at {key[1]} (needed for requested_lang; "
                    f"the HF datasets cache or the network): {err}"
                ) from err
        doc = cache[key][item.doc_id]
        if doc.get("prompt", "").strip() != item.text.strip():
            raise ValueError(f"{item.id}: lm-eval doc {item.task}[{item.doc_id}] has another text")
        out[item.id] = (requested_language(doc), SOURCE)
    return out
