"""Dataset item schema. One item is one prompt; its id becomes the trace sample_id.

`pair`, `task` and `doc_id` were added for the benchmark datasets (MGSM, IFEval, MMLU-ProX-Lite,
FLORES+; `datasets/README.md`): the key that aligns an item with its other-language twin, the
lm-eval task that scores it and its doc index in that task at the pinned revision (FLORES+: the
sentence id). They are left out of the canonical bytes while at their default
(`OMIT_WHEN_DEFAULT`), so datasets written before them keep their sha256 and cell ids.
"""

from __future__ import annotations

from dataclasses import dataclass

from dllm_planners.ids import SAMPLE_ID_PATTERN


@dataclass(frozen=True, kw_only=True)
class DatasetItem:
    id: str
    lang: str
    text: str
    source: str
    license: str
    author: str
    chat: bool = True
    system: str | None = None
    reference: str | None = None
    answer: str | None = None
    tags: tuple[str, ...] = ()
    pair: str | None = None
    task: str | None = None
    doc_id: int | None = None

    def __post_init__(self) -> None:
        if not SAMPLE_ID_PATTERN.fullmatch(self.id):
            raise ValueError(f"invalid dataset item id {self.id!r}")
        if not isinstance(self.text, str):
            raise ValueError(f"item {self.id!r}: text must be a string")
        if isinstance(self.tags, str):
            raise ValueError(f"item {self.id!r}: tags must be a list of strings, not a string")
        if not self.text.strip():
            raise ValueError(f"item {self.id!r} has empty text")
        if self.doc_id is not None and (
            not isinstance(self.doc_id, int) or isinstance(self.doc_id, bool) or self.doc_id < 0
        ):
            raise ValueError(f"item {self.id!r}: doc_id must be a non-negative int")
        if self.answer is not None and not isinstance(self.answer, str):
            raise ValueError(
                f"item {self.id!r}: answer must be a string or null, got {self.answer!r}"
                ' (store numbers as text, e.g. "18")'
            )
        for name in ("pair", "task"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"item {self.id!r}: {name} must be a non-empty string")
        object.__setattr__(self, "tags", tuple(self.tags))


# Fields added after datasets were committed: omitted from the canonical bytes at their default.
OMIT_WHEN_DEFAULT = ("pair", "task", "doc_id")
