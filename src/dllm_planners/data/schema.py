"""Dataset item schema. One item is one prompt; its id becomes the trace sample_id."""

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

    def __post_init__(self) -> None:
        if not SAMPLE_ID_PATTERN.fullmatch(self.id):
            raise ValueError(f"invalid dataset item id {self.id!r}")
        if not isinstance(self.text, str):
            raise ValueError(f"item {self.id!r}: text must be a string")
        if isinstance(self.tags, str):
            raise ValueError(f"item {self.id!r}: tags must be a list of strings, not a string")
        if not self.text.strip():
            raise ValueError(f"item {self.id!r} has empty text")
        object.__setattr__(self, "tags", tuple(self.tags))
