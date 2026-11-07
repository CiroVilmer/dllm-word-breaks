"""A fake language identifier for `language_fidelity@1` tests: a fixed table of lines, or a vote
over two tiny word lists (no fastText, no model file)."""

from __future__ import annotations

from collections.abc import Mapping

ES_WORDS = frozenset(
    "el la los las de que y en un una por con para muy perro corre rápido parque casa tiene "
    "huevos luego más es son hoy".split()
)
EN_WORDS = frozenset(
    "the a of and in to is are dog runs very fast park house has eggs then more today".split()
)


class FakeIdentifier:
    def __init__(self, table: Mapping[str, tuple[str, float]], *, vote: bool = False) -> None:
        self.table = dict(table)
        self.vote = vote
        self.calls: list[str] = []

    @classmethod
    def by_words(cls) -> FakeIdentifier:
        return cls({}, vote=True)

    def predict(self, line: str) -> tuple[str, float]:
        if "\n" in line:
            raise ValueError("predict processes one line at a time")
        self.calls.append(line)
        if line in self.table:
            return self.table[line]
        if not self.vote:
            return "xx", 0.99
        words = line.lower().split()
        es = sum(w in ES_WORDS for w in words)
        en = sum(w in EN_WORDS for w in words)
        if es == en:
            return "xx", 0.1
        return ("es", 0.9) if es > en else ("en", 0.9)

    def info(self) -> dict[str, str]:
        return {"lid_model": "fake", "lid_sha256": "0" * 64, "lid_package": "fake"}
