"""A tiny in-memory lexicon with the interface of `metrics.broken_words_v2.HunspellLexicon`, so the
v2 scorer is tested without the Hunspell dictionaries or wordfreq."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


class FakeLexicon:
    def __init__(
        self,
        hunspell: Mapping[str, Iterable[str]],
        zipf: Mapping[tuple[str, str], float] | None = None,
        prefix_words: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        self._hun = {lang: set(words) for lang, words in hunspell.items()}
        self._zipf = dict(zipf or {})
        self._prefix = {lang: tuple(sorted(set(ws))) for lang, ws in (prefix_words or {}).items()}

    def in_hunspell(self, form: str, lang: str) -> bool:
        return form in self._hun.get(lang, set())

    def zipf(self, norm: str, lang: str) -> float:
        return self._zipf.get((lang, norm), 0.0)

    def prefix_words(self, lang: str) -> tuple[str, ...]:
        return self._prefix.get(lang, ())


ES_WORDS = {
    "el", "la", "y", "de", "equipo", "ganó", "partido", "temperatura", "presión", "sube",
    "muy", "bueno", "es", "importante", "fotosíntesis", "planta", "posición", "agua", "no",
    "partícula", "una", "casa", "grande", "explica", "aire",
}  # fmt: skip
EN_WORDS = {
    "the", "team", "won", "match", "temperature", "pressure", "rises", "that", "is", "very",
    "good", "photosynthesis", "plant", "dioxide", "carbon", "English", "don't", "well-known",
    "word", "a", "big", "house", "no", "water",
}  # fmt: skip


def fake_lexicon(**overrides) -> FakeLexicon:
    zipf = {("es", "económ"): 1.62, ("es", "económico"): 4.5, ("en", "the"): 7.7}
    zipf.update(overrides.get("zipf", {}))
    return FakeLexicon(
        {
            "es": ES_WORDS | set(overrides.get("es", ())),
            "en": EN_WORDS | set(overrides.get("en", ())),
        },
        zipf,
        {
            "es": ["partícula", "económico", "temperatura", "fotografía", "posición", "casa"],
            "en": ["photosynthesis", "temperature", "pressure", "economic"],
        },
    )
