"""A fake grammar checker for `grammar@1` tests: fixed matches per language (no Java, no
LanguageTool server). Matches use the shape `metrics/languagetool.py` returns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def match(rule_id: str, category: str, offset: int, length: int, issue: str = "grammar") -> dict:
    return {
        "rule_id": rule_id,
        "category": category,
        "issue_type": issue,
        "offset": offset,
        "length": length,
    }


class FakeChecker:
    def __init__(self, matches: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
        self.matches = {lang: list(ms) for lang, ms in matches.items()}
        self.calls: list[tuple[str, str]] = []

    def check(self, text: str, lang: str) -> list[dict[str, Any]]:
        self.calls.append((text, lang))
        return [
            {**m, "text": text[m["offset"] : m["offset"] + m["length"]]}
            for m in self.matches.get(lang, [])
        ]

    def info(self, lang: str) -> dict[str, str]:
        return {
            "lt_version": "fake",
            "lt_language": {"es": "es", "en": "en-US"}[lang],
            "lt_zip_sha256": "0" * 64,
            "lt_package": "fake",
        }

    def close(self) -> None:
        pass
