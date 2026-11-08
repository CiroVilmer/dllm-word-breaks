"""Token-to-word mapping, under one of two word schemes.

- `nonspace` (the default): a word is a maximal run of non-whitespace characters (`\\S+`), so
  punctuation stays glued to its neighbours ("¿Cómo" is one word, "(hola)" is one word). It is
  the word of `broken_words@1` and of the trace's `totals.words_out`, and it does not change.
- `letters`: a word is a maximal run of letters, `\\p{L}+` (spec-final §2.6, OD-24): characters
  whose Unicode general category starts with "L" (`unicodedata`; the `regex` package is not a
  dependency), plus U+FFFD, which prefix decoding gives for a token that ends inside a
  multi-byte character, so a split accented letter does not split its word [hypothesis: a
  U+FFFD in a real output is almost always such a fragment]. Digits and punctuation are not
  words. It is the output-side word of `broken_words@2`, the items column `out_words` and the
  speed scripts' `words` (plan 2026-11-08-e3b-arms-and-pard, Task 8). The masked-candidate word
  rule (`tokenization/predicted_words.py`, Task 2 of that plan) uses the same letter predicate
  (`is_word_letter`, imported by `tokenization/piece_table.py`): one letter rule for the output
  side and the masked-candidate side.

PROVISIONAL: what a word should be for this project is an open question (vault:
open-questions); neither scheme is a validated definition.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Literal

NO_WORD = -1
BYTE_LEVEL_SPACE = "Ġ"
REPLACEMENT_CHAR = "�"
_WORD_RE = re.compile(r"\S+")
WordScheme = Literal["nonspace", "letters"]
SCHEMES: tuple[str, ...] = ("nonspace", "letters")


def is_word_letter(ch: str) -> bool:
    """A character of a `letters` word: Unicode general category L* (`\\p{L}`), or U+FFFD."""
    return ch == REPLACEMENT_CHAR or unicodedata.category(ch).startswith("L")


def letter_spans(text: str) -> list[tuple[int, int]]:
    """[start, end) of each maximal run of `is_word_letter` characters (`\\p{L}+`)."""
    spans: list[tuple[int, int]] = []
    start = None
    for i, ch in enumerate(text):
        if is_word_letter(ch):
            if start is None:
                start = i
        elif start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(text)))
    return spans


def count_letter_words(text: str) -> int:
    """Number of `\\p{L}+` words of `text` (the `letters` scheme)."""
    return len(letter_spans(text))


def word_spans(text: str, scheme: str = "nonspace") -> list[tuple[int, int]]:
    """[start, end) of each word of `text` under `scheme` (module doc)."""
    if scheme == "nonspace":
        return [m.span() for m in _WORD_RE.finditer(text)]
    if scheme == "letters":
        return letter_spans(text)
    raise ValueError(f"unknown word scheme {scheme!r}; expected one of {SCHEMES}")


def is_predicted_word_start(piece: str) -> bool:
    """Byte-level BPE heuristic: a token string starting with 'Ġ' starts a word. It fails for
    punctuation glued to a word and for digits [hypothesis: see the vault tokenizer notes]."""
    return piece.startswith(BYTE_LEVEL_SPACE)


def prefix_char_ends(decode: Callable[[Sequence[int]], str], ids: Sequence[int]) -> list[int]:
    """End offset, in decode(ids), of each token: len(decode(ids[: i + 1])). A token that ends
    inside a multi-byte character decodes to U+FFFD, so the offsets are approximate there
    [sourced: behaviour of prefix decoding, as used by WordMap.from_token_ids]."""
    return [len(decode(ids[: i + 1])) for i in range(len(ids))]


@dataclass(frozen=True)
class WordMap:
    word_id: tuple[int, ...]  # per token; NO_WORD for whitespace-only and special tokens
    is_word_start: tuple[bool, ...]  # first token of each word
    words: tuple[str, ...]  # the words of the text, in order

    @classmethod
    def from_offsets(
        cls, text: str, offsets: Sequence[tuple[int, int]], scheme: WordScheme = "nonspace"
    ) -> WordMap:
        """True words from character spans, one `(start, end)` per token.

        A token belongs to the word of its first character that is inside a word (its first
        non-whitespace character under `nonspace`, its first letter under `letters`); a token
        with none belongs to no word. An empty span (the second half of a multi-byte character)
        continues the previous token's word."""
        spans = word_spans(text, scheme)
        word_of_char = [NO_WORD] * len(text)
        for word, (start, end) in enumerate(spans):
            for char in range(start, end):
                word_of_char[char] = word
        ids: list[int] = []
        for start, end in offsets:
            end = min(end, len(text))
            if start >= end:
                ids.append(ids[-1] if ids else NO_WORD)
                continue
            ids.append(
                next(
                    (word_of_char[c] for c in range(start, end) if word_of_char[c] != NO_WORD),
                    NO_WORD,
                )
            )
        seen: set[int] = set()
        starts: list[bool] = []
        for word in ids:
            starts.append(word != NO_WORD and word not in seen)
            seen.add(word)
        return cls(tuple(ids), tuple(starts), tuple(text[s:e] for s, e in spans))

    @classmethod
    def from_token_ids(
        cls,
        decode: Callable[[Sequence[int]], str],
        ids: Sequence[int],
        special_ids: Collection[int] = frozenset(),
        scheme: WordScheme = "nonspace",
    ) -> WordMap:
        """True words for generated ids, using prefix decoding for the token spans."""
        if scheme not in SCHEMES:
            raise ValueError(f"unknown word scheme {scheme!r}; expected one of {SCHEMES}")
        body = [i for i in ids if i not in special_ids]
        if not body:
            return cls((NO_WORD,) * len(ids), (False,) * len(ids), ())
        text = decode(body)
        ends = prefix_char_ends(decode, body)
        starts = [0, *ends[:-1]]
        inner = cls.from_offsets(text, list(zip(starts, ends, strict=True)), scheme)
        word_id: list[int] = []
        is_start: list[bool] = []
        k = 0
        for tok in ids:
            if tok in special_ids:
                word_id.append(NO_WORD)
                is_start.append(False)
            else:
                word_id.append(inner.word_id[k])
                is_start.append(inner.is_word_start[k])
                k += 1
        return cls(tuple(word_id), tuple(is_start), inner.words)
