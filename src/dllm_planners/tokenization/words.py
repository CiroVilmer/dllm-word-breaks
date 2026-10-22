"""Token-to-word mapping.

PROVISIONAL: a "word" is a maximal run of non-whitespace characters (`\\S+`), so punctuation
stays glued to its neighbours ("¿Cómo" is one word, "(hola)" is one word). What a word should be
for this project is an open question (vault: open-questions); this is not a validated definition.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

NO_WORD = -1
BYTE_LEVEL_SPACE = "Ġ"
_WORD_RE = re.compile(r"\S+")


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
    def from_offsets(cls, text: str, offsets: Sequence[tuple[int, int]]) -> WordMap:
        """True words from character spans, one `(start, end)` per token.

        A token belongs to the word of its first non-whitespace character. An empty span (the
        second half of a multi-byte character) continues the previous token's word."""
        spans = [m.span() for m in _WORD_RE.finditer(text)]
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
    ) -> WordMap:
        """True words for generated ids, using prefix decoding for the token spans."""
        body = [i for i in ids if i not in special_ids]
        if not body:
            return cls((NO_WORD,) * len(ids), (False,) * len(ids), ())
        text = decode(body)
        ends = prefix_char_ends(decode, body)
        starts = [0, *ends[:-1]]
        inner = cls.from_offsets(text, list(zip(starts, ends, strict=True)))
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
