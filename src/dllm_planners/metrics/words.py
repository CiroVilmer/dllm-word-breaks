"""Words of a sample's output for scoring: cut at the first stop token, split into `\\S+` words,
normalised, and marked with the reasons a word is not dictionary-checked.

PROVISIONAL definitions [hypothesis: chosen for H-001 before looking at data, not validated
against human annotation yet]:
- a word is a maximal `\\S+` run (tokenization/words.py), so punctuation stays glued to it;
- normalisation strips leading/trailing punctuation (`PUNCT`) and lowercases; a word that becomes
  empty is not a word;
- sentence start: the first word of the text, or a word whose previous word ends in . ! ? … (after
  stripping closing quotes and brackets), or with a newline between them;
- skipped for the dictionary check: words with a digit, all-caps acronyms of length >= 2, and
  capitalised words not at a sentence start (taken as proper nouns);
- a word with no letter at all ("##", "|", "1234", "%") is excluded from every count
  (`no_letters`), including the word denominator and duplicate detection;
- the PIECES of a word are its tokens that are not punctuation-only: a token whose text, with
  whitespace and the Ġ/▁ markers stripped, is non-empty and made only of `PUNCT` characters
  (".\\n\\n", "»,") is not a piece; a mixed token ("ás?") is. An empty token text (part of a
  multi-byte character) is a piece.

Everything is computed from result.json (`tokens[].char_span`, `output_text`), without a
tokenizer: `char_span` is the span of each token inside `output_text` (trace/pieces.py)."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from dllm_planners.tokenization.words import NO_WORD, WordMap

_WORD_RE = re.compile(r"\S+")
# The controller's list plus typographic quotes and markdown marks.
PUNCT = "¿¡«»\"'()[]{}.,;:!?…—–-“”‘’„*_`"
SENTENCE_END = ".!?…"
CLOSERS = "»\"')]}”’*_`"
"""Closing quotes and brackets stripped before the sentence-end test."""
_CLOSERS = CLOSERS  # the original private name, kept for v1
# Pieces of added/special tokens: <|im_end|>, <|mask|>, <think>, </think>, [MASK]
# [hypothesis: a heuristic over piece strings; the exact set differs per tokenizer].
_SPECIAL_PIECE_RE = re.compile(r"^(<\|[^\s]*\|>|</?[A-Za-z_]+>|\[[A-Z_]+\])$")

SKIP_DIGITS = "digits"
SKIP_ACRONYM = "acronym"
SKIP_PROPER_NOUN = "proper_noun"
SKIP_SPECIAL = "special"
SKIP_CUT_BY_LENGTH = "cut_by_length"
SKIP_NO_LETTERS = "no_letters"
SKIP_OTHER_SCRIPT = "other_script"
EXCLUDED = frozenset({SKIP_SPECIAL, SKIP_CUT_BY_LENGTH, SKIP_NO_LETTERS, SKIP_OTHER_SCRIPT})
"""Skip reasons that remove a word from every count (it is not a word of the model's answer)."""


def strip_punct(raw: str) -> str:
    return raw.strip(PUNCT)


def normalise(raw: str) -> str:
    """Strip leading/trailing punctuation and lowercase (provisional, see the module doc)."""
    return strip_punct(raw).lower()


def skip_reason(raw: str, *, sentence_start: bool, proper_noun: bool = True) -> str | None:
    """Why a word is not dictionary-checked, or None. Order: digits, acronym, proper noun.
    `proper_noun=False` turns the proper-noun rule off (`broken_words@2` in German, where every
    noun is capitalised)."""
    core = strip_punct(raw)
    if any(ch.isdigit() for ch in core):
        return SKIP_DIGITS
    if len(core) >= 2 and core.isupper():
        return SKIP_ACRONYM
    if proper_noun and core[:1].isupper() and not sentence_start:
        return SKIP_PROPER_NOUN
    return None


def is_punct_piece(text: str) -> bool:
    """True for a punctuation-only token text (not a word piece, see the module doc)."""
    core = "".join(text.split()).replace("Ġ", "").replace("▁", "")
    return bool(core) and all(ch in PUNCT for ch in core)


def is_special_piece(piece: str) -> bool:
    return bool(_SPECIAL_PIECE_RE.match(piece))


class Lexicon:
    """pyspellchecker's Spanish dictionary plus wordfreq Zipf frequencies
    [sourced: pyspellchecker `SpellChecker(language="es")`, wordfreq `zipf_frequency`]."""

    def __init__(self) -> None:
        from spellchecker import SpellChecker

        self._spell = SpellChecker(language="es")

    def known(self, norm: str) -> bool:
        return norm in self._spell

    def zipf(self, norm: str) -> float:
        import wordfreq

        return float(wordfreq.zipf_frequency(norm, "es"))


@lru_cache(maxsize=1)
def get_lexicon() -> Lexicon:
    return Lexicon()


@dataclass
class Word:
    position: int  # index among the sample's words (empty-after-normalisation ones not counted)
    raw: str
    norm: str
    start: int  # [start, end) in output_text
    end: int
    sentence_start: bool
    skip: str | None
    tokens: list[Mapping[str, Any]] = field(default_factory=list)  # every token of the word
    pieces: list[Mapping[str, Any]] = field(default_factory=list)  # its non-punctuation tokens
    piece_texts: list[str] = field(default_factory=list)


def cut_at_stop(result: Mapping[str, Any], stop_ids: Collection[int]) -> tuple[list, str]:
    """Tokens and text before the first stop token. The writer already cuts the output after the
    first stop (decoding/stop.py, inclusive); this also drops the stop token and anything after
    it, whatever wrote the file."""
    tokens = list(result["tokens"])
    text = result["output_text"]
    for k, tok in enumerate(tokens):
        if tok["id"] in stop_ids:
            return tokens[:k], text[: tok["char_span"][0]]
    return tokens, text


FLORES_PREFIX = "flores-"


def is_flores_item(item_id: Any) -> bool:
    """FLORES+ items are the ones whose id starts with `flores-` (the FLORES cut applies)."""
    return str(item_id).startswith(FLORES_PREFIX)


def cut_result(
    result: Mapping[str, Any], stop_ids: Collection[int], *, newline: bool
) -> tuple[list, str]:
    """`cut_at_stop`, and with `newline` also the FLORES cut (OD-74, `scoring.flores.flores_cut`:
    strip leading whitespace, cut at the first newline, strip). Tokens that start at or after the
    cut end are dropped; a token that straddles it is kept; a token wholly inside the stripped
    leading whitespace starts before `end`, so it stays (and counts in `n_kept`). The text is
    `text[:end]`: offsets are unchanged (leading whitespace stays, it holds no word), so
    `char_span`s remain valid."""
    tokens, text = cut_at_stop(result, stop_ids)
    if not newline:
        return tokens, text
    from dllm_planners.scoring.flores import flores_cut

    _, _, end = flores_cut(text)
    return [t for t in tokens if t["char_span"][0] < end], text[:end]


def sample_words(
    result: Mapping[str, Any],
    *,
    stop_ids: Collection[int],
    special_ids: Collection[int] = frozenset(),
) -> list[Word]:
    """The words of the text before the first stop token, each with its tokens. Needs
    `char_span` on every token (fill old traces first, see broken_words.ensure_char_spans).
    When the sample stopped by length, the last word is marked `cut_by_length`: the token budget
    may have cut it [hypothesis: it can also be a complete word]."""
    tokens, text = cut_at_stop(result, stop_ids)
    spans = [tuple(t["char_span"]) for t in tokens]
    wmap = WordMap.from_offsets(text, spans)
    matches = list(_WORD_RE.finditer(text))
    words_out = result.get("totals", {}).get("words_out")
    if words_out is not None and words_out != len(matches):
        # The writer counted the words of the decoded body (stop tokens left out); a mismatch
        # means output_text and the token spans do not describe the same text.
        raise ValueError(
            f"sample {result.get('sample_id')}: {len(matches)} words before the stop token, "
            f"but totals.words_out is {words_out}"
        )
    by_word: dict[int, list[Mapping[str, Any]]] = {}
    for tok, wid in zip(tokens, wmap.word_id, strict=True):
        if wid != NO_WORD:
            by_word.setdefault(wid, []).append(tok)
    words: list[Word] = []
    prev_end: int | None = None
    prev_raw = ""
    for wid, m in enumerate(matches):
        raw = m.group()
        norm = normalise(raw)
        if not norm:
            continue
        if prev_end is None:
            start_of_sentence = True
        else:
            between = text[prev_end : m.start()]
            start_of_sentence = "\n" in between or prev_raw.rstrip(_CLOSERS)[-1:] in tuple(
                SENTENCE_END
            )
        toks = by_word.get(wid, [])
        if any(t["id"] in special_ids or is_special_piece(t["piece"]) for t in toks):
            skip = SKIP_SPECIAL
        elif not any(ch.isalpha() for ch in norm):
            skip = SKIP_NO_LETTERS
        else:
            skip = skip_reason(raw, sentence_start=start_of_sentence)
        texts = [text[t["char_span"][0] : t["char_span"][1]] for t in toks]
        kept = [(t, x) for t, x in zip(toks, texts, strict=True) if not is_punct_piece(x)]
        words.append(
            Word(
                len(words),
                raw,
                norm,
                m.start(),
                m.end(),
                start_of_sentence,
                skip,
                toks,
                [t for t, _ in kept],
                [x for _, x in kept],
            )
        )
        prev_end, prev_raw = m.end(), raw
    if words and result.get("stopped_by") == "length" and words[-1].skip not in EXCLUDED:
        words[-1].skip = SKIP_CUT_BY_LENGTH
    return words


def sentence_context(text: str, start: int, end: int, *, mark: bool = True) -> str:
    """The sentence around text[start:end]: back to the previous . ! ? … or newline, forward to
    the next one (inclusive). With `mark`, the word is wrapped in [[ ]]."""
    left = start
    while left > 0 and text[left - 1] != "\n" and text[left - 1] not in SENTENCE_END:
        left -= 1
    right = end
    while right < len(text) and text[right] != "\n" and text[right - 1] not in SENTENCE_END:
        right += 1
    word = text[start:end]
    if mark:
        word = f"[[{word}]]"
    return (text[left:start] + word + text[end:right]).strip()


def reveal_fwds(tokens: Sequence[Mapping[str, Any]]) -> list[int]:
    return [int(t["reveal_fwd"]) for t in tokens]
