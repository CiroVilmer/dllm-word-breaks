"""Broken-word scorer `broken_words@2`, in Spanish and English (six more languages: MORE LANGUAGES
below), next to `broken_words@1` (which is left unchanged). Decision:
specs/comparison_experiment/decisions/02-metrics.md §1.2 (Ciro, 2026-11-02); research and
sources: vault/10-research/investigations/2026-11-02-broken-words-v2.md.

CHANGED IN PLACE on 2026-11-08 (plan docs/plans/2026-11-08-e3b-arms-and-pard.md, Task 8): the
words of `@2` became `\\p{L}+` letter runs (spec-final §2.6) instead of v1's `\\S+` runs. The
scorer name stays `broken_words@2` because no committed result used the old definition: `git
grep -l "broken_words@2" -- results/` and `git ls-files results/ | grep -i broken_words` were
both empty on 2026-11-08 (the precedent is items/0, changed in place while no file of it was
committed). Rows scored before that date under the same name are not comparable; rescore them.

DETECTOR REVISION `det2` (2026-11-10; note vault/10-research/investigations/2026-11-10-broken-
words-v2-detector-fixes.md; from an audit of the 2026-11-09 pilot outputs, agent judgment, not human
labels). Every row carries `"words": WORDS_STAMP` = `letters+nlcut+det2`; rows with another stamp
(`letters+nlcut`, or none) were scored by the first detector and are refused by `read_scored_rows`
and so by every reader: rescore (`bench.py score --metric broken_words@2`), never mix. Changes:
- a duplicate needs the two words to be adjacent: the text between them may hold only whitespace,
  sentence/clause punctuation (. , ; : ! ? … ¿ ¡ - — –), quotes and round/square brackets
  (`is_adjacent`); digits, operators, braces, backslashes, markup break the pair ("minutos + 20
  minutos", "x = 110 - 10
2x");
- a word with a letter outside the Latin script (Arabic, Cyrillic, Hangul, CJK, Greek...; U+FFFD,
  ª and º do not count) has the skip `other_script`: it is in `EXCLUDED`, so it is left out of the
  word count and of duplicate pairs, and the sample row reports it in `n_other_script`. Greek math
  letters are excluded too. KNOWN LIMITATION: a third language in Latin script (e.g. Swahili
  "kwa") is NOT detected: it would need a lexicon per candidate language and guessing gives false
  positives; such words still count as foreign, splice or non_word;
- words inside an HTML/XML tag or comment, a fenced code block or an inline code span have the skip
  `markup` (they stay in the word count, unchecked, like `digits`; `markup_spans`). A "x<y and z>w"
  reads as a tag [hypothesis: rare].

MORE LANGUAGES (2026-11-27, plan .superpowers/sdd/2026-11-27-nemotron-experiment, Task 7;
NOT VALIDATED in any of them, no human labels, no floor measured): `SUPPORTED_LANGS` adds German,
French, Russian, Bengali, Swahili and Telugu; Japanese, Chinese and Thai (`UNSUPPORTED_LANGS`)
are refused per sample, because their words are not separated by whitespace (`score_experiment`
skips such items instead, so a spec with nine languages still scores the six that can be). es and
en read exactly as before (same words, skips, partner and lexicons; the stamp stays `det2`). Per
language:
- the script of `other_script` is `SCRIPT[L]` (Latin for es, en, de, fr, sw; Cyrillic for ru;
  Bengali for bn; Telugu for te). So an English word inside Russian, Bengali or Telugu text is
  `other_script` (excluded), never `foreign`;
- in bn and te a word is a run of letters plus the combining marks and zero-width (non-)joiners
  after it (`word_spans`): their vowel signs and virama are not \\p{L};
- no `proper_noun` skip in German (every noun is capitalised), so capitalised words there are
  checked; the acronym skip stays;
- the foreign partner (`OTHER_LANG`) is English for every language but English (Spanish);
- the lexicon is Hunspell (`metrics/hunspell.py`) plus wordfreq where wordfreq has the language
  (`ZIPF_LANGS`: bn, de, fr, ru besides es, en). KNOWN WEAKNESSES: sw and te are Hunspell only
  (wordfreq would answer them with English frequencies) and have no `prefix_words`, so a
  truncation is labelled only against words of the same output; bn is wordfreq only (its
  Hunspell file does not load); the te list misses many inflected forms (e.g. "వెళ్తున్నాను")
  and so over-reports non-words [measured: 2026-11-27, a few lookups]; sw_TZ dates from 2005;
  at tau 1.5 wordfreq accepts many short truncations ("Garte" 1.76 in de, "maiso" 1.53 in fr;
  "горо" 3.09 in ru) [measured: 2026-11-27]; French elisions split at the apostrophe, so
  "aujourd'hui" gives "aujourd" + "hui" (Zipf in fr 3.54 for "aujourd"; "hui" is checked like any
  word); `DUP_ALLOWLIST` is empty for the new languages; `SENTENCE_END` has no danda (।), so in bn
  a sentence start after "।" is not seen.

PROVISIONAL definitions [hypothesis: not validated against human annotation; the gate is
02-metrics.md §5]:
- Words (`letter_words`): maximal runs of letters, `\\p{L}+` (`tokenization/words.py`, scheme
  `letters`: Unicode category L*, plus U+FFFD) of the text before the first stop token (v1's
  `cut_at_stop`). Digits and punctuation are not part of a word: "paso:" is "paso", "3" is no
  word, "positivos.Sin" (a missing space) is two words, "bien-estar" is two words and English
  "don’t" is "don" and "t". A word's tokens are every token whose text overlaps it, so a token
  that spans two words ("os.S") belongs to both; an empty token span (part of a multi-byte
  character) joins the previous token's last word. Normalisation (`normalise`) is v1's. They do
  not depend on the language. Excluded words (special, cut_by_length, no_letters) are left out
  of every count. The language of a sample comes from the dataset item (`DatasetItem.lang`);
  there is no default.
- Sentence start: the first word, or a word whose gap to the previous word holds a newline or
  ends (after spaces, quotes and brackets) in . ! ? … ("each. Each", "positivos.Sin"; not
  "3.5 metros").
- Skip reasons, which stay in the word count but are not dictionary-checked: the ones that
  depend on what surrounds the letters are read on the word's enclosing `\\S+` chunk: `digits`
  (a digit in the chunk: "3cm" gives "cm" the skip), `url` (http(s)://, www.), `email` (x@y.z),
  `latex` (a backslash, $, ^, braces or _{); `acronym` and `proper_noun` (v1's rules) on the
  letter run itself. The former `glued` skip (a missing space after a period) is gone: those
  are now two words. A piece whose text is empty or whitespace is not counted: `multi_token`,
  `co_revealed`, `reveal_fwds` and `min_conf` use the pieces with text only (`n_empty_pieces`
  counts the others).
- Lexicon of language L at tau: the word is in Hunspell(L) (union of `metrics/hunspell.py`
  `LANG_DICTS[L]`; looked up with its original case first, then lowercased, and in English also
  with ’ replaced by '), or its wordfreq Zipf in L is >= tau, or it has a hyphen and every part
  is in the lexicon (with letter-run words neither ’ nor a hyphen occurs inside a word, so these
  two branches no longer fire; they are left in place).
- Only multi-token words (>= 2 pieces) without a skip reason are dictionary-checked. Out of L's
  lexicon and in the other language's lexicon (es <-> en): `foreign`, not broken. Out of both:
  a candidate, which is a `splice` if one of its token-boundary splits P + S has |P|, |S| >=
  `MIN_SPLICE_PART` characters, S a proper suffix of a donor D != the word that appears whole in
  the same output (before or after it) and is in L's lexicon, and P a prefix of a word A != D,
  A not ending in S, that is in L's lexicon in the same output or in `prefix_words(L)`
  (wordfreq Zipf >= `PREFIX_ZIPF`); and no in-lexicon word of the output starts with P AND ends
  with S (then one word explains both ends: a deformation of that word, e.g. "fotosis" next to
  "fotosíntesis", not two words spliced; this covers D starting with P and A ending in S)
  [adapted from 2610.16516v1 §4.6 and App. B.1; the token-boundary rule is ours (02-metrics.md
  §1.2), the lengths and the one-word rule are ours]. Otherwise a `non_word`, with the sub-label
  `truncation` when it is a proper prefix of an in-lexicon word of the output or of
  `prefix_words(L)`.
- `dup`: the word equals the previous word after normalisation (v1's rule, `dup_raw`), unless it
  is in `DUP_ALLOWLIST[L]` (the decided rule, 02-metrics.md §1.2). Opt-in, NOT decided
  (`dup_skip_sentence_start=True`): a word that starts a sentence (v1's sentence-start rule,
  "each. Each school") is not a duplicate either; it lowers the clean-text floor but also hides
  repetition loops across sentences ("Gracias. Gracias."). Every row carries `sentence_start`
  and `dup_sentence_start` (a duplicate under the decided rule that starts a sentence), so the
  aggregate can report both readings without a rescore.
- `broken` = dup or splice or non_word, counted once; `subtype` = duplicate > splice > non_word.
  Single-token words can only be duplicates.
- tau: `TAU` is the primary value until it is tuned on a development split. Every row carries
  the classification at each tau scored (`by_tau`, keys `tau_key(tau)`): those of `taus`
  (default `TAUS`) plus the primary `tau`, and the whole-word evidence (Hunspell and Zipf in both
  languages). Only those tau values are available without a rescore; any other tau needs
  `score` again (`bench.py score --metric broken_words@2 --tau T [--taus T1,T2]`), because the
  evidence of hyphen parts is not stored and splices depend on the donor set at that tau.

Rows go to `results/<exp>/metrics/broken_words@2/<run_id>.jsonl`, a folder `aggregate` of v1
never reads; `analysis/broken_words_v2.py` summarises them."""

from __future__ import annotations

import bisect
import re
import unicodedata
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT, metrics_dir, read_rows, write_rows
from dllm_planners.metrics.broken_words import (
    TokenizerLoader,
    _load_once,
    decoding_fields,
    default_meta,
    ensure_char_spans,
    reference_kind,
    sample_dirs,
)
from dllm_planners.metrics.words import (
    CLOSERS,
    EXCLUDED,
    PUNCT,
    SENTENCE_END,
    SKIP_CUT_BY_LENGTH,
    SKIP_DIGITS,
    SKIP_NO_LETTERS,
    SKIP_OTHER_SCRIPT,
    SKIP_SPECIAL,
    Word,
    cut_at_stop,
    cut_result,
    is_flores_item,
    is_special_piece,
    normalise,
    reveal_fwds,
    sentence_context,
    skip_reason,
    strip_punct,
)
from dllm_planners.tokenization.words import NO_WORD, is_word_letter, letter_spans
from dllm_planners.trace import io as trace_io

SCORER = "broken_words@2"
# Stamp of the word definition on every row (`"words"`): `letter_words` = maximal runs of letters
# (`tokenization/words.py`) over the text cut at the stop token and, on FLORES items, at the first
# newline after the stripped start ("nlcut", OD-74), plus the detector revision (`DETECTOR`).
# Rows scored with another stamp are refused by every reader (`read_scored_rows`) so they never mix
# with fresh rows silently.
DETECTOR = "det2"
WORDS_STAMP = f"letters+nlcut+{DETECTOR}"


SUPPORTED_LANGS = ("es", "en", "de", "fr", "ru", "bn", "sw", "te")
# refused: words are not separated by whitespace, so `\\p{L}+` runs are not words
UNSUPPORTED_LANGS = ("ja", "zh", "th")
LANGS = SUPPORTED_LANGS
# the language whose lexicon makes an out-of-lexicon word `foreign`: English, and Spanish for
# English
OTHER_LANG = {lang: ("es" if lang == "en" else "en") for lang in SUPPORTED_LANGS}
# the script of each language's letters (a word name check, `is_other_script`)
SCRIPT = {
    "es": "LATIN",
    "en": "LATIN",
    "de": "LATIN",
    "fr": "LATIN",
    "sw": "LATIN",
    "ru": "CYRILLIC",
    "bn": "BENGALI",
    "te": "TELUGU",
}
# languages whose words are letters plus combining marks (vowel signs, virama): a `\\p{L}+` run
# would cut a Bengali or Telugu word at every vowel sign
MARK_JOINED_LANGS = frozenset({"bn", "te"})
# languages that capitalise every noun: no `proper_noun` skip
NO_PROPER_NOUN_SKIP = frozenset({"de"})
# languages wordfreq has [measured: 2026-11-27, wordfreq.available_languages(); for "sw" and "te"
# it silently answers with English, its "nearest match", so it is never asked about them]
ZIPF_LANGS = frozenset({"es", "en", "de", "fr", "ru", "bn"})
TAU = 1.5
TAUS = (1.5, 2.0)
PREFIX_ZIPF = 3.0
DUP_SKIP_SENTENCE_START = False  # proposal, not decided: see the module doc
MIN_SPLICE_PART = 2
DUP_ALLOWLIST: dict[str, frozenset[str]] = {
    "es": frozenset({"no", "sí", "muy", "ya", "casi"}),
    "en": frozenset({"no", "yes", "very", "that", "had", "bye"}),
}
CLASS_FIELDS = (
    "in_lexicon",
    "foreign",
    "non_word",
    "splice",
    "truncation",
    "broken",
    "subtype",
    "splice_prefix",
    "splice_suffix",
    "splice_donor",
    "splice_prefix_word",
    "truncation_of",
)


SKIP_URL = "url"
SKIP_EMAIL = "email"
SKIP_LATEX = "latex"
SKIP_MARKUP = "markup"
_URL_RE = re.compile(r"(?i)^(?:https?://|www\.)\S")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
_LATEX_RE = re.compile(r"[\\$^{}]|_\{")
_CHUNK_RE = re.compile(r"\S+")
# HTML/XML tags and comments, fenced code and inline code: their words are skipped (`markup`)
_MARKUP_RE = re.compile(r"<!--.*?-->|</?[A-Za-z][^<>\n]*>|```.*?```|`[^`\n]+`", re.DOTALL)
# the only characters allowed between two words for the second to be a duplicate of the first:
# whitespace, sentence and clause punctuation, quotes and round/square brackets (module doc)
_DUP_GAP_CHARS = frozenset(".,;:!?…¿¡-—–«»\"'()[]“”‘’„")
# characters between a sentence end and the next word: spaces, closing and opening quotes and
# brackets ("fin.» ¿Qué", "dijo. (Luego")
_GAP_TRAIL = CLOSERS + "¿¡«\"'([{“‘„"


def chunk_skip(chunk: str) -> str | None:
    """Skip reason read on a word's enclosing `\\S+` chunk (module doc), or None."""
    core = strip_punct(chunk)
    if any(ch.isdigit() for ch in core):
        return SKIP_DIGITS
    if _URL_RE.match(core):
        return SKIP_URL
    if _EMAIL_RE.match(core):
        return SKIP_EMAIL
    if _LATEX_RE.search(chunk):
        return SKIP_LATEX
    return None


def markup_spans(text: str) -> list[tuple[int, int]]:
    """[start, end) of every HTML/XML tag, HTML comment, fenced code block and inline code span."""
    return [m.span() for m in _MARKUP_RE.finditer(text)]


_ZERO_WIDTH_JOINERS = "\u200c\u200d"  # ZWNJ, ZWJ: written inside Bengali and Telugu words


def is_other_script(raw: str, script: str = "LATIN") -> bool:
    """True when the word has a character outside `script` (module doc). U+FFFD, ª, º and the
    zero-width (non-)joiners do not count; a character is in the script when its Unicode name
    contains the script's name (LATIN, CYRILLIC, BENGALI, TELUGU)."""
    for ch in raw:
        if ch in "�ªº" or ch in _ZERO_WIDTH_JOINERS:
            continue
        if script not in unicodedata.name(ch, ""):
            return True
    return False


def word_spans(text: str, lang: str | None = None) -> list[tuple[int, int]]:
    """[start, end) of each word: `letter_spans` (`\\p{L}+`), except in `MARK_JOINED_LANGS`, where a
    run of letters also takes the combining marks (category M*) and zero-width (non-)joiners that
    follow a letter of it."""
    if lang not in MARK_JOINED_LANGS:
        return letter_spans(text)
    spans: list[tuple[int, int]] = []
    start = None
    for i, ch in enumerate(text):
        if is_word_letter(ch) or (
            start is not None
            and (unicodedata.category(ch).startswith("M") or ch in _ZERO_WIDTH_JOINERS)
        ):
            if start is None:
                start = i
        elif start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(text)))
    return spans


def is_adjacent(gap: str) -> bool:
    """True when the text between two words has only whitespace and `_DUP_GAP_CHARS`."""
    return all(ch.isspace() or ch in _DUP_GAP_CHARS for ch in gap)


def _starts_sentence(gap: str) -> bool:
    """True when the text between two words ends a sentence (module doc)."""
    if "\n" in gap:
        return True
    tail = gap
    while tail and (tail[-1] in _GAP_TRAIL or tail[-1].isspace()):
        tail = tail[:-1]
    return tail[-1:] in tuple(SENTENCE_END)


def letter_words(
    result: Mapping[str, Any],
    *,
    stop_ids: Collection[int],
    special_ids: Collection[int] = frozenset(),
    newline: bool = False,
    lang: str | None = None,
) -> list[Word]:
    """The `\\p{L}+` words of the text before the first stop token (with `newline`, also cut by
    `cut_result`: only the first line after the stripped start), each with every token that
    overlaps it (module doc). Needs `char_span` on every token (fill old traces first, see
    broken_words.ensure_char_spans). When the sample stopped by length, the last word is marked
    `cut_by_length`, as v1 does [hypothesis: it can also be a complete word]; not when the newline
    cut found a newline, because the text then ended at the newline, not at the token budget.
    `lang` picks the per-language rules (`word_spans`, `SCRIPT`, `NO_PROPER_NOUN_SKIP`); None
    reads like Spanish and English (Latin script, `\\p{L}+` runs, proper-noun skip on)."""
    tokens, text = cut_result(result, stop_ids, newline=newline)
    _, full = cut_at_stop(result, stop_ids)
    newline_cut = newline and "\n" in full.lstrip()
    script = SCRIPT.get(lang, "LATIN")
    proper_noun = lang not in NO_PROPER_NOUN_SKIP
    runs = word_spans(text, lang)
    run_of_char = [NO_WORD] * len(text)
    for r, (start, end) in enumerate(runs):
        run_of_char[start:end] = [r] * (end - start)
    by_run: dict[int, list[Mapping[str, Any]]] = {}
    last_run: int | None = None
    for tok in tokens:
        start, end = tok["char_span"]
        end = min(end, len(text))
        if start >= end:
            if last_run is not None:
                by_run.setdefault(last_run, []).append(tok)
            continue
        hit = list(dict.fromkeys(r for r in run_of_char[start:end] if r != NO_WORD))
        for r in hit:
            by_run.setdefault(r, []).append(tok)
        last_run = hit[-1] if hit else None
    chunks = [m.span() for m in _CHUNK_RE.finditer(text)]
    chunk_starts = [s for s, _ in chunks]
    markup = markup_spans(text)
    markup_starts = [s for s, _ in markup]
    words: list[Word] = []
    prev_end: int | None = None
    for r, (start, end) in enumerate(runs):
        raw = text[start:end]
        norm = normalise(raw)
        sentence_start = prev_end is None or _starts_sentence(text[prev_end:start])
        c_start, c_end = chunks[bisect.bisect_right(chunk_starts, start) - 1]
        toks = by_run.get(r, [])
        if any(t["id"] in special_ids or is_special_piece(t["piece"]) for t in toks):
            skip = SKIP_SPECIAL
        elif not any(ch.isalpha() for ch in norm):
            skip = SKIP_NO_LETTERS  # a run of U+FFFD only
        elif is_other_script(raw, script):
            skip = SKIP_OTHER_SCRIPT
        elif _in_spans(markup, markup_starts, start):
            skip = SKIP_MARKUP
        else:
            skip = chunk_skip(text[c_start:c_end]) or skip_reason(
                raw, sentence_start=sentence_start, proper_noun=proper_noun
            )
        texts = [text[t["char_span"][0] : t["char_span"][1]] for t in toks]
        words.append(
            Word(len(words), raw, norm, start, end, sentence_start, skip, toks, toks, texts)
        )
        prev_end = end
    length_stopped = result.get("stopped_by") == "length" and not newline_cut
    if words and length_stopped and words[-1].skip not in EXCLUDED:
        words[-1].skip = SKIP_CUT_BY_LENGTH
    return words


def _in_spans(spans: Sequence[tuple[int, int]], starts: Sequence[int], pos: int) -> bool:
    """True when `pos` falls inside one of the sorted, disjoint `spans`."""
    i = bisect.bisect_right(starts, pos) - 1
    return i >= 0 and pos < spans[i][1]


def text_pieces(word: Word) -> list[Mapping[str, Any]]:
    """The word's pieces whose text is not empty or whitespace."""
    return [p for p, x in zip(word.pieces, word.piece_texts, strict=True) if x.strip()]


def tau_key(tau: float) -> str:
    """The `by_tau` key of a tau: `repr` of the float (1.5 -> "1.5", 2 -> "2.0")."""
    return repr(float(tau))


def rows_dir(exp: str, results_root: Path = DEFAULT_RESULTS_ROOT) -> Path:
    return metrics_dir(exp, results_root) / SCORER


def read_scored_rows(
    exp: str,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    cells: Mapping[str, str] | None = None,
) -> Iterator[dict[str, Any]]:
    """The `broken_words@2` rows of an experiment (`read_rows` on its folder), refusing a row
    whose `words` stamp is missing or is not `WORDS_STAMP`: such rows were scored with another
    word definition and must be rescored (`bench.py score --metric broken_words@2`)."""
    for row in read_rows(exp, results_root, cells, subdir=SCORER):
        if row.get("words") != WORDS_STAMP:
            raise ValueError(
                f"{SCORER} rows of {exp!r} (run {row.get('run_id')!r}) carry the word definition "
                f"{row.get('words')!r}, not {WORDS_STAMP!r} (rows of an older detector or scored "
                f"before the stamp existed have another or none): rescore with "
                f"`bench.py score --metric {SCORER}`"
            )
        yield row


def _is_prefix_word(w: str, lang: str) -> bool:
    """True when the wordlist entry `w` can be a prefix-lexicon word: in the mark-joined languages
    (bn, te) it is one whole scorer word (`word_spans` gives one span over all of it, so vowel signs
    and virama stay in; `isalpha` would drop বাংলা); in every other language it is
    `str.isalpha`, unchanged."""
    if lang in MARK_JOINED_LANGS:
        return word_spans(w, lang) == [(0, len(w))]
    return w.isalpha()


class LexiconV2(Protocol):
    def in_hunspell(self, form: str, lang: str) -> bool: ...

    def zipf(self, norm: str, lang: str) -> float: ...

    def prefix_words(self, lang: str) -> Sequence[str]: ...


class HunspellLexicon:
    """Hunspell (spylls, union of the language's dictionaries) plus wordfreq. Dictionaries are
    loaded lazily per language, lookups are cached."""

    def __init__(self, dict_dir: Path | None = None) -> None:
        from dllm_planners.metrics.hunspell import DEFAULT_DICT_DIR

        self._dict_dir = Path(dict_dir) if dict_dir is not None else DEFAULT_DICT_DIR
        self._dicts: dict[str, list[Any]] = {}
        self._prefix: dict[str, tuple[str, ...]] = {}
        self._cache: dict[tuple[str, str], bool] = {}

    def _dictionaries(self, lang: str) -> list[Any]:
        if lang not in self._dicts:
            from dllm_planners.metrics.hunspell import load_dictionaries

            self._dicts[lang] = load_dictionaries(lang, self._dict_dir)
        return self._dicts[lang]

    def in_hunspell(self, form: str, lang: str) -> bool:
        key = (form, lang)
        if key not in self._cache:
            self._cache[key] = any(d.lookup(form) for d in self._dictionaries(lang))
        return self._cache[key]

    def zipf(self, norm: str, lang: str) -> float:
        """wordfreq Zipf, 0.0 for a language wordfreq lacks (`ZIPF_LANGS`)."""
        if lang not in ZIPF_LANGS:
            return 0.0
        import wordfreq

        return float(wordfreq.zipf_frequency(norm, lang))

    def prefix_words(self, lang: str) -> tuple[str, ...]:
        if lang not in ZIPF_LANGS:
            return ()
        if lang not in self._prefix:
            import wordfreq

            words = (
                w
                for w in wordfreq.iter_wordlist(lang)
                if _is_prefix_word(w, lang) and wordfreq.zipf_frequency(w, lang) >= PREFIX_ZIPF
            )
            self._prefix[lang] = tuple(sorted(set(words)))
        return self._prefix[lang]


@lru_cache(maxsize=1)
def get_lexicon() -> HunspellLexicon:
    return HunspellLexicon()


def _forms(core: str, lang: str) -> list[str]:
    """Spellings to look up in Hunspell: original case, lowercase; in English also with ’ -> '."""
    forms = [core, core.lower()]
    if lang == "en":
        forms += [f.replace("’", "'") for f in forms]
    return list(dict.fromkeys(forms))


def in_hunspell(lexicon: LexiconV2, core: str, lang: str) -> bool:
    return any(lexicon.in_hunspell(f, lang) for f in _forms(core, lang))


@dataclass
class Evidence:
    """What the lexicons say about one word (no tau applied yet). `parts`: for a hyphenated word,
    (in Hunspell L, Zipf L, in Hunspell other, Zipf other) of each part."""

    in_hunspell: bool
    zipf: float
    in_hunspell_other: bool
    zipf_other: float
    parts: tuple[tuple[bool, float, bool, float], ...] = field(default_factory=tuple)

    def known(self, tau: float, other: bool = False) -> bool:
        """In the lexicon of L (or of the other language) at tau, see the module doc."""
        i = 2 if other else 0
        whole = (self.in_hunspell, self.zipf, self.in_hunspell_other, self.zipf_other)
        if whole[i] or whole[i + 1] >= tau:
            return True
        return bool(self.parts) and all(p[i] or p[i + 1] >= tau for p in self.parts)


def evidence(lexicon: LexiconV2, word: Word, lang: str) -> Evidence:
    core = strip_punct(word.raw)
    other = OTHER_LANG[lang]

    def look(c: str, n: str) -> tuple[bool, float, bool, float]:
        return (
            in_hunspell(lexicon, c, lang),
            lexicon.zipf(n, lang),
            in_hunspell(lexicon, c, other),
            lexicon.zipf(n, other),
        )

    whole = look(core, word.norm)
    parts: tuple[tuple[bool, float, bool, float], ...] = ()
    pieces = core.split("-")
    if len(pieces) > 1 and all(pieces):
        parts = tuple(look(c, c.lower()) for c in pieces)
    return Evidence(*whole, parts=parts)


def _find_prefixed(
    vocab: Sequence[str], prefix: str, exclude: set[str], *, longer: bool
) -> str | None:
    """First word of a sorted vocabulary that starts with `prefix` (and is longer than it, with
    `longer`) and is not in `exclude`."""
    i = bisect.bisect_left(vocab, prefix)
    while i < len(vocab) and vocab[i].startswith(prefix):
        w = vocab[i]
        if w not in exclude and (not longer or len(w) > len(prefix)):
            return w
        i += 1
    return None


def _prefixed(
    output_known: Sequence[str],
    vocab: Sequence[str],
    prefix: str,
    exclude: set[str],
    *,
    longer: bool = False,
) -> str | None:
    """A word starting with `prefix`: the output's in-lexicon words first, then `vocab`."""
    for w in output_known:
        if w.startswith(prefix) and w not in exclude and (not longer or len(w) > len(prefix)):
            return w
    return _find_prefixed(vocab, prefix, exclude, longer=longer)


def split_points(word: Word) -> list[int]:
    """Offsets inside `word.norm` where a token of the word starts (its token boundaries). Empty
    when lowercasing changed the length (offsets would not line up)."""
    core = strip_punct(word.raw)
    if len(core) != len(word.norm):
        return []
    lead = len(word.raw) - len(word.raw.lstrip(PUNCT))
    first = word.start + lead
    cuts = set()
    for tok in word.tokens[1:]:
        start = int(tok["char_span"][0]) - first
        if 0 < start < len(word.norm):
            cuts.add(start)
    return sorted(cuts)


def find_splice(
    word: Word, donors: Sequence[str], vocab: Sequence[str]
) -> tuple[str, str, str, str] | None:
    """(prefix, suffix, donor, prefix word) of the first splice split of `word`, or None.
    `donors`: the output's in-lexicon words, in order (see the module doc)."""
    norm = word.norm
    for cut in split_points(word):
        prefix, suffix = norm[:cut], norm[cut:]
        if len(prefix) < MIN_SPLICE_PART or len(suffix) < MIN_SPLICE_PART:
            continue
        if any(d.startswith(prefix) and d.endswith(suffix) for d in donors if d != norm):
            continue  # one word of the output explains both ends: a deformation, not a splice
        for donor in donors:
            if donor == norm or len(donor) <= len(suffix) or not donor.endswith(suffix):
                continue
            a = _prefixed_not_ending(donors, vocab, prefix, suffix, {donor, norm})
            if a is not None:
                return prefix, suffix, donor, a
    return None


def _prefixed_not_ending(
    donors: Sequence[str], vocab: Sequence[str], prefix: str, suffix: str, exclude: set[str]
) -> str | None:
    """A word starting with `prefix` and not ending with `suffix` (output words first)."""
    for w in donors:
        if w.startswith(prefix) and not w.endswith(suffix) and w not in exclude:
            return w
    i = bisect.bisect_left(vocab, prefix)
    while i < len(vocab) and vocab[i].startswith(prefix):
        if vocab[i] not in exclude and not vocab[i].endswith(suffix):
            return vocab[i]
        i += 1
    return None


def classify(
    word: Word, ev: Evidence | None, dup: bool | None, tau: float, donors: Sequence[str], vocab
) -> dict[str, Any]:
    """The tau-dependent fields of one word (`CLASS_FIELDS`)."""
    out: dict[str, Any] = dict.fromkeys(CLASS_FIELDS)
    if word.skip in EXCLUDED:
        return out
    scored = ev is not None and len(text_pieces(word)) >= 2 and word.skip is None
    if scored:
        in_lex = ev.known(tau)
        foreign = not in_lex and ev.known(tau, other=True)
        candidate = not in_lex and not foreign
        splice = find_splice(word, donors, vocab) if candidate else None
        non_word = candidate and splice is None
        trunc = _prefixed(donors, vocab, word.norm, {word.norm}, longer=True) if non_word else None
        out.update(
            in_lexicon=in_lex,
            foreign=foreign,
            non_word=non_word,
            splice=splice is not None,
            truncation=trunc is not None if non_word else (False if candidate else None),
            truncation_of=trunc,
        )
        if splice is not None:
            out.update(
                splice_prefix=splice[0],
                splice_suffix=splice[1],
                splice_donor=splice[2],
                splice_prefix_word=splice[3],
            )
    elif ev is not None:
        out["in_lexicon"] = ev.known(tau)
    if dup is True:
        out["subtype"] = "duplicate"
    elif out["splice"] is True:
        out["subtype"] = "splice"
    elif out["non_word"] is True:
        out["subtype"] = "non_word"
    out["broken"] = out["subtype"] is not None
    return out


def _check_lang(lang: Any) -> str:
    if lang in UNSUPPORTED_LANGS:
        raise ValueError(
            f"broken_words@2 cannot score the language {lang!r}: no whitespace word boundaries"
        )
    if lang not in LANGS:
        raise ValueError(f"broken_words@2 needs the sample language, one of {LANGS}; got {lang!r}")
    return lang


def score_sample(
    result: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    lang: str | None,
    meta: Mapping[str, Any] | None = None,
    lexicon: LexiconV2 | None = None,
    tau: float = TAU,
    taus: Sequence[float] = TAUS,
    dup_skip_sentence_start: bool = DUP_SKIP_SENTENCE_START,
) -> list[dict[str, Any]]:
    """Rows for one sample: the sample row first, then one row per word in order."""
    lang = _check_lang(lang)
    lexicon = lexicon or get_lexicon()
    all_taus = list(dict.fromkeys([*map(float, taus), float(tau)]))
    base = {
        "scorer": SCORER,
        "words": WORDS_STAMP,
        **(meta or default_meta(manifest)),
        "sample_id": result["sample_id"],
        "lang": lang,
    }
    stop_ids = set(manifest["model"]["stop_ids"])
    special = stop_ids | {manifest["model"]["mask_id"]}
    flores = is_flores_item(result["sample_id"])
    words = letter_words(result, stop_ids=stop_ids, special_ids=special, newline=flores, lang=lang)
    _, text = cut_result(result, stop_ids, newline=flores)
    evs = [evidence(lexicon, w, lang) if w.skip is None else None for w in words]
    vocab = lexicon.prefix_words(lang)
    donors_by_tau = {
        t: list(dict.fromkeys(w.norm for w, e in zip(words, evs, strict=True) if e and e.known(t)))
        for t in all_taus
    }
    rows: list[dict[str, Any]] = []
    prev: Word | None = None
    for w, ev in zip(words, evs, strict=True):
        real = text_pieces(w)
        fwds = reveal_fwds(real)
        multi = len(real) >= 2
        if prev is None or prev.skip in EXCLUDED or w.skip in EXCLUDED:
            dup_raw = dup = pair_co = dup_start = None
        else:
            dup_raw = w.norm == prev.norm and is_adjacent(text[prev.end : w.start])
            dup_decided = dup_raw and w.norm not in DUP_ALLOWLIST.get(lang, frozenset())
            dup_start = dup_decided and w.sentence_start
            dup = dup_decided and not (dup_skip_sentence_start and w.sentence_start)
            pair_co = bool(set(reveal_fwds(text_pieces(prev))) & set(fwds))
        by_tau = {tau_key(t): classify(w, ev, dup, t, donors_by_tau[t], vocab) for t in all_taus}
        row = {
            **base,
            "kind": "word",
            "position": w.position,
            "word": w.raw,
            "norm": w.norm,
            "char_start": w.start,
            "char_end": w.end,
            "context": sentence_context(text, w.start, w.end),
            "pieces": len(w.pieces),
            "n_empty_pieces": len(w.pieces) - len(real),
            "piece_texts": w.piece_texts,
            "n_tokens": len(w.tokens),
            "reveal_fwds": fwds,
            "multi_token": multi,
            "co_revealed": len(set(fwds)) < len(fwds) if multi else None,
            "any_forced": any(bool(t.get("forced")) for t in w.tokens),
            "min_conf": min((float(t["conf"]) for t in real), default=None),
            "skip": w.skip,
            "in_hunspell": ev.in_hunspell if ev else None,
            "zipf": ev.zipf if ev else None,
            "in_hunspell_other": ev.in_hunspell_other if ev else None,
            "zipf_other": ev.zipf_other if ev else None,
            "sentence_start": w.sentence_start,
            "dup_raw": dup_raw,
            "dup": dup,
            "dup_sentence_start": dup_start,
            "dup_skip_sentence_start": dup_skip_sentence_start,
            "pair_co_revealed": pair_co,
            "tau": float(tau),
            **by_tau[tau_key(tau)],
            "by_tau": by_tau,  # every tau scored, the primary one included
        }
        rows.append(row)
        prev = w
    totals = result["totals"]
    kept, _ = cut_result(result, stop_ids, newline=flores)
    sample_row = {
        **base,
        "kind": "sample",
        "stopped_by": result["stopped_by"],
        "n_generated": totals["n_generated"],
        "nfe_decode": totals["nfe_decode"],
        "n_kept": len(kept),
        "n_kept_fwds": len({int(t["reveal_fwd"]) for t in kept}),
        "n_words": sum(1 for r in rows if r["skip"] not in EXCLUDED),
        "n_other_script": sum(1 for r in rows if r["skip"] == SKIP_OTHER_SCRIPT),
        "reference": reference_kind(manifest),
        **decoding_fields(manifest, base.get("setting")),
        "kept_text": text,
    }
    return [sample_row, *rows]


def score_run(
    run_dir: Path,
    *,
    langs: Mapping[str, str] | None = None,
    lang: str | None = None,
    meta: Mapping[str, Any] | None = None,
    lexicon: LexiconV2 | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
    tau: float = TAU,
    taus: Sequence[float] = TAUS,
    dup_skip_sentence_start: bool = DUP_SKIP_SENTENCE_START,
    skipped: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Rows of every finished sample of one run. The language of a sample is `langs[sample_id]`
    (from the dataset), else `lang`; a sample with neither is an error. With `skipped` (a dict
    the caller keeps) a sample of an `UNSUPPORTED_LANGS` language writes no row and is counted
    there by language; without it that sample raises, as `score_sample` does."""
    manifest = trace_io.read_manifest(Path(run_dir))
    loader = _load_once(tokenizer_loader)
    rows: list[dict[str, Any]] = []
    for sdir in sample_dirs(run_dir):
        result = ensure_char_spans(trace_io.read_result(sdir), manifest, loader)
        sample_lang = (langs or {}).get(result["sample_id"], lang)
        if skipped is not None and sample_lang in UNSUPPORTED_LANGS:
            skipped[sample_lang] = skipped.get(sample_lang, 0) + 1
            continue
        rows.extend(
            score_sample(
                result,
                manifest,
                lang=sample_lang,
                meta=meta,
                lexicon=lexicon,
                tau=tau,
                taus=taus,
                dup_skip_sentence_start=dup_skip_sentence_start,
            )
        )
    return rows


def score_experiment(
    spec: Any,
    *,
    runs_dir: Path,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    lexicon: LexiconV2 | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
    tau: float = TAU,
    taus: Sequence[float] = TAUS,
    dup_skip_sentence_start: bool = DUP_SKIP_SENTENCE_START,
) -> Any:
    """Score every cell of a spec into results/<exp>/metrics/broken_words@2/<run_id>.jsonl, with
    each sample's language from its dataset item. Same cell rules as v1's `score_experiment`
    (missing and mismatched runs are reported, their stale v2 files deleted). Dataset languages
    are checked first and every cell is scored in memory before any file is written or deleted,
    so a failure (an unknown language, a sample without one, a bad trace) changes nothing.

    Items of an `UNSUPPORTED_LANGS` language (ja, zh, th: no whitespace word boundaries) are
    skipped at spec level: no row, counted by language in `report.skipped`, so the other
    languages of the same spec (the Nemotron experiment B holds nine in one spec) are scored.
    `score_sample` and `score_run` without `skipped` still raise on such a sample: no zero-word
    rows are ever written for them."""
    from dllm_planners.bench.spec import expand
    from dllm_planners.metrics.broken_words import ScoreReport

    langs = {item.id: item.lang for item in spec.items}
    bad = sorted(
        item_id
        for item_id, lang in langs.items()
        if lang not in LANGS and lang not in UNSUPPORTED_LANGS
    )
    if bad:
        more = " ..." if len(bad) > 5 else ""
        raise ValueError(
            f"broken_words@2 supports the languages {LANGS}; dataset items with another one: "
            f"{', '.join(bad[:5])}{more} (nothing was written)"
        )
    report = ScoreReport()
    pending: list[tuple[Path, list[dict[str, Any]]]] = []
    stale: list[Path] = []
    for cell in expand(spec):
        run_dir = Path(runs_dir) / cell.run_id
        out = rows_dir(spec.name, results_root) / f"{cell.run_id}.jsonl"
        if not (run_dir / "manifest.json").is_file():
            report.missing.append(cell.run_id)
            stale.append(out)
            continue
        manifest = trace_io.read_manifest(run_dir)
        if (manifest.get("experiment") or {}).get("cell_id") != cell.cell_id:
            report.mismatched.append(cell.run_id)
            stale.append(out)
            continue
        meta = {
            **default_meta(manifest),
            "experiment": spec.name,
            "cell_id": cell.cell_id,
            "model": cell.model,
            "setting": cell.slug,
            "seed": cell.seed,
        }
        cell_skipped: dict[str, int] = {}
        rows = score_run(
            run_dir,
            langs=langs,
            meta=meta,
            lexicon=lexicon,
            tokenizer_loader=tokenizer_loader,
            tau=tau,
            taus=taus,
            dup_skip_sentence_start=dup_skip_sentence_start,
            skipped=cell_skipped,
        )
        for sample_lang, n in cell_skipped.items():
            report.skipped[sample_lang] = report.skipped.get(sample_lang, 0) + n
        pending.append((out, rows))
        report.scored.append(cell.run_id)
        report.n_samples += sum(1 for r in rows if r["kind"] == "sample")
    # every cell was scored before anything is written: an error above left the old files as is
    for out in stale:
        out.unlink(missing_ok=True)
    for out, rows in pending:
        write_rows(out, rows)
    return report
