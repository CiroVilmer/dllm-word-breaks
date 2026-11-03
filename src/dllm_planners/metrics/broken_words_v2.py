"""Broken-word scorer `broken_words@2`, in Spanish and English, next to `broken_words@1` (which is
left unchanged). Decision: specs/comparison_experiment/decisions/02-metrics.md §1.2 (Ciro,
2026-11-02); research and sources: vault/10-research/investigations/2026-11-02-broken-words-v2.md.

PROVISIONAL definitions [hypothesis: not validated against human annotation; the gate is
02-metrics.md §5]:
- Words, normalisation, skip reasons, pieces and the cut at the stop token are v1's
  (`metrics/words.py`); they do not depend on the language. Excluded words (special,
  cut_by_length, no_letters) are left out of every count. The language of a sample comes from the
  dataset item (`DatasetItem.lang`); there is no default.
- v2-only changes to v1's words (v1 is untouched): extra skip reasons for words without one,
  `url` (http(s)://, www.), `email` (x@y.z), `latex` (a backslash, $, ^, braces or _{), and
  `glued` (a lowercase letter, sentence punctuation, then a capital: "positivos.Sin", a missing
  space); skipped words stay in the word count but are not dictionary-checked, like v1's proper
  nouns. A piece whose text is empty or whitespace (a byte fragment of a multi-byte character,
  e.g. LLaDA's "¡") is not counted: `multi_token`, `co_revealed`, `reveal_fwds` and `min_conf` use
  the pieces with text only (`n_empty_pieces` counts the others).
- Lexicon of language L at tau: the word is in Hunspell(L) (union of `metrics/hunspell.py`
  `LANG_DICTS[L]`; looked up with its original case first, then lowercased, and in English also
  with ’ replaced by '), or its wordfreq Zipf in L is >= tau, or it has a hyphen and every part
  is in the lexicon.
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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT, metrics_dir, write_rows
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
    EXCLUDED,
    PUNCT,
    Word,
    cut_at_stop,
    reveal_fwds,
    sample_words,
    sentence_context,
    strip_punct,
)
from dllm_planners.trace import io as trace_io

SCORER = "broken_words@2"
LANGS = ("es", "en")
OTHER_LANG = {"es": "en", "en": "es"}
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
SKIP_GLUED = "glued"
_URL_RE = re.compile(r"(?i)^(?:https?://|www\.)\S")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
_LATEX_RE = re.compile(r"[\\$^{}]|_\{")
_GLUED_RE = re.compile(r"[a-záéíóúñü][.!?…][A-ZÁÉÍÓÚÑÜ¿¡]")


def v2_skip(word: Word) -> str | None:
    """A v2-only skip reason for a word v1 does not skip (see the module doc), or None."""
    core = strip_punct(word.raw)
    if _URL_RE.match(core):
        return SKIP_URL
    if _EMAIL_RE.match(core):
        return SKIP_EMAIL
    if _LATEX_RE.search(word.raw):
        return SKIP_LATEX
    if _GLUED_RE.search(core):
        return SKIP_GLUED
    return None


def text_pieces(word: Word) -> list[Mapping[str, Any]]:
    """The word's pieces whose text is not empty or whitespace."""
    return [p for p, x in zip(word.pieces, word.piece_texts, strict=True) if x.strip()]


def tau_key(tau: float) -> str:
    """The `by_tau` key of a tau: `repr` of the float (1.5 -> "1.5", 2 -> "2.0")."""
    return repr(float(tau))


def rows_dir(exp: str, results_root: Path = DEFAULT_RESULTS_ROOT) -> Path:
    return metrics_dir(exp, results_root) / SCORER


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
        import wordfreq

        return float(wordfreq.zipf_frequency(norm, lang))

    def prefix_words(self, lang: str) -> tuple[str, ...]:
        if lang not in self._prefix:
            import wordfreq

            words = (
                w
                for w in wordfreq.iter_wordlist(lang)
                if w.isalpha() and wordfreq.zipf_frequency(w, lang) >= PREFIX_ZIPF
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
        **(meta or default_meta(manifest)),
        "sample_id": result["sample_id"],
        "lang": lang,
    }
    stop_ids = set(manifest["model"]["stop_ids"])
    special = stop_ids | {manifest["model"]["mask_id"]}
    words = sample_words(result, stop_ids=stop_ids, special_ids=special)
    for w in words:
        if w.skip is None:
            w.skip = v2_skip(w)
    _, text = cut_at_stop(result, stop_ids)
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
            dup_raw = w.norm == prev.norm
            dup_decided = dup_raw and w.norm not in DUP_ALLOWLIST[lang]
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
    kept, _ = cut_at_stop(result, stop_ids)
    sample_row = {
        **base,
        "kind": "sample",
        "stopped_by": result["stopped_by"],
        "n_generated": totals["n_generated"],
        "nfe_decode": totals["nfe_decode"],
        "n_kept": len(kept),
        "n_kept_fwds": len({int(t["reveal_fwd"]) for t in kept}),
        "n_words": sum(1 for r in rows if r["skip"] not in EXCLUDED),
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
) -> list[dict[str, Any]]:
    """Rows of every finished sample of one run. The language of a sample is `langs[sample_id]`
    (from the dataset), else `lang`; a sample with neither is an error."""
    manifest = trace_io.read_manifest(Path(run_dir))
    loader = _load_once(tokenizer_loader)
    rows: list[dict[str, Any]] = []
    for sdir in sample_dirs(run_dir):
        result = ensure_char_spans(trace_io.read_result(sdir), manifest, loader)
        sample_lang = (langs or {}).get(result["sample_id"], lang)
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
    so a failure (an unsupported language, a sample without one, a bad trace) changes nothing."""
    from dllm_planners.bench.spec import expand
    from dllm_planners.metrics.broken_words import ScoreReport

    langs = {item.id: item.lang for item in spec.items}
    bad = sorted(item_id for item_id, lang in langs.items() if lang not in LANGS)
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
        rows = score_run(
            run_dir,
            langs=langs,
            meta=meta,
            lexicon=lexicon,
            tokenizer_loader=tokenizer_loader,
            tau=tau,
            taus=taus,
            dup_skip_sentence_start=dup_skip_sentence_start,
        )
        pending.append((out, rows))
        report.scored.append(cell.run_id)
        report.n_samples += sum(1 for r in rows if r["kind"] == "sample")
    # every cell was scored before anything is written: an error above left the old files as is
    for out in stale:
        out.unlink(missing_ok=True)
    for out, rows in pending:
        write_rows(out, rows)
    return report
