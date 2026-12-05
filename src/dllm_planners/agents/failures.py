"""Failure flags of the replies recorded in a persona session (engineering project, demo of
2026-12-12; design specs/engineering_project/2026-12-04-reply-failures-design.md). Automatic
detectors only, never a human judgement and never paper data: they cannot see a false fact or an
incoherent answer.

Per dLLM reply (read from the chat store's trace):
- `limit`: `stopped_by == "length"`, the reply hit max_new_tokens and was cut;
- `broken_word`: words that `broken_words@2` (det2, tau 1.5) marks broken: an adjacent duplicate,
  a splice of two words or a non-word; the word and its context are listed;
- `wrong_language`: `language_fidelity@1` fails (a line of 5+ words not identified as the
  persona's language with probability > 0.3);
- `loop`: the same `LOOP_N` words `LOOP_MIN` times or more (overlapping runs are one span, and
  the label counts the repeated unit: "«la» se repite 14 veces");
- `empty`: no letter in the reply (the other detectors are skipped).
Per persona message: `persona_echo`, the message repeats `ECHO_CHARS` or more characters of the
previous reply to that persona (the simulator continues the model's text instead of answering as
a user). Persona flags are the simulator's failures and are counted apart.

The research metrics are imported, never changed. They need the Hunspell dictionaries
(`scripts/fetch_dictionaries.py`) and fastText lid.176 (`scripts/fetch_lid.py`) in `.cache/`.
The thresholds of `loop` and `persona_echo` are provisional (Claude's call, 2026-12-04), written
into every failures.json."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Protocol

from dllm_planners.api.jsonl import read_jsonl

LOOP_N = 6
LOOP_MIN = 3
ECHO_CHARS = 40
NOTE = (
    "detectores automáticos, sin revisión humana: no ven errores de contenido (datos falsos, "
    "incoherencias); corridas exploratorias, nunca datos del paper"
)
KINDS = ("limit", "broken_word", "wrong_language", "loop", "empty")
PERSONA_KINDS = ("persona_echo",)
_WORD = re.compile(r"\w+", re.UNICODE)
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


@dataclass(frozen=True)
class Scorers:
    """The detectors that need resources, injectable for tests."""

    text: Callable[[Mapping, Mapping], str]  # the reply's text before the stop token
    broken: Callable[[Mapping, Mapping, str], list[dict]]  # broken_words@2 rows
    language: Callable[[Mapping, Mapping, str], dict]  # the language_fidelity@1 row
    # whether one line of the reply fails language_fidelity@1 on its own (to place the flag)
    line_fails: Callable[[str, str], bool] | None = None


class TraceSource(Protocol):
    def trace(self, request_id: str) -> tuple[Mapping, Mapping] | None:
        """(result, manifest) of a reply, or None when the store does not have it."""


def default_scorers() -> Scorers:
    from dllm_planners.metrics import broken_words_v2, language_fidelity, sample_scoring
    from dllm_planners.metrics.lid import get_identifier

    lexicon = broken_words_v2.get_lexicon()
    identifier = get_identifier()
    return Scorers(
        text=lambda result, manifest: sample_scoring.sample_text(result, manifest).text,
        broken=lambda result, manifest, lang: broken_words_v2.score_sample(
            result, manifest, lang=lang, meta={}, lexicon=lexicon
        ),
        language=lambda result, manifest, lang: language_fidelity.score_sample(
            result, manifest, lang=lang, meta={}, identifier=identifier
        )[0],
        line_fails=lambda line, lang: (
            language_fidelity.score_text(line, lang, identifier, reading=language_fidelity.PRIMARY)[
                "n_line_errors"
            ]
            > 0
        ),
    )


def detectors() -> dict[str, Any]:
    return {
        "limit": "trace stopped_by == length",
        "broken_word": "broken_words@2 det2, tau 1.5 (duplicate, splice, non_word)",
        "wrong_language": "language_fidelity@1 response_pass false (fastText lid.176, p > 0.3)",
        "loop": {"words": LOOP_N, "min_repeats": LOOP_MIN},
        "empty": "no letter before the stop token",
        "persona_echo": {"min_shared_chars": ECHO_CHARS},
    }


def _period(gram: tuple[str, ...]) -> int:
    """The shortest unit the phrase repeats: ("la",) * 6 -> 1, ("a", "b") * 3 -> 2."""
    return next(
        p
        for p in range(1, len(gram) + 1)
        if all(gram[i] == gram[i + p] for i in range(len(gram) - p))
    )


def loop_flag(text: str) -> dict | None:
    """A `LOOP_N`-word phrase found `LOOP_MIN` times or more. Its occurrences may overlap ("la la
    la ..."), so the flag reports the repeated unit ("la") and each run of overlapping
    occurrences as one span: the label's count is the unit's repeats inside the spans, so it
    always matches what is highlighted."""
    matches = list(_WORD.finditer(text))
    words = [m.group(0).lower() for m in matches]
    grams = Counter(tuple(words[i : i + LOOP_N]) for i in range(len(words) - LOOP_N + 1))
    if not grams:
        return None
    gram, n = grams.most_common(1)[0]
    if n < LOOP_MIN:
        return None
    starts = [i for i in range(len(words) - LOOP_N + 1) if tuple(words[i : i + LOOP_N]) == gram]
    regions: list[list[int]] = []  # word index ranges [first, last], overlapping runs merged
    for i in starts:
        if regions and i <= regions[-1][1]:
            regions[-1][1] = i + LOOP_N - 1
        else:
            regions.append([i, i + LOOP_N - 1])
    period = _period(gram)
    unit = " ".join(gram[:period])
    repeats = sum((last - first + 1) // period for first, last in regions)
    return {
        "kind": "loop",
        "phrase": unit,
        "repeats": repeats,
        "spans": [[matches[a].start(), matches[b].end()] for a, b in regions],
        "label": f"Bucle: «{unit}» se repite {repeats} veces",
    }


def echo_flag(message: str, previous_reply: str | None) -> dict | None:
    if not previous_reply or not message:
        return None
    m = SequenceMatcher(None, message, previous_reply, autojunk=False).find_longest_match(
        0, len(message), 0, len(previous_reply)
    )
    if m.size < ECHO_CHARS:
        return None
    shared = message[m.a : m.a + m.size]
    return {
        "kind": "persona_echo",
        "chars": m.size,
        "shared": shared,
        "spans": [[m.a, m.a + m.size]],
        "label": f"La persona copia {m.size} caracteres de la respuesta anterior",
    }


def _line_spans(text: str, lang: str, scorers: Scorers) -> list[list[int]]:
    """Character spans of the reply's lines that fail on their own: where to show the flag. A math
    span across lines can make this differ from the whole-reply verdict."""
    if scorers.line_fails is None:
        return []
    spans, start = [], 0
    for line in text.split("\n"):
        if line.strip() and scorers.line_fails(line, lang):
            spans.append([start, start + len(line)])
        start += len(line) + 1
    return spans


def reply_flags(result: Mapping, manifest: Mapping, lang: str | None, scorers: Scorers) -> list:
    """The flags of one reply, in the order of `KINDS`."""
    flags: list[dict] = []
    if result.get("stopped_by") == "length":
        flags.append({"kind": "limit", "label": "Cortada en el límite de tokens"})
    text = scorers.text(result, manifest)
    if not _LETTER.search(text):
        flags.append({"kind": "empty", "label": "Respuesta vacía"})
        return flags
    if lang is not None:
        words = [
            {
                "word": r["word"],
                "context": r.get("context"),
                "subtype": r.get("subtype"),
                "start": r.get("char_start"),
                "end": r.get("char_end"),
            }
            for r in scorers.broken(result, manifest, lang)
            if r.get("kind") == "word" and r.get("broken") is True
        ]
        if words:
            shown = ", ".join(f"«{w['word']}»" for w in words[:5])
            flags.append(
                {
                    "kind": "broken_word",
                    "words": words,
                    "label": f"Palabras rotas o repetidas ({len(words)}): {shown}",
                }
            )
        row = scorers.language(result, manifest, lang)
        if row.get("response_pass") is False:
            flags.append(
                {
                    "kind": "wrong_language",
                    "line_errors": row.get("n_line_errors"),
                    "lines": row.get("n_lines"),
                    "label": f"Líneas en otro idioma: {row.get('n_line_errors')} de "
                    f"{row.get('n_lines')}",
                    "spans": _line_spans(text, lang, scorers),
                }
            )
    loop = loop_flag(text)
    if loop:
        flags.append(loop)
    return flags


def _events(session: Path) -> list[dict]:
    rows, _ = read_jsonl(session / "personas.jsonl")
    return [r for r in rows if isinstance(r.get("kind"), str)]  # numbered as the sessions API does


def _tally(items: list[dict]) -> dict:
    return dict(Counter(f["kind"] for item in items for f in item["flags"]))


def session_failures(session: Path, store: TraceSource, scorers: Scorers) -> dict:
    """Flags of every reply and persona message of one session, and their counts."""
    events = _events(session)
    start = next((e for e in events if e["kind"] == "start"), {})
    langs = {p["id"]: p.get("lang") for p in start.get("personas") or [] if isinstance(p, dict)}
    replies: dict[str, dict] = {}
    persona_messages: dict[str, dict] = {}
    last_reply: dict[str, str] = {}
    n_messages = 0
    for index, e in enumerate(events):
        persona = e.get("persona")
        if e["kind"] == "message":
            n_messages += 1
            flag = echo_flag(str(e.get("text") or ""), last_reply.get(persona))  # spans: event text
            if flag:
                persona_messages[str(index)] = {"persona": persona, "flags": [flag]}
        elif e["kind"] == "reply" and isinstance(e.get("request_id"), str):
            rid = e["request_id"]
            last_reply[persona] = str(e.get("text") or "")
            lang = langs.get(persona)
            trace = store.trace(rid)
            entry = {"persona": persona, "lang": lang, "missing_trace": trace is None, "flags": []}
            if trace is not None:
                result, manifest = trace
                entry["flags"] = reply_flags(result, manifest, lang, scorers)
                entry["text"] = scorers.text(result, manifest)  # the text the spans index
                entry["stopped_by"] = result.get("stopped_by")
            replies[rid] = entry
    scored = [r for r in replies.values() if not r["missing_trace"]]
    by_lang: dict[str, dict] = {}
    for lang in sorted({r["lang"] for r in scored if r["lang"]}):
        items = [r for r in scored if r["lang"] == lang]
        by_lang[lang] = {
            "replies": len(items),
            "flagged": sum(1 for r in items if r["flags"]),
            "by_kind": _tally(items),
        }
    return {
        "note": NOTE,
        "detectors": detectors(),
        "replies": replies,
        "persona_messages": persona_messages,
        "counts": {
            "replies": len(replies),
            "scored": len(scored),
            "flagged": sum(1 for r in scored if r["flags"]),
            "by_kind": _tally(scored),
            "by_lang": by_lang,
        },
        "persona_counts": {
            "messages": n_messages,
            "flagged": len(persona_messages),
            "by_kind": _tally(list(persona_messages.values())),
        },
    }


class StoreTraces:
    """The chat store's traces, by request id (`serving.store.ServerStore`)."""

    def __init__(self, chat_dir: Path) -> None:
        from dllm_planners.serving.store import ServerStore
        from dllm_planners.trace import io as trace_io

        self.store = ServerStore(chat_dir)
        self._io = trace_io

    def trace(self, request_id: str) -> tuple[Mapping, Mapping] | None:
        record = self.store.record(request_id)
        if record is None or record.run_id is None:
            return None
        run = self.store.runs_dir / record.run_id
        sample = run / "samples" / request_id
        if not (sample / "result.json").is_file():
            return None
        return self._io.read_result(sample), self._io.read_manifest(run)
