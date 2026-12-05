# ruff: noqa: E501
"""Translation extractor for FLORES+ outputs (Nemotron checkpoint 1 report; exploratory, not
preregistered). The official cut (OD-74) scores the first line of the output; Nemotron-Labs-
Diffusion-3B often opens with a label ("**Spanish sentence:**", "La oración en español sería:") and
puts the translation on the next line, or on the same line after the label. This module finds the
translation span in the output text (cut at the stop token) and cleans its markdown.

Rule, in order:
1. Strip leading whitespace; take the first line.
2. Label line: the line, without markdown marks (`*`, `_`, `` ` ``, `#`, `>`), ends with ":" and a
   later non-empty line exists -> move to the next non-empty line and repeat (at most 3 label lines).
   A label line with nothing after it -> no translation (empty span).
3. Inline label: the line starts with a short label (at most 12 words without markdown, no quote
   characters, holding one of the words in LABEL_WORDS) followed by ":" and more text -> the span
   starts after that ":".
4. The span ends at the end of that line (as OD-74, one line).
5. Cleaning (the scored text): drop every `*` and `` ` ``, drop a leading `#`/`>`/`- ` marker, strip,
   then drop one pair of quotes that wraps the whole span.
The span offsets refer to the text cut at the stop token, so word-level metrics can be restricted
to it. Self-checks: `python reports/experiment_2_nemotron/checkpoint_1/flores_extract.py`.
Research note: vault/10-research/investigations/2026-11-28-nemotron-checkpoint1-report.md.
Not reviewed by a human.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MARKS = re.compile(r"[*_`#>]")
LABEL_WORDS = re.compile(
    r"\b(sentence|translation|translated|translates|traducci[oó]n|traducida|traducido|"
    r"oraci[oó]n|frase|versi[oó]n|version)\b",
    re.IGNORECASE,
)
QUOTES = {'"': '"', "“": "”", "«": "»", "'": "'", "„": "“"}
MAX_LABEL_LINES = 3
MAX_LABEL_WORDS = 12


@dataclass(frozen=True)
class Extract:
    start: int  # span start in the text cut at the stop token
    end: int  # span end (exclusive)
    kind: str  # first_line | after_label_line | inline_label | no_translation
    text: str  # cleaned span: the text that is scored


def _core(line: str) -> str:
    return re.sub(r"\s+", " ", MARKS.sub("", line)).strip()


def _lines(text: str, pos: int):
    """(start, end) of each line of `text` from `pos` on."""
    while pos <= len(text):
        nl = text.find("\n", pos)
        end = len(text) if nl < 0 else nl
        yield pos, end
        if nl < 0:
            return
        pos = nl + 1


def clean(span: str) -> str:
    s = span.replace("*", "").replace("`", "").strip()
    s = re.sub(r"^(?:[#>]+\s*|-\s+)", "", s).strip()
    if len(s) >= 2 and s[0] in QUOTES and s[-1] == QUOTES[s[0]]:
        s = s[1:-1].strip()
    return s


def _is_label(label: str) -> bool:
    label = _core(label)
    return (
        bool(label)
        and not any(q in label for q in '"“”«»„')
        and len(label.split()) <= MAX_LABEL_WORDS
        and bool(LABEL_WORDS.search(label))
    )


VERB_LABEL = re.compile(
    r"^(?P<label>[^\"“«:\n]{3,160}?)\s+(?:is|would be|translates to|reads|se traduce como|sería|es)\s*:?\s*(?=[\"“«*])",
    re.IGNORECASE,
)


def _inline_label_end(line: str) -> int | None:
    """Offset where the translation starts after an inline label at the start of `line`, or None.
    Two forms: "<label>: <translation>" (any run of further colons and markdown marks after the
    colon is skipped, as in "**Spanish sentence:**: ...") and "<label> is "<translation>"" (the
    label followed by is / would be / translates to / sería ... and an opening quote or bold mark)."""
    colon = line.find(":")
    if colon > 0 and _is_label(line[:colon]):
        rest = re.match(r"[\s:*_]*", line[colon:])
        start = colon + rest.end()
        if _core(line[start:]):
            return start
    m = VERB_LABEL.match(line)
    if m and _is_label(m.group("label")) and _core(line[m.end() :]):
        return m.end()
    return None


def _norm(s: str) -> str:
    return re.sub(r"[\W_]+", " ", s.lower()).strip()


def extract(text: str, source: str | None = None) -> Extract:
    """The translation span of one output (`text` = output cut at the stop token). With `source`,
    a line that only repeats the source sentence (after a label) is skipped like a label line."""
    pos = len(text) - len(text.lstrip())
    lines = [(s, e) for s, e in _lines(text, pos)]
    i, kind, hops = 0, "first_line", 0
    src = _norm(source) if source else None
    # skip label lines (and a line that repeats the source after a label)
    while i < len(lines):
        s, e = lines[i]
        core = _core(text[s:e])
        later = [j for j in range(i + 1, len(lines)) if text[lines[j][0] : lines[j][1]].strip()]
        repeats_source = src is not None and hops > 0 and _norm(clean(text[s:e])) == src
        if (core.endswith(":") or repeats_source) and hops < MAX_LABEL_LINES:
            if not later:
                return Extract(e, e, "no_translation", "")
            i, kind, hops = later[0], "after_label_line", hops + 1
            continue
        break
    if i >= len(lines):
        return Extract(len(text), len(text), "no_translation", "")
    s, e = lines[i]
    cut = _inline_label_end(text[s:e])
    if cut is not None:
        s, kind = s + cut, "inline_label"
    return Extract(s, e, kind, clean(text[s:e]))


_CASES = [
    # (output, expected kind, expected cleaned text)
    (
        '\n**Spanish sentence:**  \n"Hoy tenemos ratones, que eran diabéticos," dijo él.  \n\n**Explanation:**  \n- x',
        "after_label_line",
        '"Hoy tenemos ratones, que eran diabéticos," dijo él.',
    ),
    (
        '\nHere’s a natural translation of the sentence:  \n\n**"Ahora tenemos ratones."**  \n\n### Key adjustments:',
        "after_label_line",
        "Ahora tenemos ratones.",
    ),
    (
        '** Spanish sentence:**   "Ahora tenemos os ratones."    \n\n**Explanation:**',
        "inline_label",
        "Ahora tenemos os ratones.",
    ),
    (
        "Spanish sentence: **Más de cuatro millones asistieron.**  \n\n**Explanation:**",
        "inline_label",
        "Más de cuatro millones asistieron.",
    ),
    (
        'Danius dijo: "Ahora mismo no estamos haciendo nada."',
        "first_line",
        'Danius dijo: "Ahora mismo no estamos haciendo nada."',
    ),
    (
        'The professor Pamela Ferguson from the University of Dundee noted: "It seems that."',
        "first_line",
        'The professor Pamela Ferguson from the University of Dundee noted: "It seems that."',
    ),
    ('**Spanish sentence:**:**  \n**"Como experto."**', "after_label_line", "Como experto."),
    ("**Spanish translation sentence:**", "no_translation", ""),
    (
        "Spanish sentence:  \n*Turquía también tomaría el control.*  \n\n**Explanation:**",
        "after_label_line",
        "Turquía también tomaría el control.",
    ),
    (
        'La frase en español sería: "Siminoff indicó que las ventas aumentaron."',
        "inline_label",
        "Siminoff indicó que las ventas aumentaron.",
    ),
    ('**Spanish sentence:**: "Hoy tenemos ratones."', "inline_label", "Hoy tenemos ratones."),
    ('The Spanish sentence is "Hoy tenemos ratones."', "inline_label", "Hoy tenemos ratones."),
    ('The sentence in English translates to "We have mice."', "inline_label", "We have mice."),
    ('He said the plan is "ready".', "first_line", 'He said the plan is "ready".'),
    (
        '"Currently, we have mice," she added.  \n\n**Key adjustments:**',
        "first_line",
        '"Currently, we have mice," she added.',
    ),
    (
        "**. Dr. Eh Ur, profesor de medicina.**  \n\n**Expl",
        "first_line",
        ". Dr. Eh Ur, profesor de medicina.",
    ),
]


def _selfcheck() -> None:
    for out, kind, want in _CASES:
        got = extract(out)
        assert (got.kind, got.text) == (kind, want), (out, got)
        assert got.text == clean(out[got.start : got.end]) or got.kind == "no_translation"
    rep = extract(
        "**English sentence:**\nWe now have mice.\n\n**Spanish translation:**\nAhora tenemos ratones.",
        source="We now have mice.",
    )
    assert rep.text == "Ahora tenemos ratones.", rep
    print(f"flores_extract: {len(_CASES)} self-checks passed")


if __name__ == "__main__":
    _selfcheck()
