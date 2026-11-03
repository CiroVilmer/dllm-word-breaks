"""Language-fidelity scorer `language_fidelity@1`, Spanish and English. Decision:
specs/comparison_experiment/decisions/02-metrics.md §1.2 (Ciro, 2026-11-02); research and sources:
vault/10-research/investigations/2026-11-02-language-fidelity-grammar.md.

LCB's line-level check [sourced: Marchisio et al. 2406.20052 §2.2 and footnote 3; the settings are
those of `compute_metrics.py` at for-ai/language-confusion commit 0cfdbb4a, read line by line]:
1. `lcb_normalize`: keep the text before the first "\\nQ:" (a quirk of LCB's few-shot format,
   kept to stay faithful), strip, remove ASCII punctuation (`string.punctuation`), em dash ->
   space, remove the Arabic comma;
2. split on "\\n", tokens = `str.split()`; keep the lines with >= `MIN_WORDS` (5) tokens;
3. a response with no kept line is skipped (in no denominator);
4. each kept line: fastText `lid.176` top-1 label (`metrics/lid.py`); the line passes when the
   label is the expected language and its probability is > `THRESHOLD` (0.3, strict); below it
   the label is "unknown", an error;
5. per response: `response_pass` = every kept line passes (LCB's LPR counts these responses);
   `line_acc` = 1 - line errors / kept lines (LCB's `acc` averages it over responses).
LCB's word-level pass rate is not computed: its code skips it for Latin-script languages.

Deviation [decided: 02-metrics.md §1.2; LCB filtered math and code prompts out by hand, §2.4]:
the primary reading `strip_math` first removes LaTeX math spans ($$...$$, \\[...\\], \\(...\\)),
LaTeX commands (\\frac, \\times, ...), numbers and math operators (ASCII + * / = ^ < > and the
non-ASCII ones in `OPERATORS`), each replaced by a space (a newline if the span had one, so lines
stay lines). Inline $...$ is not removed as a span (MGSM prose has "$2 ... $3" amounts); its `$`
goes with LCB's punctuation step. "-" is left to LCB (it joins hyphenated words). Every row also
carries the `lcb` reading (LCB verbatim, no stripping), so the effect of the deviation can be read
without a rescore. PROVISIONAL [hypothesis: the stripping rules were chosen before looking at
model outputs, not validated].

Rows (one per sample) go to `results/<exp>/metrics/language_fidelity@1/<run_id>.jsonl`;
`analysis/language_fidelity.py` summarises them."""

from __future__ import annotations

import re
import string
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dllm_planners.metrics import sample_scoring
from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT
from dllm_planners.metrics.broken_words import TokenizerLoader
from dllm_planners.metrics.lid import Identifier, get_identifier

SCORER = "language_fidelity@1"
LANGS = ("es", "en")
THRESHOLD = 0.3
MIN_WORDS = 5
UNKNOWN = "unknown"
READINGS = ("strip_math", "lcb")
PRIMARY = "strip_math"
LCB_COMMIT = "0cfdbb4a64502648938c456b2fa9689968f22298"

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_MATH_SPAN_RE = re.compile(r"\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)", re.DOTALL)
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
OPERATORS = "+*/=^<>×÷−±∓≤≥≠≈≡∝√∑∏∫∞·∙→←↔⇒⇔∈∉⊂⊃∪∩∀∃°"
_OPERATOR_RE = re.compile("[" + re.escape(OPERATORS) + "]")


def lcb_normalize(text: str) -> str:
    """`normalize` of LCB's compute_metrics.py, verbatim."""
    text = text.split("\nQ:")[0].strip()
    text = text.translate(_PUNCT_TABLE)
    text = text.replace("—", " ")
    text = text.replace("،", "")
    return text


def strip_math(text: str) -> str:
    """Remove math spans, LaTeX commands, numbers and operators (see the module doc)."""
    text = _MATH_SPAN_RE.sub(lambda m: "\n" if "\n" in m.group(0) else " ", text)
    text = _LATEX_CMD_RE.sub(" ", text)
    text = _NUMBER_RE.sub(" ", text)
    return _OPERATOR_RE.sub(" ", text)


def lcb_lines(text: str) -> list[str]:
    """LCB's kept lines of a response: normalised, split on newlines, >= MIN_WORDS tokens."""
    return [line for line in lcb_normalize(text).split("\n") if len(line.split()) >= MIN_WORDS]


def langid(identifier: Identifier, line: str) -> tuple[str, str, float]:
    """(LCB label, raw top-1 label, probability): the label is "unknown" unless prob > 0.3."""
    if "\n" in line:
        raise ValueError("langid processes one line at a time (remove '\\n')")
    label, prob = identifier.predict(line)
    return (label if prob > THRESHOLD else UNKNOWN), label, float(prob)


def score_text(text: str, lang: str, identifier: Identifier, *, reading: str) -> dict[str, Any]:
    """One reading of one response: its kept lines with their labels, and LCB's per-response
    fields (`response_pass`, `line_acc`; both None when the response is skipped)."""
    if reading not in READINGS:
        raise ValueError(f"unknown reading {reading!r}, one of {READINGS}")
    source = strip_math(text) if reading == "strip_math" else text
    lines = []
    for line in lcb_lines(source):
        detected, top, prob = langid(identifier, line)
        lines.append(
            {
                "text": line,
                "detected": detected,
                "label": top,
                "prob": prob,
                "pass": detected == lang,
            }
        )
    errors = sum(1 for line in lines if not line["pass"])
    skipped = not lines
    return {
        "n_lines": len(lines),
        "n_line_errors": errors,
        "skipped": skipped,
        "response_pass": None if skipped else errors == 0,
        "line_acc": None if skipped else 1 - errors / len(lines),
        "lines": lines,
    }


def score_sample(
    result: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    lang: str | None,
    meta: Mapping[str, Any] | None = None,
    identifier: Identifier | None = None,
) -> list[dict[str, Any]]:
    """The one row of a sample: the primary reading's fields at the top level, every reading
    under `readings`."""
    lang = sample_scoring.check_lang(SCORER, lang, LANGS)
    identifier = identifier or get_identifier()
    st = sample_scoring.sample_text(result, manifest)
    readings = {r: score_text(st.text, lang, identifier, reading=r) for r in READINGS}
    primary = readings[PRIMARY]
    row = {
        **sample_scoring.base_fields(SCORER, result, manifest, lang, meta, st),
        "reading": PRIMARY,
        "threshold": THRESHOLD,
        "min_words": MIN_WORDS,
        "lcb_commit": LCB_COMMIT,
        **identifier.info(),
        **{k: v for k, v in primary.items() if k != "lines"},
        "readings": readings,
    }
    return [row]


def _sample_scorer(identifier: Identifier | None) -> sample_scoring.SampleScorer:
    def score(result, manifest, lang, meta):
        return score_sample(result, manifest, lang=lang, meta=meta, identifier=identifier)

    return score


def score_run(
    run_dir: Path,
    *,
    langs: Mapping[str, str] | None = None,
    lang: str | None = None,
    meta: Mapping[str, Any] | None = None,
    identifier: Identifier | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
) -> list[dict[str, Any]]:
    return sample_scoring.score_run(
        run_dir,
        _sample_scorer(identifier),
        langs=langs,
        lang=lang,
        meta=meta,
        tokenizer_loader=tokenizer_loader,
    )


def score_experiment(
    spec: Any,
    *,
    runs_dir: Path,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    identifier: Identifier | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
) -> Any:
    """results/<exp>/metrics/language_fidelity@1/<run_id>.jsonl for every cell of a spec."""
    if identifier is None and any(item.lang in LANGS for item in spec.items):
        identifier = get_identifier()  # fail before any scoring if the model is missing
    return sample_scoring.score_experiment(
        spec,
        SCORER,
        LANGS,
        _sample_scorer(identifier),
        runs_dir=runs_dir,
        results_root=results_root,
        tokenizer_loader=tokenizer_loader,
    )
