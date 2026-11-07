"""Language-fidelity scorer `language_fidelity@1`, Spanish and English. Decision:
specs/comparison_experiment/decisions/02-metrics.md §1.2 (Ciro, 2026-11-02); research and sources:
vault/10-research/investigations/2026-11-02-language-fidelity-grammar.md.

LCB's line-level check [sourced: Marchisio et al. 2406.20052 §2.2 and footnote 3; the settings are
those of `compute_metrics.py` at for-ai/language-confusion commit 0cfdbb4a, read line by line; a
verbatim copy is the oracle of the tests, tests/support/official_lcb.py]:
1. `lcb_normalize`: keep the text before the first "\\nQ:" (a quirk of LCB's few-shot format),
   strip, remove ASCII punctuation (`string.punctuation`), em dash -> space, remove the Arabic
   comma;
2. split on "\\n", tokens = `str.split()`; keep the lines with >= `MIN_WORDS` (5) tokens;
3. a response with no kept line is skipped (in no denominator);
4. each kept line: fastText `lid.176` top-1 label (`metrics/lid.py`); the line passes when the
   label is the expected language and its probability is > `THRESHOLD` (0.3, strict); below it
   the label is "unknown", an error;
5. per response: `response_pass` = every kept line passes (LCB's LPR counts these responses);
   `line_acc` = 1 - line errors / kept lines (LCB's `acc` averages it over responses).
LCB's word-level pass rate is not computed: its code skips it for Latin-script languages.

Two readings per row. `lcb` is LCB verbatim (always, whatever the options). `strip_math` (the
primary one) is the decided deviation [decided: 02-metrics.md §1.2; LCB filtered math and code
prompts out by hand, §2.4]: before step 1, `strip_math` replaces with a space (a newline if the
span had one, so lines stay lines):
- the math spans $$...$$, \\[...\\], \\(...\\);
- inline $...$ spans (one line) only with `inline_dollar="strip"`; the default `INLINE_DOLLAR` is
  "keep" (MGSM prose has "$2 ... $3" amounts, which a span rule would eat), so the content of an
  inline span stays and only its `$` goes, in LCB's punctuation step. Known limitation [measured:
  2026-11-02]: a Spanish response line "$x + y = z + w + v$" keeps 5 one-letter tokens and is
  detected as Polish (`pl`), a false failure; pending the human's decision on the rule;
- LaTeX commands (\\frac, \\times, ...), numbers (digits with . or , separators);
- the operators in `OPERATORS`: ASCII + * / = ^ < > and non-ASCII ones. "-" is not one of them:
  LCB's punctuation step removes it with no space (it joins hyphenated words, and "16 - 3"
  becomes two spaces once the digits are gone).
`q_cut` switches step 1's "\\nQ:" cut for the primary reading only. Its default `Q_CUT` is False
[decided: Ciro, 2026-11-02]: the primary reading does not cut, because the cut (an artefact of
LCB's few-shot format) would drop a FAQ-style answer after its first "Q:" line [measured: test];
the `lcb` reading keeps LCB's cut. `inline_dollar` is pending the human's decision. Both are
recorded in every row (`options`).

The text scored is the output cut at the first stop token, with special-token strings blanked
(`sample_scoring.sample_text`). The expected language is the dataset item's (`expected_lang`);
`requested_lang` is the language an IFEval item explicitly asks the answer to be in
(`language:response_language`, from lm-eval's doc, `metrics/response_language.py`), and
`requests_other_lang` flags items whose requested language differs: there, a correct answer is a
fidelity failure, so the summary reports every rate with and without them. PROVISIONAL
[hypothesis: the stripping rules were chosen before looking at model outputs, not validated].

Rows (one per sample) go to `results/<exp>/metrics/language_fidelity@1/<run_id>.jsonl`;
`analysis/language_fidelity.py` summarises them."""

from __future__ import annotations

import re
import string
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from dllm_planners.metrics import sample_scoring
from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT
from dllm_planners.metrics.broken_words import TokenizerLoader
from dllm_planners.metrics.lid import Identifier, get_identifier
from dllm_planners.metrics.response_language import Requested, requested_languages

SCORER = "language_fidelity@1"
LANGS = ("es", "en")
THRESHOLD = 0.3
MIN_WORDS = 5
UNKNOWN = "unknown"
READINGS = ("strip_math", "lcb")
PRIMARY = "strip_math"
LCB_COMMIT = "0cfdbb4a64502648938c456b2fa9689968f22298"
Q_CUT = False  # no "\nQ:" cut in strip_math (decided: Ciro, 2026-11-02); `lcb` keeps LCB's
INLINE_DOLLAR = "keep"  # "keep" or "strip" inline $...$ spans in strip_math (pending the human)
INLINE_DOLLAR_RULES = ("keep", "strip")

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_MATH_SPAN_RE = re.compile(r"\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)", re.DOTALL)
_INLINE_DOLLAR_RE = re.compile(r"\$[^$\n]+\$")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
OPERATORS = "+*/=^<>×÷−±∓≤≥≠≈≡∝√∑∏∫∞·∙→←↔⇒⇔∈∉⊂⊃∪∩∀∃°"
_OPERATOR_RE = re.compile("[" + re.escape(OPERATORS) + "]")


def lcb_normalize(text: str, *, q_cut: bool = True) -> str:
    """`normalize` of LCB's compute_metrics.py, verbatim (with `q_cut=False`, without its
    "\\nQ:" cut)."""
    if q_cut:
        text = text.split("\nQ:")[0]
    text = text.strip()
    text = text.translate(_PUNCT_TABLE)
    text = text.replace("—", " ")
    text = text.replace("،", "")
    return text


def _blank(m: re.Match) -> str:
    return "\n" if "\n" in m.group(0) else " "


def strip_math(text: str, *, inline_dollar: str = INLINE_DOLLAR) -> str:
    """Remove math spans, LaTeX commands, numbers and operators (see the module doc)."""
    if inline_dollar not in INLINE_DOLLAR_RULES:
        raise ValueError(f"inline_dollar must be one of {INLINE_DOLLAR_RULES}")
    text = _MATH_SPAN_RE.sub(_blank, text)
    if inline_dollar == "strip":
        text = _INLINE_DOLLAR_RE.sub(_blank, text)
    text = _LATEX_CMD_RE.sub(" ", text)
    text = _NUMBER_RE.sub(" ", text)
    return _OPERATOR_RE.sub(" ", text)


def lcb_lines(text: str, *, q_cut: bool = True) -> list[str]:
    """LCB's kept lines of a response: normalised, split on newlines, >= MIN_WORDS tokens."""
    lines = lcb_normalize(text, q_cut=q_cut).split("\n")
    return [line for line in lines if len(line.split()) >= MIN_WORDS]


def langid(identifier: Identifier, line: str) -> tuple[str, str, float]:
    """(LCB label, raw top-1 label, probability): the label is "unknown" unless prob > 0.3."""
    if "\n" in line:
        raise ValueError("langid processes one line at a time (remove '\\n')")
    label, prob = identifier.predict(line)
    return (label if prob > THRESHOLD else UNKNOWN), label, float(prob)


def score_text(
    text: str,
    lang: str,
    identifier: Identifier,
    *,
    reading: str,
    q_cut: bool = Q_CUT,
    inline_dollar: str = INLINE_DOLLAR,
) -> dict[str, Any]:
    """One reading of one response: its kept lines with their labels, and LCB's per-response
    fields (`response_pass`, `line_acc`; both None when the response is skipped). The options
    apply to `strip_math` only; `lcb` is always LCB verbatim."""
    if reading not in READINGS:
        raise ValueError(f"unknown reading {reading!r}, one of {READINGS}")
    if reading == "strip_math":
        kept = lcb_lines(strip_math(text, inline_dollar=inline_dollar), q_cut=q_cut)
    else:
        kept = lcb_lines(text)
    lines = []
    for line in kept:
        detected, top, prob = langid(identifier, line)
        passed = detected == lang
        lines.append(
            {"text": line, "detected": detected, "label": top, "prob": prob, "pass": passed}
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


def requested_fields(lang: str, requested: Requested | None) -> dict[str, Any]:
    """`expected_lang` (the item's), `requested_lang` (what the item asks for, None when it asks
    for nothing or was not checked), `requested_lang_source`, `requests_other_lang`."""
    req_lang, source = requested if requested is not None else (None, None)
    return {
        "expected_lang": lang,
        "requested_lang": req_lang,
        "requested_lang_source": source,
        "requests_other_lang": req_lang is not None and req_lang != lang,
    }


def score_sample(
    result: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    lang: str | None,
    meta: Mapping[str, Any] | None = None,
    identifier: Identifier | None = None,
    requested: Requested | None = None,
    q_cut: bool = Q_CUT,
    inline_dollar: str = INLINE_DOLLAR,
) -> list[dict[str, Any]]:
    """The one row of a sample: the primary reading's fields at the top level, every reading
    under `readings`. `requested`: (language, source) of what the item asks for, if known."""
    lang = sample_scoring.check_lang(SCORER, lang, LANGS)
    identifier = identifier or get_identifier()
    st = sample_scoring.sample_text(result, manifest)
    opts = {"q_cut": q_cut, "inline_dollar": inline_dollar}
    readings = {r: score_text(st.text, lang, identifier, reading=r, **opts) for r in READINGS}
    primary = readings[PRIMARY]
    row = {
        **sample_scoring.base_fields(SCORER, result, manifest, lang, meta, st),
        **requested_fields(lang, requested),
        "reading": PRIMARY,
        "threshold": THRESHOLD,
        "min_words": MIN_WORDS,
        "options": opts,
        "lcb_commit": LCB_COMMIT,
        **identifier.info(),
        **{k: v for k, v in primary.items() if k != "lines"},
        "readings": readings,
    }
    return [row]


def _sample_scorer(
    identifier: Identifier | None,
    requested: Mapping[str, Requested] | None,
    opts: Mapping[str, Any],
) -> sample_scoring.SampleScorer:
    def score(result, manifest, lang, meta):
        req = (requested or {}).get(result["sample_id"])
        return score_sample(
            result, manifest, lang=lang, meta=meta, identifier=identifier, requested=req, **opts
        )

    return score


def score_run(
    run_dir: Path,
    *,
    langs: Mapping[str, str] | None = None,
    lang: str | None = None,
    meta: Mapping[str, Any] | None = None,
    identifier: Identifier | None = None,
    requested: Mapping[str, Requested] | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
    q_cut: bool = Q_CUT,
    inline_dollar: str = INLINE_DOLLAR,
) -> list[dict[str, Any]]:
    opts = {"q_cut": q_cut, "inline_dollar": inline_dollar}
    return sample_scoring.score_run(
        run_dir,
        _sample_scorer(identifier, requested, opts),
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
    requested: Mapping[str, Requested] | None = None,
    doc_loader: Callable[[str, str], Any] | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
    q_cut: bool = Q_CUT,
    inline_dollar: str = INLINE_DOLLAR,
) -> Any:
    """results/<exp>/metrics/language_fidelity@1/<run_id>.jsonl for every cell of a spec.
    `requested` ({item id: (language, source)}) defaults to `requested_languages(spec.items)`,
    which reads the IFEval docs through lm-eval (`doc_loader` replaces that, for tests)."""
    if inline_dollar not in INLINE_DOLLAR_RULES:
        raise ValueError(f"inline_dollar must be one of {INLINE_DOLLAR_RULES}")
    bad = sorted(item.id for item in spec.items if item.lang not in LANGS)
    if not bad:  # an unsupported language is reported by sample_scoring before any loading
        if identifier is None:
            identifier = get_identifier()  # fail before any scoring if the model is missing
        if requested is None:
            requested = requested_languages(spec.items, doc_loader=doc_loader)
    return sample_scoring.score_experiment(
        spec,
        SCORER,
        LANGS,
        _sample_scorer(identifier, requested, {"q_cut": q_cut, "inline_dollar": inline_dollar}),
        runs_dir=runs_dir,
        results_root=results_root,
        tokenizer_loader=tokenizer_loader,
    )
