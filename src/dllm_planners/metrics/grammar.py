"""Grammar scorer `grammar@1` (secondary), Spanish and English. Decision:
specs/comparison_experiment/decisions/02-metrics.md §1.2 ("LanguageTool GRAMMAR + CONFUSED_WORDS
matches per 100 words, within-language deltas only"; Ciro, 2026-11-02); research and sources:
vault/10-research/investigations/2026-11-02-language-fidelity-grammar.md.

PROVISIONAL definitions [hypothesis: not validated against human judgement]:
- text: the output cut at the first stop token, nothing else removed (math and LaTeX included);
- checker: a local LanguageTool server, release and settings pinned in `metrics/languagetool.py`;
  the language comes from the dataset item (es -> "es", en -> "en-US"), no default;
- counted: matches whose category id is in `COUNTED_CATEGORIES[lang]`, {GRAMMAR, CONFUSED_WORDS}
  in both languages, literally the decided set. In LanguageTool 6.8 Spanish has no
  CONFUSED_WORDS category in its XML rules (its confusions are `CONFUSIONS`, agreement is
  `AGREEMENT_NOUNS` / `AGREEMENT_VERBS`; only one Java rule with 3 entries lands in
  CONFUSED_WORDS) [sourced: languagetool v6.8 es/grammar.xml, style.xml, Java rules], so the
  Spanish count covers far fewer rules than the English one: compare within a language only.
  Every match is stored (rule id, category, issue type, offset, length, text), so another
  category set can be aggregated without a rescore;
- rate: counted matches per 100 words, words = the words `broken_words@2` scores (not excluded
  by `metrics/words.py`).

Rows (one per sample) go to `results/<exp>/metrics/grammar@1/<run_id>.jsonl`;
`analysis/grammar.py` summarises them."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from dllm_planners.metrics import sample_scoring
from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT
from dllm_planners.metrics.broken_words import TokenizerLoader
from dllm_planners.metrics.languagetool import Checker, LanguageToolChecker

SCORER = "grammar@1"
LANGS = ("es", "en")
COUNTED_CATEGORIES: dict[str, frozenset[str]] = {
    "es": frozenset({"GRAMMAR", "CONFUSED_WORDS"}),
    "en": frozenset({"GRAMMAR", "CONFUSED_WORDS"}),
}


@lru_cache(maxsize=1)
def get_checker() -> LanguageToolChecker:
    return LanguageToolChecker()


def score_sample(
    result: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    lang: str | None,
    meta: Mapping[str, Any] | None = None,
    checker: Checker | None = None,
) -> list[dict[str, Any]]:
    """The one row of a sample (see the module doc)."""
    lang = sample_scoring.check_lang(SCORER, lang, LANGS)
    checker = checker or get_checker()
    st = sample_scoring.sample_text(result, manifest)
    counted_set = COUNTED_CATEGORIES[lang]
    found = checker.check(st.text, lang) if st.text.strip() else []
    matches = [{**m, "counted": m["category"] in counted_set} for m in found]
    n_counted = sum(1 for m in matches if m["counted"])
    row = {
        **sample_scoring.base_fields(SCORER, result, manifest, lang, meta, st),
        **checker.info(lang),
        "counted_categories": sorted(counted_set),
        "n_matches": len(matches),
        "n_counted": n_counted,
        "counted_per_100_words": 100.0 * n_counted / st.n_words if st.n_words else None,
        "category_counts": dict(sorted(Counter(m["category"] for m in matches).items())),
        "matches": matches,
    }
    return [row]


def _sample_scorer(checker: Checker | None) -> sample_scoring.SampleScorer:
    def score(result, manifest, lang, meta):
        return score_sample(result, manifest, lang=lang, meta=meta, checker=checker)

    return score


def score_run(
    run_dir: Path,
    *,
    langs: Mapping[str, str] | None = None,
    lang: str | None = None,
    meta: Mapping[str, Any] | None = None,
    checker: Checker | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
) -> list[dict[str, Any]]:
    return sample_scoring.score_run(
        run_dir,
        _sample_scorer(checker),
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
    checker: Checker | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
) -> Any:
    """results/<exp>/metrics/grammar@1/<run_id>.jsonl for every cell of a spec."""
    own = checker is None
    checker = checker or LanguageToolChecker()
    try:
        return sample_scoring.score_experiment(
            spec,
            SCORER,
            LANGS,
            _sample_scorer(checker),
            runs_dir=runs_dir,
            results_root=results_root,
            tokenizer_loader=tokenizer_loader,
        )
    finally:
        if own:
            checker.close()
