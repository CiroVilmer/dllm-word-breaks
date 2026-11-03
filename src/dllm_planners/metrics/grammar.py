"""Grammar scorer `grammar@1` (secondary), Spanish and English. Decision:
specs/comparison_experiment/decisions/02-metrics.md §1.2 ("LanguageTool GRAMMAR + CONFUSED_WORDS
matches per 100 words, within-language deltas only"; Ciro, 2026-11-02), amended by Ciro on
2026-11-02 to per-language categories (below; the spec file is updated separately); research and
sources:
vault/10-research/investigations/2026-11-02-language-fidelity-grammar.md.

PROVISIONAL definitions [hypothesis: not validated against human judgement]:
- text: the output cut at the first stop token, special-token strings blanked with spaces
  (`sample_scoring.sample_text`; offsets stay offsets into `kept_text`), nothing else removed
  (math and LaTeX included);
- checker: a local LanguageTool server, release and settings pinned in `metrics/languagetool.py`;
  the language comes from the dataset item (es -> "es", en -> "en-US"), no default;
- counted: matches whose category id is in a category set. Two named sets (`CATEGORY_SETS`):
  `per_language` (the primary reading, decided by Ciro on 2026-11-02): es = GRAMMAR +
  AGREEMENT_NOUNS + AGREEMENT_VERBS + CONFUSIONS + CONFUSIONS2, en = GRAMMAR + CONFUSED_WORDS;
  `literal` (secondary): GRAMMAR + CONFUSED_WORDS in both languages, the set first decided. In
  LanguageTool 6.8 Spanish has no CONFUSED_WORDS category in its XML rules (only one Java rule
  with 3 entries lands there); its rules per category in es/grammar.xml are GRAMMAR 39,
  AGREEMENT_NOUNS 39, AGREEMENT_VERBS 11, CONFUSIONS 94, CONFUSIONS2 23, and in en/grammar.xml
  GRAMMAR 953, CONFUSED_WORDS 512 [measured: rule groups + standalone rules per category of the
  v6.8 XML, 2026-11-02, matching an independent count]. The two languages' sets cover different
  rules: compare within a language only. Every match is stored (rule id, category, issue type,
  offset, length, text) and every row carries the count of each named set (`counted_by_set`);
  `n_counted` / `counted_per_100_words` are the primary set's;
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
Categories = Mapping[str, frozenset[str]]
CATEGORY_SETS: dict[str, Categories] = {
    "per_language": {
        "es": frozenset(
            {"GRAMMAR", "AGREEMENT_NOUNS", "AGREEMENT_VERBS", "CONFUSIONS", "CONFUSIONS2"}
        ),
        "en": frozenset({"GRAMMAR", "CONFUSED_WORDS"}),
    },
    "literal": {
        "es": frozenset({"GRAMMAR", "CONFUSED_WORDS"}),
        "en": frozenset({"GRAMMAR", "CONFUSED_WORDS"}),
    },
}
PRIMARY_SET = "per_language"
COUNTED_CATEGORIES: Categories = CATEGORY_SETS[PRIMARY_SET]


def count_matches(
    matches: list[Mapping[str, Any]], counted_set: frozenset[str]
) -> list[dict[str, Any]]:
    return [{**m, "counted": m["category"] in counted_set} for m in matches]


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
    categories: Categories | None = None,
) -> list[dict[str, Any]]:
    """The one row of a sample (see the module doc)."""
    lang = sample_scoring.check_lang(SCORER, lang, LANGS)
    checker = checker or get_checker()
    st = sample_scoring.sample_text(result, manifest)
    counted_set = frozenset((categories or COUNTED_CATEGORIES)[lang])
    found = checker.check(st.text, lang) if st.text.strip() else []
    matches = count_matches(found, counted_set)
    n_counted = sum(1 for m in matches if m["counted"])
    row = {
        **sample_scoring.base_fields(SCORER, result, manifest, lang, meta, st),
        **checker.info(lang),
        "category_set": PRIMARY_SET if categories is None else "custom",
        "counted_categories": sorted(counted_set),
        "counted_by_set": {
            name: sum(1 for m in found if m["category"] in sets[lang])
            for name, sets in CATEGORY_SETS.items()
        },
        "n_matches": len(matches),
        "n_counted": n_counted,
        "counted_per_100_words": 100.0 * n_counted / st.n_words if st.n_words else None,
        "category_counts": dict(sorted(Counter(m["category"] for m in matches).items())),
        "matches": matches,
    }
    return [row]


def _sample_scorer(
    checker: Checker | None, categories: Categories | None = None
) -> sample_scoring.SampleScorer:
    def score(result, manifest, lang, meta):
        return score_sample(
            result, manifest, lang=lang, meta=meta, checker=checker, categories=categories
        )

    return score


def score_run(
    run_dir: Path,
    *,
    langs: Mapping[str, str] | None = None,
    lang: str | None = None,
    meta: Mapping[str, Any] | None = None,
    checker: Checker | None = None,
    categories: Categories | None = None,
    tokenizer_loader: TokenizerLoader | None = None,
) -> list[dict[str, Any]]:
    return sample_scoring.score_run(
        run_dir,
        _sample_scorer(checker, categories),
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
    categories: Categories | None = None,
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
            _sample_scorer(checker, categories),
            runs_dir=runs_dir,
            results_root=results_root,
            tokenizer_loader=tokenizer_loader,
        )
    finally:
        if own:
            checker.close()
