"""`grammar@1` with a real local LanguageTool server (skipped unless Java >= 17 is on the PATH and
the pinned release was fetched with `scripts/fetch_languagetool.py`). Starts a JVM (~10-20 s);
never calls the public API."""

import pytest

from dllm_planners.metrics import languagetool as lt

JAVA_OK, JAVA_REASON = lt.java_status()
pytestmark = [
    pytest.mark.skipif(not JAVA_OK, reason=f"grammar@1 needs Java: {JAVA_REASON}"),
    pytest.mark.skipif(
        not lt.installed(), reason=f"LanguageTool {lt.LT_VERSION} not fetched ({lt.FETCH_HINT})"
    ),
]


@pytest.fixture(scope="module")
def checker():
    c = lt.LanguageToolChecker()
    yield c
    c.close()


def test_an_agreement_error_is_a_grammar_match_in_english(checker):
    matches = checker.check("He go to school every day.", "en")
    assert any(m["category"] == "GRAMMAR" for m in matches)


def test_clean_text_has_no_grammar_match(checker):
    assert not [
        m
        for m in checker.check("She goes to school every day.", "en")
        if m["category"] in ("GRAMMAR", "CONFUSED_WORDS")
    ]
    es = checker.check("Ella va a la escuela todos los días.", "es")
    assert not [m for m in es if m["category"] == "GRAMMAR"]


def test_results_are_deterministic_across_checks(checker):
    text = "Los niños juega en el parque. Their going to the store tomorrow."
    first = checker.check(text, "es"), checker.check(text, "en")
    assert first == (checker.check(text, "es"), checker.check(text, "en"))


def test_info_pins_the_release(checker):
    info = checker.info("es")
    assert info["lt_version"] == lt.LT_VERSION and info["lt_language"] == "es"
    assert info["lt_package"] == f"{lt.LT_PACKAGE}=={lt.LT_PACKAGE_VERSION}"
