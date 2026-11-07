"""`language_fidelity@1`: LCB's line-level language check (2406.20052 §2.2, `compute_metrics.py`)
with a fake identifier (no fastText, no model file)."""

import pytest

from dllm_planners.metrics import language_fidelity as lf
from tests.support.fake_identifier import FakeIdentifier
from tests.support.word_traces import make_manifest, make_result, toks

ES = "el perro corre muy rápido por el parque"
EN = "the dog runs very fast in the park"


def test_lcb_normalize_is_lcb_verbatim():
    # split on "\nQ:", strip, ASCII punctuation removed, em dash -> space, Arabic comma removed
    text = "  Hola, ¿qué tal?—bien.\nQ: next question  "
    assert lf.lcb_normalize(text) == "Hola ¿qué tal bien"
    assert lf.lcb_normalize("a،b (c) [d] $e$ \\f") == "ab c d e f"


def test_lines_of_at_least_five_whitespace_tokens_survive():
    text = "uno dos tres cuatro\nuno dos tres cuatro cinco\n\nuno, dos, tres, cuatro, cinco, seis"
    assert lf.lcb_lines(text) == ["uno dos tres cuatro cinco", "uno dos tres cuatro cinco seis"]


def test_strip_math_removes_numbers_operators_latex_and_keeps_newlines():
    text = "Janet tiene 16 huevos × 2 = 32\n$$x^2 +\n y$$ y luego \\frac{1}{2} más 3,5 ≤ 4"
    out = lf.strip_math(text)
    assert not any(ch.isdigit() for ch in out)
    assert "×" not in out and "≤" not in out and "frac" not in out and "=" not in out
    assert out.count("\n") == text.count("\n")
    assert lf.lcb_normalize(out).split() == ["Janet", "tiene", "huevos", "y", "luego", "más"]
    # without the stripping, LCB keeps the LaTeX command name and the digits as words
    assert "frac12" in lf.lcb_normalize(text).split()


def test_strip_math_does_not_touch_dollar_amounts_between_words():
    # inline $...$ is left to LCB's punctuation removal: MGSM has "$2 ... $3" in plain prose
    out = lf.strip_math("She pays $2 per egg and sells them for $3 each")
    assert out.split() == [
        "She",
        "pays",
        "$",
        "per",
        "egg",
        "and",
        "sells",
        "them",
        "for",
        "$",
        "each",
    ]


def test_langid_threshold_is_strict_and_below_is_unknown():
    ident = FakeIdentifier({"a b c d e": ("es", 0.3), "f g h i j": ("es", 0.31)})
    assert lf.langid(ident, "a b c d e") == ("unknown", "es", 0.3)
    assert lf.langid(ident, "f g h i j") == ("es", "es", 0.31)


def test_score_text_matches_lcb_per_response_fields():
    ident = FakeIdentifier.by_words()
    text = f"{ES}\n{EN}\ncorto\n{ES}"
    got = lf.score_text(text, "es", ident, reading="lcb")
    assert got["n_lines"] == 3 and got["n_line_errors"] == 1
    assert got["skipped"] is False and got["response_pass"] is False
    assert got["line_acc"] == pytest.approx(2 / 3)
    assert [line["detected"] for line in got["lines"]] == ["es", "en", "es"]
    assert [line["pass"] for line in got["lines"]] == [True, False, True]


def test_a_response_without_long_lines_is_skipped():
    got = lf.score_text("Sí.\n42\nNo sé", "es", FakeIdentifier.by_words(), reading="lcb")
    assert got["skipped"] is True and got["n_lines"] == 0
    assert got["response_pass"] is None and got["line_acc"] is None


def test_strip_math_reading_drops_number_only_lines_from_the_count():
    text = f"{ES}\n16 - 3 - 4 = 9 9 * 2 = 18"
    ident = FakeIdentifier.by_words()
    assert lf.score_text(text, "es", ident, reading="lcb")["n_lines"] == 2
    got = lf.score_text(text, "es", ident, reading="strip_math")
    assert got["n_lines"] == 1 and got["response_pass"] is True


def test_score_sample_cuts_at_stop_and_stores_both_readings():
    manifest = make_manifest("r1")
    words = ES.split()
    after = [(" " + w, 99) for w in EN.split()]
    result = make_result(toks(*words), after_stop=after)
    (row,) = lf.score_sample(result, manifest, lang="es", identifier=FakeIdentifier.by_words())
    assert row["scorer"] == lf.SCORER and row["lang"] == "es" and row["kind"] == "sample"
    assert row["kept_text"] == ES
    assert set(row["readings"]) == set(lf.READINGS)
    assert row["reading"] == lf.PRIMARY == "strip_math"
    assert row["response_pass"] is True and row["n_lines"] == 1
    assert row["threshold"] == 0.3 and row["min_words"] == 5
    assert row["n_words"] == len(words)


def test_missing_or_unsupported_language_is_an_error():
    result = make_result(toks(*ES.split()))
    with pytest.raises(ValueError, match="language"):
        lf.score_sample(result, make_manifest("r1"), lang=None, identifier=FakeIdentifier({}))
    with pytest.raises(ValueError, match="language"):
        lf.score_sample(result, make_manifest("r1"), lang="fr", identifier=FakeIdentifier({}))


def test_identifier_refuses_multiline_input():
    with pytest.raises(ValueError, match="one line"):
        lf.langid(FakeIdentifier({}), "a\nb")


def test_inline_dollar_rule_is_a_named_option():
    text = "Sea $x$ el número de huevos que quedan hoy\n$x + y = z + w + v$"
    keep = lf.lcb_lines(lf.strip_math(text))
    assert keep[-1].split() == ["x", "y", "z", "w", "v"]  # the known limitation (see the doc)
    strip = lf.lcb_lines(lf.strip_math(text, inline_dollar="strip"))
    assert [line.split() for line in strip] == ["Sea el número de huevos que quedan hoy".split()]
    assert lf.INLINE_DOLLAR == "keep"
    with pytest.raises(ValueError, match="inline_dollar"):
        lf.strip_math(text, inline_dollar="maybe")


def test_rows_record_the_expected_and_requested_language_and_the_options():
    result = make_result(toks(*ES.split()))
    ident = FakeIdentifier.by_words()
    (row,) = lf.score_sample(
        result, make_manifest("r1"), lang="es", identifier=ident, requested=("vi", "ifeval_doc")
    )
    assert row["expected_lang"] == "es" and row["requested_lang"] == "vi"
    assert row["requests_other_lang"] is True and row["requested_lang_source"] == "ifeval_doc"
    assert row["options"] == {"q_cut": False, "inline_dollar": "keep"}
    (plain,) = lf.score_sample(result, make_manifest("r1"), lang="es", identifier=ident)
    assert plain["requested_lang"] is None and plain["requests_other_lang"] is False
    (same,) = lf.score_sample(
        result, make_manifest("r1"), lang="es", identifier=ident, requested=("es", "ifeval_doc")
    )
    assert same["requests_other_lang"] is False


def test_special_token_strings_never_reach_the_identifier():
    ident = FakeIdentifier.by_words()
    tokens = toks(*ES.split()) + [("<|endoftext|>", 30)]
    (row,) = lf.score_sample(make_result(tokens), make_manifest("r1"), lang="es", identifier=ident)
    assert all("endoftext" not in line for line in ident.calls)
    assert row["n_special_blanked"] == 1 and "<|endoftext|>" in row["kept_text"]
