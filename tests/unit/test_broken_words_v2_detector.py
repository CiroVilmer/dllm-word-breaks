"""Detector fixes of 2026-11-10 for `broken_words@2` (audit of the 2026-11-09 pilot outputs, agent
judgment, not human labels): duplicates need adjacency, words in another script are excluded and
counted apart, HTML and code are skipped as markup. Examples are the audit's. Note:
vault/10-research/investigations/2026-11-10-broken-words-v2-detector-fixes.md."""

import pytest

from dllm_planners.metrics import broken_words_v2 as v2
from tests.support.fake_lexicon import fake_lexicon
from tests.support.word_traces import make_manifest, make_result, toks

LEX = fake_lexicon()


def words(tokens, lang="es", lexicon=LEX, **kw):
    rows = v2.score_sample(make_result(tokens), make_manifest(), lang=lang, lexicon=lexicon, **kw)
    return [r for r in rows if r["kind"] == "word"]


def test_stamp_names_the_detector_version():
    assert v2.WORDS_STAMP == "letters+nlcut+det2"


def test_a_repeat_across_digits_or_operators_is_not_a_duplicate():
    # "minutos + 20 minutos" (audit)
    rows = words(toks("pasan", "minutos", "+", "20", "minutos", "después"))
    assert [r["word"] for r in rows] == ["pasan", "minutos", "minutos", "después"]
    assert rows[2]["dup_raw"] is False and rows[2]["dup"] is False
    # "x = 110 - 10\n2x" (audit): digits between the two x
    rows = words(toks("x", "=", "110", "-", "10\n2x"))
    assert [r["word"] for r in rows] == ["x", "x"]
    assert rows[1]["dup_raw"] is False and rows[1]["dup"] is False
    # LaTeX: \frac{12} = \frac
    rows = words(toks("\\frac{12}", "=", "\\frac", "{3}"))
    assert all(not r["dup"] for r in rows)


def test_a_true_adjacent_repeat_is_still_a_duplicate():
    rows = words(toks("el", "equipo", "de", "de", "de", "ganó"))
    assert [r["dup"] for r in rows] == [None, False, False, True, True, False]
    en = words(toks("the", "the", "the", "team"), lang="en")
    assert [r["dup"] for r in en] == [None, True, True, False]
    # a comma or a sentence end between two equal words is a gap of punctuation only
    assert words(toks("el", "equipo,", "equipo"))[2]["dup"] is True
    assert words(toks("cost", "each.", "Each", "team"), lang="en")[2]["dup"] is True
    assert words(toks("el", "equipo\nequipo"))[2]["dup"] is True


def test_markup_or_braces_between_equal_words_break_the_pair():
    assert words(toks("el", "equipo", "{", "equipo"))[2]["dup"] is False
    assert words(toks("el", "equipo", "=", "equipo"))[2]["dup"] is False
    assert words(toks("el", "equipo", "<b>", "equipo"))[2]["dup"] is False


def test_html_tags_are_skipped_as_markup_and_do_not_pair():
    # "<li>...<li>" (audit)
    rows = words(toks((["<", "li", ">"], [0, 0, 1]), "casa", "</li><li>", "grande", "</li>"))
    # (a whole "<li>" token is read as a special token by `is_special_piece`: unchanged)
    tags = [r for r in rows if r["word"] == "li"]
    assert len(tags) == 4 and all(r["skip"] == "markup" for r in tags)
    assert all(not r["dup"] for r in rows)
    rows = words(toks('<a href="agua">', "casa", "</a>"))
    assert [r["skip"] for r in rows] == ["markup", "markup", "markup", None, "markup"]
    # a lone comparison is not a tag
    rows = words(toks("a", "<", "b", "y", "c", ">", "d"))
    assert all(r["skip"] is None for r in rows)


def test_code_spans_are_skipped_as_markup():
    rows = words(toks("usa", "`print", "agua`", "ahora"))
    assert [r["skip"] for r in rows] == [None, "markup", "markup", None]


def test_words_in_another_script_are_excluded_and_counted_apart():
    tokens = toks("el", "سلام", "дом", "한국어", "世界", "casa")
    rows = words(tokens)
    skips = {r["word"]: r["skip"] for r in rows}
    assert skips["سلام"] == skips["дом"] == skips["한국어"] == skips["世界"] == "other_script"
    assert skips["el"] is None and skips["casa"] is None
    sample = v2.score_sample(make_result(tokens), make_manifest(), lang="es", lexicon=LEX)[0]
    assert sample["n_words"] == 2 and sample["n_other_script"] == 4
    for r in rows:
        if r["skip"] == "other_script":
            assert not r["broken"] and r["subtype"] is None and r["non_word"] is None


def test_a_multi_token_word_in_another_script_is_not_a_non_word():
    rows = words(toks("el", (["дом", "ашний"], [1, 2]), (["한", "국어"], [3, 4])))
    assert [r["skip"] for r in rows[1:]] == ["other_script", "other_script"]
    assert not any(r["broken"] for r in rows[1:])


def test_a_repeat_of_another_script_word_is_not_a_duplicate():
    assert all(not r["dup"] for r in words(toks("el", "дом", "дом", "casa")))
    assert words(toks("casa", "дом", "casa"))[2]["dup"] is not True


def test_latin_accents_ordinals_and_the_replacement_char_are_not_another_script():
    rows = words(toks("el", "equipo", "ganó", "ñandú", "nº", "ª"))
    assert all(r["skip"] != "other_script" for r in rows)
    rows = words(toks("el", (["agu", "�"], [1, 2])))
    assert rows[1]["skip"] != "other_script"


@pytest.mark.parametrize(
    ("pieces", "lang"),
    [
        (["Spanish", "ucción"], "en"),
        (["información", "ación"], "es"),
        (["añ", "oño"], "es"),
        (["vaso", "sos"], "es"),
        (["pesca", "ando"], "es"),
    ],
)
def test_the_audit_true_positives_are_still_caught(pieces, lang):
    # the word comes first: a capitalised word elsewhere would be skipped as a proper noun
    rows = words(toks((pieces, [1, 2]), "casa"), lang=lang)
    assert rows[0]["skip"] is None and rows[0]["broken"] is True
