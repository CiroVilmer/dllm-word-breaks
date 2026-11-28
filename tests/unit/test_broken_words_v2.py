"""`broken_words@2` on hand-built traces with a fake lexicon: each subtype (non-word, splice,
duplicate), the foreign class, truncation, the duplicate allowlist, single- vs multi-token words,
both languages and both tau values. No dictionaries, no wordfreq, no model."""

import pytest

from dllm_planners.metrics import broken_words_v2 as v2
from tests.support.fake_lexicon import fake_lexicon
from tests.support.word_traces import make_manifest, make_result, toks

LEX = fake_lexicon()


def words(tokens, lang="es", lexicon=LEX, **kw):
    rows = v2.score_sample(make_result(tokens), make_manifest(), lang=lang, lexicon=lexicon, **kw)
    return [r for r in rows if r["kind"] == "word"]


def by_norm(rows):
    return {r["norm"]: r for r in rows}


def test_rows_carry_the_scorer_the_language_and_a_sample_row():
    rows = v2.score_sample(make_result(toks("el", "agua")), make_manifest(), lang="es", lexicon=LEX)
    assert all(r["scorer"] == "broken_words@2" for r in rows)
    assert all(r["lang"] == "es" for r in rows)
    assert rows[0]["kind"] == "sample" and rows[0]["n_words"] == 2
    assert rows[1]["tau"] == v2.TAU and set(rows[1]["by_tau"]) == {"1.5", "2.0"}


def test_unknown_or_missing_language_is_an_error():
    with pytest.raises(ValueError, match="language"):
        v2.score_sample(make_result(toks("hola")), make_manifest(), lang="ja", lexicon=LEX)
    with pytest.raises(ValueError, match="language"):
        v2.score_sample(make_result(toks("hola")), make_manifest(), lang="xx", lexicon=LEX)
    with pytest.raises(ValueError, match="language"):
        v2.score_sample(make_result(toks("hola")), make_manifest(), lang=None, lexicon=LEX)


def test_non_word_with_truncation():
    w = by_norm(words(toks("la", (["part", "ícul"], [1, 1]), "sube")))["partícul"]
    assert w["multi_token"] and w["in_hunspell"] is False and w["in_lexicon"] is False
    assert w["foreign"] is False and w["non_word"] is True and w["splice"] is False
    assert w["truncation"] is True and w["truncation_of"] == "partícula"
    assert w["broken"] is True and w["subtype"] == "non_word"


def test_word_of_the_other_language_is_foreign_not_broken():
    w = by_norm(words(toks("el", (["diox", "ide"], [1, 2]))))["dioxide"]
    assert w["in_hunspell"] is False and w["in_hunspell_other"] is True
    assert w["foreign"] is True and w["non_word"] is False and w["broken"] is False
    assert w["subtype"] is None
    # the same word in an English output is just a word
    w_en = by_norm(words(toks("carbon", (["diox", "ide"], [1, 2])), lang="en"))["dioxide"]
    assert w_en["in_lexicon"] is True and w_en["foreign"] is False


def test_splice_prefix_of_one_word_plus_continuation_of_a_donor_in_the_output():
    tokens = toks("la", "temperatura", "y", "la", "presión", "sube", (["temper", "ión"], [6, 6]))
    w = by_norm(words(tokens))["temperión"]
    assert w["splice"] is True and w["non_word"] is False and w["broken"] is True
    assert w["subtype"] == "splice"
    assert (w["splice_prefix"], w["splice_suffix"]) == ("temper", "ión")
    assert w["splice_donor"] == "presión" and w["splice_prefix_word"] == "temperatura"


def test_no_splice_without_a_donor_in_the_same_output():
    w = by_norm(words(toks("la", "temperatura", "sube", (["temper", "ión"], [3, 3]))))
    assert w["temperión"]["splice"] is False and w["temperión"]["non_word"] is True


def test_splice_split_must_fall_on_a_token_boundary():
    tokens = toks("la", "temperatura", "y", "la", "presión", (["tempe", "rión"], [5, 5]))
    w = by_norm(words(tokens))["temperión"]
    assert w["splice"] is False and w["non_word"] is True


def test_a_deformed_donor_is_not_a_splice():
    # "fotosis" = prefix and suffix of the same word: a deformation, not two words spliced
    w = by_norm(words(toks("la", "fotosíntesis", (["foto", "sis"], [2, 2]))))["fotosis"]
    assert w["splice"] is False and w["non_word"] is True


def test_splice_parts_need_two_characters():
    tokens = toks("la", "temperatura", "y", "la", "presión", (["temperació", "n"], [5, 5]))
    assert by_norm(words(tokens))["temperación"]["splice"] is False


def test_duplicate_and_its_allowlist():
    rows = words(toks("el", "equipo", "equipo", "ganó"))
    assert [r["dup"] for r in rows] == [None, False, True, False]
    assert rows[2]["broken"] is True and rows[2]["subtype"] == "duplicate"
    allowed = words(toks("es", "muy", "muy", "bueno"))
    assert allowed[2]["dup_raw"] is True and allowed[2]["dup"] is False
    assert allowed[2]["broken"] is False
    en = words(toks("that", "that", "is", "good"), lang="en")
    assert en[1]["dup_raw"] is True and en[1]["dup"] is False
    # "muy" is allowlisted in Spanish only
    assert words(toks("very", "very", "good"), lang="es")[1]["dup"] is True


def test_a_repeat_across_a_sentence_end_is_a_duplicate_unless_the_option_is_on():
    rows = words(toks("cost", "each.", "Each", "team"), lang="en")
    assert rows[2]["dup"] is True and rows[2]["dup_sentence_start"] is True
    assert rows[2]["sentence_start"] is True and rows[2]["dup_skip_sentence_start"] is False
    rows = words(toks("cost", "each.", "Each", "team"), lang="en", dup_skip_sentence_start=True)
    assert rows[2]["dup_raw"] is True and rows[2]["dup"] is False and rows[2]["broken"] is False
    rows = words(toks("el", "equipo.", "equipo", "ganó"), dup_skip_sentence_start=True)
    assert rows[2]["dup"] is False  # no capital: still a new sentence
    # a stutter inside a sentence is a duplicate either way
    rows = words(toks("el", "equipo", "equipo"), dup_skip_sentence_start=True)
    assert rows[2]["dup"] is True and rows[2]["dup_sentence_start"] is False


def test_duplicate_wins_over_non_word_and_counts_once():
    rows = words(toks("la", (["part", "ícul"], [1, 1]), (["part", "ícul"], [2, 3])))
    assert rows[2]["dup"] is True and rows[2]["non_word"] is True
    assert rows[2]["subtype"] == "duplicate" and rows[2]["broken"] is True


def test_single_token_words_are_not_dictionary_checked_but_can_be_duplicates():
    rows = words(toks("la", "xqz", "xqz", "sube"))
    assert rows[1]["multi_token"] is False and rows[1]["in_hunspell"] is False
    assert rows[1]["non_word"] is None and rows[1]["broken"] is False
    assert rows[2]["dup"] is True and rows[2]["broken"] is True


def test_skipped_multi_token_words_are_not_scored():
    w = by_norm(words(toks("el", "equipo", (["Barce", "lona"], [3, 4]))))["barcelona"]
    assert w["skip"] == "proper_noun" and w["non_word"] is None and w["foreign"] is None


def test_english_non_word_with_truncation():
    w = by_norm(words(toks((["photo", "synthes"], [0, 1]), "is", "good"), lang="en"))
    assert w["photosynthes"]["non_word"] is True
    assert w["photosynthes"]["truncation_of"] == "photosynthesis"


def test_english_apostrophes_case_and_hyphens():
    # \p{L}+ words: an apostrophe or a hyphen ends a word (letter runs, 2026-11-08)
    rows = words(toks((["don", "’t"], [0, 1]), "rises"), lang="en")
    assert [r["word"] for r in rows] == ["don", "t", "rises"]
    assert rows[0]["multi_token"] is False and rows[1]["piece_texts"] == ["’t"]
    # Hunspell is case-sensitive: the original case is looked up first
    rows = by_norm(words(toks((["Eng", "lish"], [0, 1]), "is", "good"), lang="en"))
    assert rows["english"]["in_hunspell"] is True
    rows = words(toks("a", (["water", "-plant"], [1, 2])), lang="en")
    assert [r["word"] for r in rows] == ["a", "water", "plant"]


def test_spanish_word_in_an_english_output_is_foreign():
    w = by_norm(words(toks("a", (["gran", "de"], [1, 2]), "house"), lang="en"))["grande"]
    assert w["foreign"] is True and w["broken"] is False


def test_tau_sensitivity_is_stored_per_tau():
    w = by_norm(words(toks("el", (["econ", "óm"], [1, 1]))))["económ"]
    assert w["zipf"] == 1.62
    assert w["by_tau"]["1.5"]["in_lexicon"] is True and w["by_tau"]["1.5"]["broken"] is False
    assert w["by_tau"]["2.0"]["non_word"] is True and w["by_tau"]["2.0"]["broken"] is True
    assert w["by_tau"]["2.0"]["truncation_of"] == "económico"
    assert w["broken"] is False  # the primary tau is 1.5
    w2 = by_norm(words(toks("el", (["econ", "óm"], [1, 1])), tau=2.0))["económ"]
    assert w2["tau"] == 2.0 and w2["broken"] is True


def test_v2_keeps_the_v1_exposure_fields():
    w = by_norm(words(toks("la", (["part", "ícul"], [1, 1]), "sube")))["partícul"]
    assert w["co_revealed"] is True and w["reveal_fwds"] == [1, 1]
    assert w["piece_texts"] == [" part", "ícul"] and w["context"] == "la [[partícul]] sube"


def test_tau_key_is_exact():
    assert v2.tau_key(1.5) == "1.5" and v2.tau_key(2) == "2.0" and v2.tau_key(1.75) == "1.75"


def test_words_are_letter_runs():
    # \p{L}+ (spec-final §2.6): punctuation and digits are not part of a word, a missing space
    # after a period gives two words, and a token that spans two words joins both
    tokens = toks((["paso", ":"], [0, 0]), "3", (["total", ".Sin"], [2, 3]), "agua")
    rows = words(tokens)
    assert [r["word"] for r in rows] == ["paso", "total", "Sin", "agua"]
    assert rows[2]["sentence_start"] is True and rows[2]["skip"] is None  # after "."
    assert rows[1]["piece_texts"] == [" total"] and rows[2]["piece_texts"] == [".Sin"]
    sample = v2.score_sample(make_result(tokens), make_manifest(), lang="es", lexicon=LEX)[0]
    assert sample["n_words"] == 4
    spanning = words(toks((["positiv", "os.S", "in"], [0, 1, 2])))
    assert [r["word"] for r in spanning] == ["positivos", "Sin"]
    assert spanning[1]["n_tokens"] == 2 and spanning[1]["piece_texts"] == ["os.S", "in"]


def flores_words(tokens, sample_id="flores-es-0001", **kw):
    rows = v2.score_sample(
        make_result(tokens, sample_id=sample_id, **kw), make_manifest(), lang="es", lexicon=LEX
    )
    return rows[0], [r for r in rows if r["kind"] == "word"]


def test_stamp_names_the_newline_cut():
    assert v2.WORDS_STAMP.startswith("letters+nlcut+")


def test_leading_newlines_are_stripped_on_flores_items():
    sample, rows = flores_words(toks("\n\nHola", "mundo"))
    assert [r["word"] for r in rows] == ["Hola", "mundo"]
    assert sample["n_words"] == 2 and sample["kept_text"].strip() == "Hola mundo"


def test_only_the_first_line_counts_on_flores_but_every_line_on_mgsm():
    tokens = toks("Hola", "mundo.\nAdemás", "explico")
    sample, rows = flores_words(tokens)
    assert [r["word"] for r in rows] == ["Hola", "mundo"] and sample["n_words"] == 2
    assert sample["n_kept"] == 2  # the straddling token is kept, "explico" is dropped
    sample, rows = flores_words(tokens, sample_id="mgsm-es-0001")
    assert [r["word"] for r in rows] == ["Hola", "mundo", "Además", "explico"]
    assert sample["n_words"] == 4


def test_a_length_stopped_flores_sample_cut_by_the_newline_has_no_cut_by_length_word():
    tokens = toks("Hola", "mundo.\nAdemás", "explic")
    _, rows = flores_words(tokens, stop=False, stopped_by="length")
    assert [r["word"] for r in rows] == ["Hola", "mundo"]
    assert all(r["skip"] != "cut_by_length" for r in rows)
    # without a newline the last word is still marked
    _, rows = flores_words(toks("Hola", "mundo"), stop=False, stopped_by="length")
    assert rows[-1]["skip"] == "cut_by_length"
    # and MGSM keeps the mark
    _, rows = flores_words(tokens, sample_id="mgsm-es-0001", stop=False, stopped_by="length")
    assert rows[-1]["skip"] == "cut_by_length"
