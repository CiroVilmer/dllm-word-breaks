"""The output-side word definition `\\p{L}+` (spec-final §2.6): `WordMap(..., scheme="letters")`,
`count_letter_words`, and its use by the speed scripts. The default `nonspace` scheme (`\\S+`,
`broken_words@1` and `totals.words_out`) must not move."""

from dllm_planners.tokenization.words import (
    NO_WORD,
    WordMap,
    count_letter_words,
    is_word_letter,
    letter_spans,
)


def _char_decode(table):
    """decode(ids) for a toy vocabulary: id -> text, concatenated."""
    return lambda ids: "".join(table[i] for i in ids)


TABLE = {1: "paso", 2: ":", 3: " 3", 4: " total", 5: ".", 9: "<stop>"}
IDS = [1, 2, 3, 4, 5]


def test_letters_scheme_splits_punctuation():
    text = "paso: 3 total."
    assert [text[s:e] for s, e in letter_spans(text)] == ["paso", "total"]
    assert count_letter_words(text) == 2
    wm = WordMap.from_token_ids(_char_decode(TABLE), [*IDS, 9], {9}, scheme="letters")
    assert wm.words == ("paso", "total")
    # ":" and " 3" and "." hold no letter: no word; the stop id is special
    assert wm.word_id == (0, NO_WORD, NO_WORD, 1, NO_WORD, NO_WORD)
    assert wm.is_word_start == (True, False, False, True, False, False)
    # Spanish punctuation and digits glued to letters are cut away; accents are letters
    text = "¿Cómo están? 3cm x² bien-estar"
    runs = [text[s:e] for s, e in letter_spans(text)]
    assert runs == ["Cómo", "están", "cm", "x", "bien", "estar"]
    assert count_letter_words(text) == 6


def test_letters_scheme_counts_replacement_char_as_a_letter():
    # a token that ends inside a multi-byte character decodes to U+FFFD: it stays in its word
    assert is_word_letter("�") and is_word_letter("ñ") and not is_word_letter("3")
    assert count_letter_words("a�o y �") == 3
    assert not is_word_letter("_") and not is_word_letter("’")


def test_nonspace_default_unchanged():
    decode = _char_decode(TABLE)
    default = WordMap.from_token_ids(decode, [*IDS, 9], {9})
    explicit = WordMap.from_token_ids(decode, [*IDS, 9], {9}, scheme="nonspace")
    assert default == explicit
    assert default.words == ("paso:", "3", "total.")
    assert default.word_id == (0, 0, 1, 2, 2, NO_WORD)
    text = "paso: 3 total."
    offsets = [(0, 4), (4, 5), (5, 7), (7, 13), (13, 14)]
    assert WordMap.from_offsets(text, offsets).words == ("paso:", "3", "total.")
    letters = WordMap.from_offsets(text, offsets, scheme="letters")
    assert letters.words == ("paso", "total")


def test_unknown_scheme_is_an_error():
    import pytest

    with pytest.raises(ValueError, match="scheme"):
        WordMap.from_offsets("a b", [(0, 1), (1, 3)], scheme="words")


def test_speed_words_letters_scheme_both_sides():
    from dllm_planners.speed import ar, dllm

    decode = _char_decode(TABLE)
    assert dllm.count_words(decode, [*IDS, 9], frozenset({9})) == 2  # not 3 (\S+)
    for module in (dllm, ar):
        text = module.DEFINITIONS["words"]
        assert "\\p{L}+" in text and "\\S+" not in text, module.__name__
    # the AR side counts with the dLLM side's function (one definition, both sides)
    import inspect

    assert "from dllm_planners.speed.dllm import count_words" in inspect.getsource(ar)
