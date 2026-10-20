from dllm_planners.tokenization.words import (
    NO_WORD,
    WordMap,
    is_predicted_word_start,
)


def make_decode(pieces):
    def decode(ids):
        return "".join(pieces[i] for i in ids).replace("Ġ", " ").replace("Ċ", "\n")

    return decode


def word_map(pieces, special=frozenset()):
    return WordMap.from_token_ids(make_decode(pieces), list(range(len(pieces))), special)


def test_one_word_split_in_three_tokens():
    wm = word_map(["Incre", "í", "blemente"])
    assert wm.word_id == (0, 0, 0)
    assert wm.is_word_start == (True, False, False)
    assert wm.words == ("Increíblemente",)


def test_inverted_question_mark_stays_glued_to_its_word():
    wm = word_map(["¿", "C", "ómo", "Ġest", "ás", "?"])
    assert wm.word_id == (0, 0, 0, 1, 1, 1)
    assert wm.is_word_start == (True, False, False, True, False, False)
    assert wm.words == ("¿Cómo", "estás?")


def test_parentheses_and_quotes_are_part_of_words():
    wm = word_map(["(", "hola", ")", 'Ġ"', "casa", '"'])
    assert wm.word_id == (0, 0, 0, 1, 1, 1)
    assert wm.words == ("(hola)", '"casa"')


def test_digits_split_one_per_token_form_one_word():
    wm = word_map(["1", "2", "3", "4"])
    assert wm.word_id == (0, 0, 0, 0)
    assert wm.is_word_start == (True, False, False, False)
    assert wm.words == ("1234",)


def test_whitespace_only_tokens_have_no_word():
    wm = word_map(["Hola", "Ċ", "Ċ", "mundo"])
    assert wm.word_id == (0, NO_WORD, NO_WORD, 1)
    assert wm.is_word_start == (True, False, False, True)


def test_special_ids_get_no_word_and_do_not_shift_the_others():
    wm = word_map(["Ġhola", "Ġmundo", "<|im_end|>"], special=frozenset({2}))
    assert wm.word_id == (0, 1, NO_WORD)
    assert wm.is_word_start == (True, True, False)
    assert wm.words == ("hola", "mundo")


def test_a_character_split_across_byte_tokens_inherits_the_word():
    pieces = [b"Incre", b"\xc3", b"\xad", b"blemente"]

    def decode(ids):
        return b"".join(pieces[i] for i in ids).decode("utf-8", errors="replace")

    wm = WordMap.from_token_ids(decode, [0, 1, 2, 3])
    assert wm.word_id == (0, 0, 0, 0)
    assert wm.is_word_start == (True, False, False, False)
    assert wm.words == ("Increíblemente",)


def test_from_offsets_with_a_leading_space_inside_the_token_span():
    wm = WordMap.from_offsets("ab cd", [(0, 2), (2, 5)])
    assert wm.word_id == (0, 1)
    assert wm.is_word_start == (True, True)


def test_from_offsets_empty_span_continues_the_previous_token():
    wm = WordMap.from_offsets("ab", [(0, 1), (1, 1), (1, 2)])
    assert wm.word_id == (0, 0, 0)
    assert wm.is_word_start == (True, False, False)


def test_empty_input():
    wm = WordMap.from_token_ids(make_decode([]), [])
    assert wm.word_id == () and wm.is_word_start == () and wm.words == ()


def test_predicted_word_start_uses_the_byte_level_space_marker():
    assert is_predicted_word_start("Ġcasa")
    assert not is_predicted_word_start("casa")
    assert not is_predicted_word_start("Ċ")
