import pytest

from dllm_planners.models.registry import get_entry
from dllm_planners.tokenization.words import WordMap, is_predicted_word_start

ENTRY = get_entry("fast-dllm-v2-1.5b")
AGREEMENT_TEXTS = [
    "Increíblemente",
    "¿Cómo estás?",
    '(hola) "casa"',
    "1234",
    "hola 🙂 mundo",
    "Hola mundo.\n\nAdiós, amigo",
]


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            ENTRY["hf_id"], revision=ENTRY["revision"], local_files_only=True
        )
    except OSError as err:
        pytest.skip(f"tokenizer snapshot not in the local HF cache: {err}")


def encode(tok, text):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]


def decode_fn(tok):
    return lambda ids: tok.decode(ids, clean_up_tokenization_spaces=False)


@pytest.mark.parametrize("text", AGREEMENT_TEXTS)
def test_offset_mapping_and_prefix_decoding_agree(tok, text):
    ids, offsets = encode(tok, text)
    by_offsets = WordMap.from_offsets(text, offsets)
    by_decode = WordMap.from_token_ids(decode_fn(tok), ids)
    assert by_decode.word_id == by_offsets.word_id
    assert by_decode.is_word_start == by_offsets.is_word_start
    assert by_decode.words == by_offsets.words


def test_increiblemente_is_one_word(tok):
    ids, offsets = encode(tok, "Increíblemente")
    wm = WordMap.from_offsets("Increíblemente", offsets)
    assert set(wm.word_id) == {0}
    assert wm.words == ("Increíblemente",)
    assert sum(wm.is_word_start) == 1


def test_inverted_question_and_question_mark_make_two_words(tok):
    text = "¿Cómo estás?"
    _, offsets = encode(tok, text)
    wm = WordMap.from_offsets(text, offsets)
    assert wm.words == ("¿Cómo", "estás?")
    assert set(wm.word_id) == {0, 1}
    assert sum(wm.is_word_start) == 2


def test_parentheses_and_quotes_make_two_words(tok):
    text = '(hola) "casa"'
    _, offsets = encode(tok, text)
    wm = WordMap.from_offsets(text, offsets)
    assert wm.words == ("(hola)", '"casa"')
    assert set(wm.word_id) == {0, 1}


def test_digits_are_split_one_per_token_but_form_one_word(tok):
    ids, offsets = encode(tok, "1234")
    wm = WordMap.from_offsets("1234", offsets)
    assert len(ids) == 4  # the Qwen pre-tokenizer isolates single digits
    assert wm.word_id == (0, 0, 0, 0)
    assert wm.is_word_start == (True, False, False, False)


def test_predicted_word_start_marks_the_first_piece_of_the_second_word(tok):
    ids, _ = encode(tok, "Hola mundo")
    flags = [is_predicted_word_start(p) for p in tok.convert_ids_to_tokens(ids)]
    assert flags[0] is False
    assert flags.count(True) == 1
