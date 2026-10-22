import hashlib

from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.tokenization.words import prefix_char_ends
from dllm_planners.trace.pieces import (
    PRESENTATION_KEYS,
    added_token_ids,
    char_spans,
    id_display,
    id_pieces,
    ids_in_steps,
    is_complete,
    prompt_sha256,
    prompt_view,
)


def decode_plain(tok, ids):
    return tok.decode(ids, clean_up_tokenization_spaces=False)


def test_prompt_sha256_is_the_sha256_of_the_compact_json():
    assert prompt_sha256([1, 2, 3]) == hashlib.sha256(b"[1,2,3]").hexdigest()
    assert prompt_sha256([1, 2, 3]) != prompt_sha256([1, 2, 4])


def test_char_spans_tile_the_decoded_text_without_gaps():
    tok = FakeTokenizer()
    ids = [1, 2, 3, 4]
    text = decode_plain(tok, ids)
    spans = char_spans(tok, ids)
    assert len(spans) == len(ids)
    assert "".join(text[s:e] for s, e in spans) == text
    assert all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))
    assert spans[-1][1] == len(text)


def test_char_spans_cover_every_id_including_a_stop_id():
    tok = FakeTokenizer()
    assert len(char_spans(tok, [1, 30])) == 2


def test_char_spans_of_nothing_is_nothing():
    assert char_spans(FakeTokenizer(), []) == []


def test_prefix_char_ends_are_prefix_lengths():
    assert prefix_char_ends(lambda ids: "".join(str(i) for i in ids), [1, 23]) == [1, 3]


def test_prompt_is_special_marks_added_tokens_by_id():
    tok = FakeTokenizer(added_ids=(5,))
    assert added_token_ids(tok) == frozenset({5})
    view = prompt_view(tok, [4, 5])
    assert view["prompt_is_special"] == [False, True]
    assert view["prompt_pieces"] == tok.convert_ids_to_tokens([4, 5])
    assert view["prompt_sha256"] == prompt_sha256([4, 5])


def test_id_display_is_the_decode_of_one_id():
    tok = FakeTokenizer()
    assert id_display(tok, [1, 2]) == {"1": decode_plain(tok, [1]), "2": decode_plain(tok, [2])}


def test_id_pieces_are_keyed_by_string_id_and_deduplicated():
    tok = FakeTokenizer()
    assert id_pieces(tok, [3, 1, 3]) == {"1": "Ġw1", "3": "s3"}


def test_ids_in_steps_lists_tok_then_top_ids():
    rows = [{"tok": [5], "top_ids": [[5, 6], [7, 8]]}]
    assert ids_in_steps(rows) == [5, 5, 6, 7, 8]


def test_is_complete_is_false_for_a_result_without_the_new_fields():
    assert not is_complete({"tokens": [], "totals": {}})
    assert set(PRESENTATION_KEYS) == {
        "prompt_rendered",
        "prompt_pieces",
        "prompt_is_special",
        "prompt_sha256",
        "id_pieces",
        "id_display",
    }
