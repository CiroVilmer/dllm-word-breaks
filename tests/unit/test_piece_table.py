"""PieceTable: per-token flags derived from the raw piece and its decoded text."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from dllm_planners.tokenization.piece_table import PieceTable
from tests.support.fake_bpe import FakeBPETokenizer

PIECES = ["Ġel", "anto", "Ċ", "Ġ", "3", ":", "Ġ(", "Ã", "Ġ'", "s", "ĠÃ¡", "a", "Ġ's", "<S>"]
ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("space_start", "first_is_letter", "last_is_letter", "ends_newline", "has_letter")


def table() -> tuple[FakeBPETokenizer, PieceTable]:
    tok = FakeBPETokenizer(PIECES, added_ids=[PIECES.index("<S>")])
    return tok, PieceTable.from_tokenizer(tok)


def flag(t: PieceTable, name: str, piece: str) -> bool:
    return bool(getattr(t, name)[PIECES.index(piece)])


def test_length_dtype_and_to_device():
    tok, t = table()
    for name in FIELDS:
        v = getattr(t, name)
        assert v.shape == (len(tok),) and v.dtype == torch.bool
    assert t.to("cpu").space_start.device.type == "cpu"


def test_space_start():
    _, t = table()
    assert flag(t, "space_start", "Ġel") and flag(t, "space_start", "Ġ")
    assert not flag(t, "space_start", "anto") and not flag(t, "space_start", "Ċ")


def test_newline_and_letters():
    _, t = table()
    assert flag(t, "ends_newline", "Ċ") and not flag(t, "ends_newline", "anto")
    assert flag(t, "first_is_letter", "Ġel") and flag(t, "last_is_letter", "Ġel")
    assert flag(t, "first_is_letter", "ĠÃ¡")  # first NON-space character
    assert not flag(t, "first_is_letter", "Ġ(") and not flag(t, "has_letter", "Ġ(")
    assert not flag(t, "has_letter", "3") and not flag(t, "has_letter", "Ċ")
    assert not flag(t, "has_letter", "Ġ") and not flag(t, "first_is_letter", "Ġ")


def test_letter_after_punctuation_and_replacement_char():
    _, t = table()
    assert flag(t, "has_letter", "Ġ's") and not flag(t, "first_is_letter", "Ġ's")
    assert flag(t, "last_is_letter", "Ġ's")
    # U+FFFD (partial UTF-8) counts as a letter, documented choice.
    assert flag(t, "has_letter", "Ã") and flag(t, "first_is_letter", "Ã")
    assert flag(t, "last_is_letter", "Ã")


def test_special_tokens_have_no_letter():
    _, t = table()
    assert not flag(t, "has_letter", "<S>")
    assert not flag(t, "first_is_letter", "<S>") and not flag(t, "last_is_letter", "<S>")


def test_piece_table_from_real_qwen_tokenizer_if_cached():
    transformers = pytest.importorskip("transformers")
    with open(ROOT / "configs" / "models.yaml", encoding="utf8") as f:
        entry = yaml.safe_load(f)["models"]["fast-dllm-v2-1.5b"]
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            entry["hf_id"], revision=entry["revision"], local_files_only=True
        )
    except OSError as exc:  # not in the HF cache
        pytest.skip(f"tokenizer not cached: {type(exc).__name__}")
    t = PieceTable.from_tokenizer(tok)
    for name in FIELDS:
        assert getattr(t, name).shape == (len(tok),)
    ident = tok.convert_tokens_to_ids
    assert t.space_start[ident("Ġel")] and not t.space_start[ident("anto")]
    assert t.ends_newline[ident("Ċ")]
    assert t.has_letter[ident("anto")] and not t.has_letter[ident("Ċ")]
    assert not t.has_letter[entry["mask_token_id"]]
    for name in ("<|im_start|>", "<|im_end|>"):
        i = ident(name)
        assert i in tok.added_tokens_decoder
        assert not any(bool(getattr(t, f)[i]) for f in FIELDS if f != "space_start")
    padded = PieceTable.from_tokenizer(tok, vocab_size=len(tok) + 270)
    assert padded.has_letter.shape == (len(tok) + 270,) and not padded.has_letter[len(tok) :].any()


def test_vocab_size_pads_with_all_false_rows():
    tok = FakeBPETokenizer(PIECES, added_ids=[PIECES.index("<S>")])
    t = PieceTable.from_tokenizer(tok, vocab_size=len(PIECES) + 5)
    for name in FIELDS:
        v = getattr(t, name)
        assert v.shape == (len(PIECES) + 5,) and not v[len(PIECES) :].any()
    assert t.has_letter[PIECES.index("Ġel")]


def test_vocab_size_smaller_than_tokenizer_raises():
    tok = FakeBPETokenizer(PIECES)
    with pytest.raises(ValueError, match="smaller"):
        PieceTable.from_tokenizer(tok, vocab_size=3)


def test_added_tokens_all_flags_false_except_space_start():
    pieces = ["Ġel", "<|im_start|>", "Ġ<tool_call>"]
    t = PieceTable.from_tokenizer(FakeBPETokenizer(pieces, added_ids=[1, 2]))
    assert t.has_letter.tolist() == [True, False, False]
    assert t.space_start.tolist() == [True, False, True]


def test_piece_table_shares_the_letter_rule_and_constants_with_words():
    from dllm_planners.tokenization import piece_table, words

    assert piece_table.is_word_letter is words.is_word_letter
    assert piece_table.BYTE_LEVEL_SPACE is words.BYTE_LEVEL_SPACE
    assert not hasattr(piece_table, "is_letter")


def test_grouping_uses_the_words_no_word_constant():
    from dllm_planners.decoding.planners import grouping
    from dllm_planners.tokenization import words

    assert grouping.NO_WORD is words.NO_WORD
