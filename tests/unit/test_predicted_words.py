"""R3 masked-word rule (OD-51) on a fake byte-level tokenizer, plus the oracle agreement check."""

from __future__ import annotations

import random
import unicodedata

import pytest
import torch

from dllm_planners.tokenization.piece_table import PieceTable
from dllm_planners.tokenization.predicted_words import word_ids
from dllm_planners.tokenization.words import NO_WORD
from tests.support.fake_bpe import FakeBPETokenizer, chunk_text, decode_piece, decode_pieces

MASK_PIECE = "<M>"


def build(pieces: list[str]) -> tuple[FakeBPETokenizer, PieceTable, int]:
    vocab = [*dict.fromkeys(p for p in pieces if p != MASK_PIECE), MASK_PIECE]
    tok = FakeBPETokenizer(vocab, added_ids=[len(vocab) - 1])
    return tok, PieceTable.from_tokenizer(tok), len(vocab) - 1


def run(pieces: list[str], positions: list[int] | None = None) -> list[int]:
    tok, table, mask_id = build(pieces)
    tokens = torch.tensor([mask_id if p == MASK_PIECE else tok.id_of(p) for p in pieces])
    pos = torch.arange(len(pieces)) if positions is None else torch.tensor(positions)
    return word_ids(tokens, pos, table, mask_id=mask_id).tolist()


def test_r3_joins_continuation_pieces():
    assert run(["ĠCu", "Ã¡nt", "os"]) == [0, 0, 0]


def test_r3_punctuation_digits_newline_no_word():
    assert run(["Ġpaso", ":", "Ċ", "3", "ĠTotal"]) == [0, NO_WORD, NO_WORD, NO_WORD, 4]


def test_r3_newline_breaks_word():
    assert run(["Ġab", "Ċ", "cd"]) == [0, NO_WORD, 2]


def test_r3_left_context_word_revealed_earlier():
    pieces = ["Ġa"] * 30 + ["ĠCu", "Ã¡nt", "os", "e"] + ["Ġb"] * 4
    assert run(pieces, [32, 33]) == [30, 30]


def test_r3_stops_at_mask():
    assert run(["ĠCu", MASK_PIECE, "os"], [2]) == [2]
    assert run(["ĠCu", "x", MASK_PIECE, "os", "yz"], [3, 4]) == [3, 3]


def test_r3_stops_at_prompt_start():
    assert run(["ab", "cd"], [1]) == [0]


def test_r3_replacement_char_counts_as_letter():
    # "Ã" alone is the first byte of "á": decodes to U+FFFD, documented as a letter.
    assert decode_piece("Ã") == chr(0xFFFD)
    assert run(["ĠCu", "Ã"]) == [0, 0]
    assert run(["Ã", "os"], [1]) == [0]


def test_r3_apostrophe_piece_starts_a_new_word():
    # "'s" has a letter but its first non-space character is punctuation: a new word, not "dog".
    assert run(["Ġdog", "'s"]) == [0, 1]


def test_r3_positions_subset_returns_in_given_order():
    assert run(["ĠCu", "Ã¡nt", "os", "Ġy"], [3, 1]) == [3, 0]


ES = [
    "¿Cuántos kilómetros recorre un coche en 3 horas si va a 80 km/h?",
    "El niño comió una manzana y bebió agua fría.",
    "Escribe un resumen de la película, en menos de cien palabras.",
    "Ayer fuimos a la ciudad; después volvimos a casa muy cansados.",
    "Paso 1: calcula el total.\nPaso 2: divide entre 7.",
    "¡Increíblemente rápido! Nadie esperaba semejante resultado.",
    "La conferencia internacional sobre inteligencia artificial empezó temprano.",
    "María tiene 12 caramelos y regala la mitad a sus compañeros.",
    "Traduce al inglés: «buenos días, señor García».",
    "Había una vez un pequeño pueblo escondido entre montañas.",
    "Nunca habíamos visto algo tan extraordinario en toda nuestra vida.",
    "Describe el funcionamiento del sistema inmunológico humano.",
    "Compró 5 lápices a $2 cada uno y 3 cuadernos a $10 cada uno.",
    "¿Qué opinás de la política económica actual?  Respondé con ejemplos.",
    "Los estudiantes universitarios presentaron sus investigaciones.",
    "Camión, avión, corazón, canción, pingüino, cigüeña.",
    "Lista tres ventajas:\n- rapidez\n- precio\n- calidad",
    "Anoche soñé con un elefante que tocaba el violonchelo.",
    'Pedro dijo: "no lo sé", pero luego (tras pensarlo) cambió de idea.',
    "Reescribe la oración usando sinónimos de «hermoso» y «grande».",
]
EN = [
    "How many kilometers does a car travel in 3 hours at 80 km/h?",
    "The child ate an apple and drank some cold water.",
    "Write a summary of the movie in fewer than one hundred words.",
    "Yesterday we went to town; later we came back home, very tired.",
    "Step 1: compute the total.\nStep 2: divide by 7.",
    "Incredibly fast! Nobody expected such a result, didn't they?",
    "The international conference on artificial intelligence started early.",
    "Mary has 12 candies and gives half of them to her classmates.",
    'Translate into Spanish: "good morning, Mr. Smith".',
    "Once upon a time there was a small village hidden in the mountains.",
    "We had never seen anything so extraordinary in our whole lives.",
    "Describe how the human immune system works.",
    "He bought 5 pencils at $2 each and 3 notebooks at $10 each.",
    "What do you think of the current economic policy?  Answer with examples.",
    "The university students presented their research, e-mail them at a@b.com.",
    "Anti-establishment, well-known, state-of-the-art, it's, they're, o'clock.",
    "List three advantages:\n- speed\n- price\n- quality",
    "Last night I dreamed of an elephant playing the cello.",
    'Peter said: "I don\'t know", but later (after thinking) changed his mind.',
    "Rewrite the sentence using synonyms of 'beautiful' and 'large'.",
]


def is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def oracle_word_ids(text: str, spans: list[tuple[int, int]]) -> list[int]:
    """Token index of the first token of the letter run (\\p{L}+) holding each token's first
    letter character; NO_WORD for tokens with no letter."""
    run_of = [NO_WORD] * len(text)
    run = -1
    for i, ch in enumerate(text):
        if is_letter(ch):
            if i == 0 or not is_letter(text[i - 1]):
                run += 1
            run_of[i] = run
    first_token: dict[int, int] = {}
    ids: list[int] = []
    for t, (s, e) in enumerate(spans):
        if s >= e:  # second half of a byte-split character: continues the previous token
            ids.append(ids[-1] if ids else NO_WORD)
            continue
        r = next((run_of[c] for c in range(s, e) if run_of[c] != NO_WORD), NO_WORD)
        if r != NO_WORD:
            first_token.setdefault(r, t)
            r = first_token[r]
        ids.append(r)
    return ids


def test_r3_agrees_with_letter_segmentation_oracle():
    rng = random.Random(0)
    texts = ES + EN
    assert len(texts) == 40
    total = fffd = punct_letters = 0
    for text in texts:
        for _ in range(5):  # five random piece splits per text
            chunks = chunk_text(text, rng)
            pieces = [c[0] for c in chunks]
            spans = [(c[1], c[2]) for c in chunks]
            assert decode_pieces(pieces) == text
            fffd += sum(decode_piece(p) == chr(0xFFFD) for p in pieces)
            punct_letters += sum(
                not decode_piece(p).lstrip(" ")[:1].isalpha()
                and any(c.isalpha() for c in decode_piece(p))
                for p in pieces
            )
            tok, table, mask_id = build(pieces)
            tokens = torch.tensor([tok.id_of(p) for p in pieces])
            got = word_ids(tokens, torch.arange(len(pieces)), table, mask_id=mask_id).tolist()
            assert got == oracle_word_ids(text, spans), text
            total += len(pieces)
    assert total > 1000
    assert fffd > 20 and punct_letters > 20  # the byte-split and punct+letters shapes occur


def test_padded_rows_are_no_word():
    vocab = ["ĠCu", "os"]
    tok = FakeBPETokenizer(vocab)
    table = PieceTable.from_tokenizer(tok, vocab_size=10)
    assert table.has_letter.shape == (10,) and not table.has_letter[2:].any()
    tokens = torch.tensor([0, 1, 7, 1])
    assert word_ids(tokens, torch.arange(4), table, mask_id=9).tolist() == [0, 0, NO_WORD, 3]


def test_out_of_range_token_id_raises_value_error():
    tok = FakeBPETokenizer(["ĠCu", "os", MASK_PIECE])
    table = PieceTable.from_tokenizer(tok)
    for bad in (3, -1):
        tokens = torch.tensor([0, bad, 1])
        with pytest.raises(ValueError, match="out of range"):
            word_ids(tokens, torch.tensor([2]), table, mask_id=2)


def test_added_tokens_are_no_word():
    vocab = ["ĠCu", "<|im_end|>", "os"]
    table = PieceTable.from_tokenizer(FakeBPETokenizer(vocab, added_ids=[1]))
    tokens = torch.tensor([0, 1, 2])
    assert word_ids(tokens, torch.arange(3), table, mask_id=99).tolist() == [0, NO_WORD, 2]
