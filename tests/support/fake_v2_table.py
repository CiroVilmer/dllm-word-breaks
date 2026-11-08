"""The fake byte-level tokenizer and its `PieceTable` shared by the StepView.word tests.

64 pieces (ids 0..60 mix word starts "Ġ...", continuations, punctuation and newlines, 60 is "."),
then three added tokens: pad 61, stop 62, mask 63. With the CPU stubs' argmax tokens they form
words. Wiring tests only, not evidence about the rule on real generations.
"""

from __future__ import annotations

from dllm_planners.tokenization.piece_table import PieceTable
from tests.support.fake_bpe import FakeBPETokenizer, encode_piece

MASK, STOP, PAD = 63, 62, 61
VOCAB = 64


def fake_pieces() -> list[str]:
    pieces = []
    for i in range(60):
        letters = chr(ord("a") + i % 26) + chr(ord("a") + (i * 7) % 26)
        kind = i % 6
        if kind in (0, 1):
            pieces.append(encode_piece(" " + letters))  # word start
        elif kind in (2, 3):
            pieces.append(encode_piece(letters))  # continuation
        elif kind == 4:
            pieces.append(encode_piece(","))
        else:
            pieces.append(encode_piece("\n"))
    pieces.append(encode_piece("."))  # 60
    pieces += ["<pad>", "<stop>", "|<MASK>|"]  # 61, 62, 63: added tokens
    return pieces


TOKENIZER = FakeBPETokenizer(fake_pieces(), added_ids=(PAD, STOP, MASK))
TABLE = PieceTable.from_tokenizer(TOKENIZER, vocab_size=VOCAB)
