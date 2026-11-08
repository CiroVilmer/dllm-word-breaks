"""A tiny byte-level-BPE-like fake tokenizer for word-rule tests (no downloads).

Pieces are given as GPT-2 byte-level strings ("Ġ" = space, "Ċ" = newline, mojibake for non-ASCII).
Only the three members `PieceTable.from_tokenizer` uses are implemented.
"""

from __future__ import annotations

import random
import unicodedata
from collections.abc import Sequence


def _byte_maps() -> tuple[dict[int, str], dict[str, int]]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}, {
        chr(c): b for b, c in zip(bs, cs, strict=True)
    }


B2U, U2B = _byte_maps()


def encode_piece(text: str) -> str:
    """Text to byte-level piece string (what `convert_ids_to_tokens` returns)."""
    return "".join(B2U[b] for b in text.encode("utf-8"))


def decode_piece(piece: str) -> str:
    """Byte-level piece string to text; partial UTF-8 becomes U+FFFD."""
    return bytes(U2B[c] for c in piece).decode("utf-8", "replace")


class FakeTokenizer:
    def __init__(self, pieces: Sequence[str], special_ids: Sequence[int] = ()):
        self.pieces = list(pieces)
        self.all_special_ids = list(special_ids)

    def __len__(self) -> int:
        return len(self.pieces)

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            return self.pieces[ids]
        return [self.pieces[i] for i in ids]

    def decode(self, ids, clean_up_tokenization_spaces=True, **_):
        assert clean_up_tokenization_spaces is False
        return "".join(decode_piece(self.pieces[i]) for i in ids)

    def id_of(self, piece: str) -> int:
        return self.pieces.index(piece)


def chunk_text(text: str, rng: random.Random) -> list[tuple[str, int, int]]:
    """Split text into pieces (piece_string, char_start, char_end).

    Letter runs are cut into 1-4 character chunks; digits and punctuation are one token each;
    a space attaches to the following token as "Ġ"; a newline is its own "Ċ" token."""
    out: list[tuple[str, int, int]] = []
    i, n = 0, len(text)
    while i < n:
        j = i
        space = text[j] == " "
        if space:
            j += 1
            if j >= n or text[j] in " \n":
                out.append((encode_piece(" "), i, j))
                i = j
                continue
        ch = text[j]
        if ch == "\n":
            out.append((encode_piece("\n"), j, j + 1))
            i = j + 1
            continue
        if unicodedata.category(ch).startswith("L"):
            k = j
            while k < n and unicodedata.category(text[k]).startswith("L"):
                k += 1
            cut = j
            first = True
            while cut < k:
                size = rng.randint(1, 4)
                end = min(k, cut + size)
                out.append(
                    (
                        encode_piece((" " if space and first else "") + text[cut:end]),
                        i if first else cut,
                        end,
                    )
                )
                first = False
                cut = end
            i = k
            continue
        out.append((encode_piece((" " if space else "") + ch), i, j + 1))
        i = j + 1
    return out
