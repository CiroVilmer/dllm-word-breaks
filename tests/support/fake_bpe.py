"""A tiny byte-level-BPE-like fake tokenizer for word-rule tests (no downloads).

Pieces are given as GPT-2 byte-level strings ("Ġ" = space, "Ċ" = newline, mojibake for non-ASCII).
Only the members `PieceTable.from_tokenizer` uses are implemented.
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


def encode_bytes(data: bytes) -> str:
    return "".join(B2U[b] for b in data)


def encode_piece(text: str) -> str:
    """Text to byte-level piece string (what `convert_ids_to_tokens` returns)."""
    return encode_bytes(text.encode("utf-8"))


def decode_piece(piece: str) -> str:
    """Byte-level piece string to text; partial UTF-8 becomes U+FFFD."""
    return bytes(U2B[c] for c in piece).decode("utf-8", "replace")


def decode_pieces(pieces: Sequence[str]) -> str:
    """Decode the concatenated bytes of several pieces (byte-split characters re-join)."""
    return decode_piece("".join(pieces))


class FakeBPETokenizer:
    def __init__(self, pieces: Sequence[str], added_ids: Sequence[int] = ()):
        self.pieces = list(pieces)
        self.added_tokens_decoder = dict.fromkeys(added_ids)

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


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def chunk_text(text: str, rng: random.Random) -> list[tuple[str, int, int]]:
    """Split text into pieces (piece_string, char_start, char_end).

    Letter runs are cut into 1-4 character chunks; a non-ASCII letter is sometimes split at
    the byte level (the pieces then decode to U+FFFD; the second one gets an empty or
    following-characters span); punctuation or a symbol followed by a letter sometimes forms
    one piece with up to four letters ("'s", "(ab"); digits and other punctuation are one
    token each; a space attaches to the following token as "Ġ"; a newline is its own "Ċ" token.
    """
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
        if _is_letter(ch):
            k = j
            while k < n and _is_letter(text[k]):
                k += 1
            cut = j
            first = True
            while cut < k:
                end = min(k, cut + rng.randint(1, 4))
                body = (" " if space and first else "") + text[cut:end]
                start = i if first else cut
                nonascii = [c for c, x in enumerate(body) if ord(x) > 127]
                if nonascii and rng.random() < 0.4:
                    c = nonascii[0]
                    data = body.encode("utf-8")
                    pos = len(body[:c].encode("utf-8")) + 1  # inside that character's bytes
                    shift = 1 if space and first else 0
                    char_end = cut + (c - shift) + 1
                    out.append((encode_bytes(data[:pos]), start, char_end))
                    out.append((encode_bytes(data[pos:]), char_end, end))
                else:
                    out.append((encode_piece(body), start, end))
                first = False
                cut = end
            i = k
            continue
        category = unicodedata.category(ch)
        nxt = text[j + 1] if j + 1 < n else ""
        if category[0] in "PS" and nxt and _is_letter(nxt) and rng.random() < 0.5:
            k = j + 1
            while k < n and _is_letter(text[k]):
                k += 1
            end = min(k, j + 1 + rng.randint(1, 4))
            out.append((encode_piece((" " if space else "") + text[j:end]), i, end))
            i = end
            continue
        out.append((encode_piece((" " if space else "") + ch), i, j + 1))
        i = j + 1
    return out
