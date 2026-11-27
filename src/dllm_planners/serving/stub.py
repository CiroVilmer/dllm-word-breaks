"""A CPU stand-in for Fast-dLLM v2 behind the real chat server (`scripts/serve.py --chat-stub`).

For trying the chat page in a browser with no weights and no GPU: the real tokenizer (from the
local HF cache), the real batched loop and planners, and `StubV2BatchModel` logits (a copy,
`serving/stub_model.py`) restricted to the tokens of a short list of Spanish and English words,
so replies look like (meaningless) words and multi-token words show up. NOT a model: its text
is noise and nothing it produces is data.
Its chats go to their own store (`runs/chat-stub` by default) and `/api/chat/info` says `stub`.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import torch

from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from dllm_planners.serving.stub_model import StubV2BatchModel
from dllm_planners.tokenization.piece_table import PieceTable

_sleep = time.sleep  # its own name, so a test can replace it alone

STUB_WORDS: tuple[str, ...] = (
    # Spanish, several split into more than one token by a Qwen2 tokenizer [hipótesis: unmeasured
    # per word; the page shows which ones are]
    "hola", "gracias", "modelo", "difusión", "palabra", "planificador", "revelar", "lenguaje",
    "español", "inglés", "rápido", "lento", "máscara", "tokenización", "desenmascarar", "paso",
    "resultado", "pregunta", "respuesta", "experimento", "universidad", "computadora", "entonces",
    "porque", "también", "siempre", "nunca", "mañana", "ayer", "hoy", "el", "la", "de", "que", "y",
    "en", "un", "una", "con", "por", "para", "es", "son", "muy", "más",
    # English
    "hello", "model", "diffusion", "word", "planner", "reveal", "language", "fast", "slow",
    "the", "a", "of", "and", "to", "is", "with",
)  # fmt: skip


class StubChatModel(StubV2BatchModel):
    """`StubV2BatchModel` whose logits are -1e4 outside `allowed` (and the stop id), plus what
    `make_manifest` reads from a real model (`config`, one parameter's dtype)."""

    def __init__(self, *, allowed: Sequence[int], delay_s: float = 0.0, **kw: Any) -> None:
        super().__init__(**kw)
        self.allowed = torch.tensor(sorted(set(allowed)), dtype=torch.long)
        self.delay_s = delay_s
        self.config = SimpleNamespace(vocab_size=self.vocab, _attn_implementation="sdpa")

    def parameters(self):
        return iter([torch.zeros(1)])

    def _row(self, key: tuple, j: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed((hash((key, j)) ^ self.seed) % (2**63))
        scale = 0.5 + 3.0 * torch.rand(1, generator=gen).item()
        row = torch.full((self.vocab,), -1e4)
        row[self.allowed] = torch.randn(len(self.allowed), generator=gen) * scale
        stop_hit = torch.rand(1, generator=gen).item() < self.stop_rate
        row[self.stop_id] = row.max() + 2.0 if stop_hit else -1e4
        return row

    def forward(self, *args, **kwargs):
        if self.delay_s:
            _sleep(self.delay_s)  # so the live reveal is slow enough to watch
        return super().forward(*args, **kwargs)


def _word_ids(tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    for word in STUB_WORDS:
        for text in (word, " " + word):
            out = tokenizer(text, add_special_tokens=False, return_tensors="pt")
            ids.update(int(i) for i in out.input_ids[0].tolist())
    return ids


def stub_loader(
    tokenizer: Any,
    *,
    mask_id: int,
    stop_id: int,
    pad_id: int,
    vocab: int,
    delay_s: float = 0.0,
    stop_rate: float = 0.02,
    seed: int = 0,
):
    """A `HarnessBackend` loader: the stub model in the real batched adapter, with the R3 piece
    table built from `tokenizer` (the one-per-word groupings need it)."""
    allowed = _word_ids(tokenizer) - {mask_id, stop_id, pad_id}
    if not allowed:
        raise ValueError("the tokenizer gives no word tokens for STUB_WORDS")

    def load():
        model = StubChatModel(
            allowed=sorted(allowed),
            delay_s=delay_s,
            vocab=vocab,
            mask_id=mask_id,
            stop_id=stop_id,
            pad_id=pad_id,
            stop_rate=stop_rate,
            seed=seed,
        )
        table = PieceTable.from_tokenizer(tokenizer, vocab_size=vocab)
        adapter = FastDLLMv2BatchAdapter(
            model,
            mask_id=mask_id,
            stop_id=stop_id,
            pad_id=pad_id,
            block_cache=True,
            piece_table=table,
        )
        return adapter, tokenizer

    return load
