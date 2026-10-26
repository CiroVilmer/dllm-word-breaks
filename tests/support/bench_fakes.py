"""Test doubles for the bench: the fake adapter and tokenizer plus what `make_manifest` and
`encode_prompt` read from a real model and tokenizer, and a loader hook that counts loads."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import torch

from dllm_planners.models.fake import FakeAdapter, FakeTokenizer

STOP_ID = 30
V2_KEYS = ("fast-dllm-v2-1.5b", "fast-dllm-v2-7b")


class BenchTokenizer(FakeTokenizer):
    """Encodes text to ids in 1..29 (never the mask 31 or the stop 30), one id per character."""

    def __call__(self, text: str, **_kwargs: Any) -> SimpleNamespace:
        ids = [(ord(ch) % 29) + 1 for ch in text]
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

    def apply_chat_template(self, messages, **_kwargs: Any) -> str:
        return "<u>" + messages[-1]["content"] + "<a>"

    def convert_ids_to_tokens(self, ids):  # HF accepts a bare int too
        if isinstance(ids, int):
            return self.pieces[ids]
        return super().convert_ids_to_tokens(ids)


class RngAdapter(FakeAdapter):
    """A fake whose logits also depend on the global torch RNG, so outputs change with the seed
    set before a decode (like Dream's sampling). Records one RNG draw per decode in `draws`.
    `crash_after` raises inside the n-th forward overall, to simulate a crash mid sample."""

    def __init__(self, *, crash_after: int | None = None, noise: float = 3.0, **kwargs: Any):
        super().__init__(**kwargs)
        self.noise = noise
        self.crash_after = crash_after
        self.n_calls = 0
        self.draws: list[float] = []
        self._fresh = True
        self.model = SimpleNamespace(
            config=SimpleNamespace(vocab_size=self.vocab, _attn_implementation="sdpa"),
            device=torch.device("cpu"),
            parameters=lambda: iter([torch.zeros(1, dtype=torch.float16)]),
        )

    def _logits(self, pos: int) -> torch.Tensor:
        row = super()._logits(pos)
        return row + torch.randn(self.vocab) * self.noise

    def prefill(self, prompt_ids: torch.Tensor):
        self._fresh = True
        return super().prefill(prompt_ids)

    def forward_window(self, state, window):
        self.n_calls += 1
        if self.crash_after is not None and self.n_calls > self.crash_after:
            raise RuntimeError("simulated crash")
        if self._fresh:
            self.draws.append(float(torch.rand(1)))
            self._fresh = False
        return super().forward_window(state, window)


class CountingLoader:
    """The bench `loader` hook: (model_key, entry, cfg) -> (adapter, tokenizer). Counts loads."""

    def __init__(self, *, crash_after: int | None = None) -> None:
        self.calls: list[str] = []
        self.adapters: list[RngAdapter] = []
        self.crash_after = crash_after

    def __call__(self, model_key: str, entry: dict, cfg) -> tuple[RngAdapter, BenchTokenizer]:
        self.calls.append(model_key)
        adapter = RngAdapter(
            blocks=model_key in V2_KEYS, stop_ids=(STOP_ID,), crash_after=self.crash_after
        )
        self.adapters.append(adapter)
        return adapter, BenchTokenizer()


def write_dataset(
    path,
    ids: Sequence[str],
    *,
    chat: bool = True,
    text: str | None = None,
    tags: dict[str, Sequence[str]] | None = None,
) -> None:
    """One item per id. `tags` maps an id to its tags (default: none)."""
    import json

    lines = []
    for item_id in ids:
        obj = {
            "id": item_id,
            "lang": "es",
            "text": text or f"Prompt de prueba {item_id}.",
            "chat": chat,
            "source": "test",
            "license": "CC0",
            "author": "test",
            "tags": list((tags or {}).get(item_id, ())),
        }
        lines.append(json.dumps(obj, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
