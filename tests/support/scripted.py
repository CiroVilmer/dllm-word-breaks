"""A scripted fake model for end-to-end tests: the output of every prompt is a fixed list of word
pieces, so task scores, chrF++ and broken words are known in advance. Works through the bench
loader hook for a dLLM key (full canvas, no prefill, all masked positions fed each step) and for an
AR key (a prefill that forces the first token, then one slot per forward, with the AR cost shape
and `decoding_record`). No model, no weights."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import torch

from dllm_planners.decoding.types import REASON_PREFILL_ARGMAX, ForwardCost, Prefill
from dllm_planners.models.fake import FakeAdapter
from tests.support.bench_fakes import BenchTokenizer

N_PROMPT_IDS = 30  # BenchTokenizer encodes prompt characters to ids 1..29


class ScriptedTokenizer(BenchTokenizer):
    """BenchTokenizer for prompts; ids from 30 are the given output pieces ("Ġ" = a space), then
    the stop and the mask token."""

    def __init__(self, pieces: Sequence[str]) -> None:
        super().__init__(vocab_size=N_PROMPT_IDS)
        self.pieces = [*self.pieces, *pieces, "<|stop|>", "<|mask|>"]
        self.ids = {p: i for i, p in enumerate(self.pieces) if i >= N_PROMPT_IDS}
        self.stop_id = len(self.pieces) - 2
        self.mask_id = len(self.pieces) - 1

    def encode_script(self, pieces: Sequence[str]) -> list[int]:
        return [self.ids[p] for p in pieces]


def prompt_key(text: str) -> tuple[int, ...]:
    """The prompt ids the bench feeds for `text` (chat template "<u>...<a>", one id per char)."""
    return tuple((ord(ch) % 29) + 1 for ch in "<u>" + text + "<a>")


class ScriptedAdapter(FakeAdapter):
    def __init__(
        self, scripts: Mapping[tuple[int, ...], Sequence[int]], tokenizer: ScriptedTokenizer, *, ar
    ) -> None:
        vocab = len(tokenizer.pieces)
        super().__init__(vocab=vocab, mask_id=tokenizer.mask_id, stop_ids=(tokenizer.stop_id,))
        self.scripts = dict(scripts)
        self.ar = ar
        self.stop_id = tokenizer.stop_id
        self._script: Sequence[int] = ()
        self._plen = 0
        self.model = SimpleNamespace(
            config=SimpleNamespace(vocab_size=vocab, _attn_implementation="sdpa"),
            device=torch.device("cpu"),
            parameters=lambda: iter([torch.zeros(1, dtype=torch.float16)]),
        )

    def _logits(self, pos: int) -> torch.Tensor:
        i = pos - self._plen
        tok = self._script[i] if i < len(self._script) else self.stop_id
        row = torch.full((self.vocab,), -20.0)
        row[self.spec.mask_id] = float("-inf")
        row[tok] = 10.0 - 0.01 * i  # left positions slightly more confident
        return row

    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        key = tuple(int(x) for x in prompt_ids.tolist())
        if key not in self.scripts:
            raise KeyError(f"no script for prompt ids {key[:12]}... (prompt route changed?)")
        self._script, self._plen = self.scripts[key], len(key)
        if not self.ar:
            return Prefill(cache=None, cost=None)
        self.calls["prefill"] += 1
        forced = (self._forced(self._plen, REASON_PREFILL_ARGMAX),)
        return Prefill(cache=None, cost=ForwardCost(self._plen, self._plen, 1), forced=forced)

    def forward_window(self, state, window):
        view = super().forward_window(state, window)
        if not self.ar:
            return view
        # one new token fed, attending to the cache plus itself (models/ar.py decode shape)
        return dataclasses.replace(view, cost=ForwardCost(1, window.end, 1))

    def decoding_record(self, max_new_tokens: int) -> dict:
        return {"do_sample": False, "max_new_tokens": max_new_tokens, "cache": "scripted"}


class ScriptedLoader:
    """Bench loader hook: AR keys (registry `pairs`) get the AR shape, dLLM keys the canvas."""

    def __init__(self, tokenizer: ScriptedTokenizer, scripts_by_model: Mapping[str, Mapping]):
        self.tokenizer = tokenizer
        self.scripts_by_model = scripts_by_model
        self.calls: list[str] = []

    def __call__(
        self, model_key: str, entry: dict, cfg
    ) -> tuple[ScriptedAdapter, ScriptedTokenizer]:
        self.calls.append(model_key)
        ar = entry.get("paradigm") == "autoregressive"
        return ScriptedAdapter(
            self.scripts_by_model[model_key], self.tokenizer, ar=ar
        ), self.tokenizer
