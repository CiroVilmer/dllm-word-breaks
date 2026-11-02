"""Spy on HF `DynamicCache` traffic (transformers 4.57.6) for the analytic-cost tests: every
`update` (positions written and cache length after it) and every `cache[layer]` read (cache
length returned), grouped by top-level model forward."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from transformers.cache_utils import DynamicCache


@dataclass(frozen=True)
class CacheEvent:
    kind: str  # "update" or "get"
    layer: int
    new: int  # positions written (0 for "get")
    total: int  # cache length after the update, or the length a "get" returned


@dataclass
class CacheSpy:
    forwards: list[list[CacheEvent]] = field(default_factory=list)

    def _add(self, event: CacheEvent) -> None:
        if not self.forwards:
            self.forwards.append([])
        self.forwards[-1].append(event)

    def writes(self) -> list[tuple[int, int]]:
        """(layer, positions written) of every update, in order."""
        return [(e.layer, e.new) for f in self.forwards for e in f if e.kind == "update"]

    def cached_before(self) -> list[set[int]]:
        """Per forward, the cache lengths attention found before this forward's positions: an
        update's total minus what it wrote, or what a `cache[layer]` read returned."""
        return [
            {e.total - e.new for e in f if e.kind == "update" or e.kind == "get"}
            for f in self.forwards
        ]


def spy_cache(monkeypatch: Any, model: Any = None) -> CacheSpy:
    """Patch `DynamicCache.update` and `__getitem__`; with `model`, start a new group of events
    at each of its top-level forwards (a forward pre-hook)."""
    spy = CacheSpy()
    original_update = DynamicCache.update
    original_get = DynamicCache.__getitem__

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        keys, values = original_update(self, key_states, value_states, layer_idx, cache_kwargs)
        spy._add(CacheEvent("update", layer_idx, int(key_states.shape[-2]), int(keys.shape[-2])))
        return keys, values

    def get(self, layer_idx):
        keys, values = original_get(self, layer_idx)
        spy._add(CacheEvent("get", layer_idx, 0, int(keys.shape[-2])))
        return keys, values

    monkeypatch.setattr(DynamicCache, "update", update)
    monkeypatch.setattr(DynamicCache, "__getitem__", get)
    if model is not None:
        model.register_forward_pre_hook(lambda *_: spy.forwards.append([]))
    return spy
