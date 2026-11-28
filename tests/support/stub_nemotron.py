"""A deterministic CPU stand-in for the Nemotron-Labs-Diffusion model (not a real model).

It mimics only the surface the adapters use: `.encoder.layers[i].self_attn.diffusion_lm` (the mode
flag `diffusion_mode` flips) and a `forward` with the keyword arguments of the remote code's
encoder call, returning an object with `.logits` and `.past_key_values`. The logits of every
position depend on the whole input sequence (so a wrong canvas changes the output) and on the
mode flag of layer 0. `calls` counts forwards by kind: "prefill" (use_cache and no cache given),
"cached" (a cache given), "full" (no cache). `log` keeps one `StubCall` per forward (kind, every
layer's mode flag at call time, `use_causal_mask`, `use_cache`, input length, cache length before
the call), so tests can check the mode of each call without reading it off the logits. The
returned cache is a `StubCache` with `get_seq_length()`, like a transformers DynamicCache.

The AR path of the remote code (`ar_generate`) calls `model.encoder(...)` and
`model.diffusion_head(...)` instead of `forward`; the stub mimics that surface too. `encoder` is a
causal stand-in over an HF `DynamicCache` (it stores each fed position's embedding as the cache's
keys, so a wrong cache, wrong `position_ids` or a fed sentinel changes the output), it refuses a
`cache_position` or `position_ids` that are not the next positions after the cache, and its mode
effect is strong (a large shift of the hidden state when layer 0's flag is on, so a call in the
wrong mode changes the argmax). Each encoder call is recorded in `encoder_calls` (mode, fed
length, cache length before the call).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch


@dataclass(frozen=True)
class StubCache:
    length: int

    def get_seq_length(self) -> int:
        return self.length


@dataclass(frozen=True)
class StubCall:
    kind: str
    modes: tuple[bool, ...]  # self_attn.diffusion_lm of every layer that has it
    causal: bool  # use_causal_mask
    use_cache: bool
    q_len: int
    cache_len: int  # cache length before the call (0 without a cache)


class _Attn:
    def __init__(self, diffusion_lm: bool) -> None:
        self.diffusion_lm = diffusion_lm


class _Layer:
    def __init__(self, diffusion_lm: bool) -> None:
        self.self_attn = _Attn(diffusion_lm)


class _Encoder:
    """`model.encoder`: the layers (mode flags) plus a callable causal forward."""

    def __init__(self, owner: StubNemotronModel, n_layers: int, diffusion_lm: bool) -> None:
        self.layers = [_Layer(diffusion_lm) for _ in range(n_layers)]
        self._owner = owner

    def __call__(
        self,
        input_ids,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        cache_position=None,
        attention_mask=None,
    ):
        owner = self._owner
        mode = bool(self.layers[0].self_attn.diffusion_lm)
        n = input_ids.shape[1]
        past = 0 if past_key_values is None else int(past_key_values.get_seq_length())
        owner.encoder_calls.append({"mode": mode, "q_len": n, "past_len": past})
        expected = torch.arange(past, past + n)
        if cache_position is None or not torch.equal(cache_position.cpu(), expected):
            raise ValueError(f"cache_position {cache_position} is not {expected.tolist()}")
        if position_ids is None or not torch.equal(position_ids[0].cpu(), expected):
            raise ValueError(f"position_ids {position_ids} is not {expected.tolist()}")
        emb = owner._emb[input_ids] + 0.5 * owner._pos[position_ids]  # [B, n, 16]
        if past_key_values is not None and use_cache:
            keys, _ = past_key_values.update(emb.unsqueeze(1), emb.unsqueeze(1), 0)
            full = keys[:, 0]
        else:
            full = emb
        ctx = full.cumsum(dim=1)[:, -n:]
        hidden = emb + 0.1 * ctx + float(mode) * owner._mode_shift
        return SimpleNamespace(last_hidden_state=hidden, past_key_values=past_key_values)


class StubNemotronModel:
    def __init__(
        self,
        *,
        n_layers: int = 2,
        diffusion_lm: bool = True,
        vocab: int = 128,
        seed: int = 0,
    ) -> None:
        self.encoder = _Encoder(self, n_layers, diffusion_lm)
        self.vocab = vocab
        self.config = SimpleNamespace(vocab_size=vocab, _attn_implementation="stub")
        self.device = torch.device("cpu")
        gen = torch.Generator().manual_seed(seed)
        self._emb = torch.randn(vocab, 16, generator=gen)
        self._out = torch.randn(16, vocab, generator=gen)
        self.calls: dict[str, int] = {"prefill": 0, "cached": 0, "full": 0}
        self.log: list[StubCall] = []
        # drawn after `_emb` and `_out`, so `forward` outputs are as before these were added
        self._pos = torch.randn(256, 16, generator=gen)
        self._mode_shift = 5.0 * torch.randn(16, generator=gen)
        self.encoder_calls: list[dict] = []

    def diffusion_head(self, hidden):
        return hidden @ self._out

    @property
    def n_calls(self) -> int:
        return sum(self.calls.values())

    def forward(
        self,
        input_ids,
        past_key_values=None,
        use_cache=False,
        use_causal_mask=False,
        attention_mask=None,
        position_ids=None,
    ):
        kind = "cached" if past_key_values is not None else ("prefill" if use_cache else "full")
        self.calls[kind] += 1
        cache_len = 0 if past_key_values is None else int(past_key_values.get_seq_length())
        self.log.append(
            StubCall(
                kind=kind,
                modes=tuple(
                    layer.self_attn.diffusion_lm
                    for layer in self.encoder.layers
                    if hasattr(layer.self_attn, "diffusion_lm")
                ),
                causal=bool(use_causal_mask),
                use_cache=bool(use_cache),
                q_len=int(input_ids.shape[1]),
                cache_len=cache_len,
            )
        )
        mode = float(self.encoder.layers[0].self_attn.diffusion_lm)
        emb = self._emb[input_ids]  # [B, L, 16]
        if use_causal_mask:
            ctx = emb.cumsum(dim=1)
        else:
            ctx = emb.sum(dim=1, keepdim=True).expand_as(emb)
        logits = (emb + 0.1 * ctx + mode * 0.01) @ self._out
        cache = None
        if use_cache:
            cache = StubCache(length=cache_len + int(input_ids.shape[1]))
        return SimpleNamespace(logits=logits, past_key_values=cache)

    __call__ = forward
