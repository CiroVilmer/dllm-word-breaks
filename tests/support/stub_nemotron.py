"""A deterministic CPU stand-in for the Nemotron-Labs-Diffusion model (not a real model).

It mimics only the surface the adapters use: `.encoder.layers[i].self_attn.diffusion_lm` (the mode
flag `diffusion_mode` flips) and a `forward` with the keyword arguments of the remote code's
encoder call, returning an object with `.logits` and `.past_key_values`. The logits of every
position depend on the whole input sequence (so a wrong canvas changes the output) and on the
mode flag of layer 0. `calls` counts forwards by kind: "prefill" (use_cache and no cache given),
"cached" (a cache given), "full" (no cache).
"""

from __future__ import annotations

from types import SimpleNamespace

import torch


class _Attn:
    def __init__(self, diffusion_lm: bool) -> None:
        self.diffusion_lm = diffusion_lm


class _Layer:
    def __init__(self, diffusion_lm: bool) -> None:
        self.self_attn = _Attn(diffusion_lm)


class StubNemotronModel:
    def __init__(
        self,
        *,
        n_layers: int = 2,
        diffusion_lm: bool = True,
        vocab: int = 128,
        seed: int = 0,
    ) -> None:
        self.encoder = SimpleNamespace(layers=[_Layer(diffusion_lm) for _ in range(n_layers)])
        self.vocab = vocab
        self.device = torch.device("cpu")
        gen = torch.Generator().manual_seed(seed)
        self._emb = torch.randn(vocab, 16, generator=gen)
        self._out = torch.randn(16, vocab, generator=gen)
        self.calls: dict[str, int] = {"prefill": 0, "cached": 0, "full": 0}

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
        mode = float(self.encoder.layers[0].self_attn.diffusion_lm)
        emb = self._emb[input_ids]  # [B, L, 16]
        if use_causal_mask:
            ctx = emb.cumsum(dim=1)
        else:
            ctx = emb.sum(dim=1, keepdim=True).expand_as(emb)
        logits = (emb + 0.1 * ctx + mode * 0.01) @ self._out
        cache = None
        if use_cache:
            prev = 0 if past_key_values is None else past_key_values.length
            cache = SimpleNamespace(length=prev + input_ids.shape[1])
        return SimpleNamespace(logits=logits, past_key_values=cache)

    __call__ = forward
