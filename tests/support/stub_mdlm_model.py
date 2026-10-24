"""A deterministic CPU stand-in for A2DQwen3LMHeadModel (not a real model).

The logits of every position depend on the whole input sequence (like a bidirectional model), so
feeding a wrong canvas changes the output. The mask id is never predicted unless `mask_logit` says
so; the stop id (and each of `extra_stop_ids`) is predicted on a fraction `stop_rate` of the rows.
"""

from types import SimpleNamespace

import torch


class StubMDLMModel:
    def __init__(
        self,
        *,
        vocab: int = 64,
        mask_id: int = 63,
        stop_id: int = 62,
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        stop_rate: float = 0.0,
        mask_logit: float = -1e4,
        extra_stop_ids: tuple[int, ...] = (),
    ) -> None:
        self.vocab = vocab
        self.mask_id = mask_id
        self.stop_id = stop_id
        self.dtype = dtype
        self.seed = seed
        self.stop_rate = stop_rate
        self.mask_logit = mask_logit
        self.extra_stop_ids = extra_stop_ids
        self.device = torch.device("cpu")
        self.n_calls = 0

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        if kwargs:
            raise TypeError(f"unexpected arguments {sorted(kwargs)}")
        if input_ids.shape[0] != 1:
            raise ValueError("batch size is always 1")
        if attention_mask is None or not bool((attention_mask == 1).all()):
            raise ValueError("the sampler passes an all-ones attention mask for batch size 1")
        self.n_calls += 1
        ids = tuple(input_ids[0].tolist())
        gen = torch.Generator().manual_seed((hash(ids) ^ self.seed) % (2**63))
        scale = 0.5 + 3.0 * torch.rand(len(ids), 1, generator=gen)
        logits = torch.randn(len(ids), self.vocab, generator=gen) * scale
        logits[:, self.mask_id] = self.mask_logit
        stop_hit = torch.rand(len(ids), generator=gen) < self.stop_rate
        logits[:, self.stop_id] = torch.where(
            stop_hit, logits.max(dim=-1).values + 2.0, torch.tensor(-1e4)
        )
        for extra in self.extra_stop_ids:  # drawn after the rest: the default stream is unchanged
            hit = torch.rand(len(ids), generator=gen) < self.stop_rate
            logits[:, extra] = torch.where(hit, logits.max(dim=-1).values + 1.0, torch.tensor(-1e4))
        return SimpleNamespace(logits=logits.unsqueeze(0).to(self.dtype))

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
