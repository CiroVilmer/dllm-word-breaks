"""A deterministic CPU stand-in for Fast_dLLM_QwenForCausalLM.forward (not a real model).

Logits depend on (cache contents, fed tokens, row index), so a wrong window or a wrong cache
changes the output. The mask id is never predicted unless `mask_logit` says so; the stop id is
predicted only on a `stop_rate` fraction of rows.
"""

from types import SimpleNamespace

import torch


class StubCache:
    def __init__(self) -> None:
        self.tokens: list[int] = []

    def get_seq_length(self) -> int:
        return len(self.tokens)


class StubV2Model:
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
    ) -> None:
        self.vocab = vocab
        self.mask_id = mask_id
        self.stop_id = stop_id
        self.dtype = dtype
        self.seed = seed
        self.stop_rate = stop_rate
        self.mask_logit = mask_logit
        self.n_calls = 0

    def _row(self, prefix: tuple[int, ...], ids: tuple[int, ...], j: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed((hash((prefix, ids, j)) ^ self.seed) % (2**63))
        scale = 0.5 + 3.0 * torch.rand(1, generator=gen).item()
        row = torch.randn(self.vocab, generator=gen) * scale
        row[self.mask_id] = self.mask_logit
        stop_hit = torch.rand(1, generator=gen).item() < self.stop_rate
        row[self.stop_id] = row.max() + 2.0 if stop_hit else -1e4
        return row

    def forward(
        self,
        input_ids=None,
        use_cache=None,
        past_key_values=None,
        update_past_key_values=False,
        block_size=32,
        **_kwargs,
    ):
        self.n_calls += 1
        if use_cache and past_key_values is None:
            past_key_values = StubCache()
        prefix = tuple(past_key_values.tokens) if past_key_values is not None else ()
        ids = tuple(input_ids[0].tolist())
        rows = [self._row(prefix, ids, j) for j in range(len(ids))]
        logits = torch.stack(rows).unsqueeze(0).to(self.dtype)
        if update_past_key_values and past_key_values is not None:
            past_key_values.tokens.extend(ids)
        return SimpleNamespace(
            logits=logits, past_key_values=past_key_values if use_cache else None
        )

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
