"""A deterministic CPU stand-in for DreamModel (not a real model) that the verbatim official
`diffusion_generate` (tests/support/official_dream.py) can drive.

The logits of every position depend on the whole input sequence (StubMDLMModel's recipe), so a
wrong canvas changes the output. It accepts only what the official sampler passes for batch size 1
without padding: `self(x, "full", None)` [generation_utils.py L401-L411 @05334cb9].
"""

import torch

from tests.support.official_dream import DreamGenerationConfig, DreamGenerationMixin
from tests.support.stub_mdlm_model import StubMDLMModel


class StubDreamModel(DreamGenerationMixin):
    def __init__(
        self,
        *,
        vocab: int = 64,
        mask_id: int = 63,
        stop_id: int = 62,
        extra_stop_ids: tuple[int, ...] = (61,),
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        stop_rate: float = 0.0,
    ) -> None:
        self.inner = StubMDLMModel(
            vocab=vocab,
            mask_id=mask_id,
            stop_id=stop_id,
            dtype=dtype,
            seed=seed,
            stop_rate=stop_rate,
            extra_stop_ids=extra_stop_ids,
        )
        self.mask_id = mask_id
        self.device = torch.device("cpu")
        self.generation_config = DreamGenerationConfig(
            mask_token_id=mask_id, bos_token_id=1, eos_token_id=stop_id, pad_token_id=stop_id
        )

    @property
    def n_calls(self) -> int:
        return self.inner.n_calls

    @n_calls.setter
    def n_calls(self, value: int) -> None:
        self.inner.n_calls = value

    def __call__(self, input_ids, attention_mask, tok_idx):
        if attention_mask != "full" or tok_idx is not None:
            raise ValueError("batch size 1 without padding: the sampler passes 'full' and None")
        return self.inner.forward(input_ids, attention_mask=torch.ones_like(input_ids))

    def official(self, ids, *, max_new, steps, alg, temperature, top_p=None, top_k=None):
        """Run the official sampler on a 1-D prompt; returns the canvas as a list."""
        out = self.diffusion_generate(
            ids.unsqueeze(0),
            generation_config=DreamGenerationConfig(
                mask_token_id=self.mask_id,
                bos_token_id=1,
                eos_token_id=self.generation_config.eos_token_id,
                pad_token_id=self.generation_config.pad_token_id,
                max_new_tokens=max_new,
                steps=steps,
                alg=alg,
                alg_temp=0.0,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            ),
        )
        return out[0].tolist()
