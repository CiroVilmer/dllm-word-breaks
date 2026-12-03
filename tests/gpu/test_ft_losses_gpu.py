"""Task 5 on a CUDA device: the loss terms of `block_terms` with the logits on the accelerator
equal the CPU ones, and a repeated call on the same CUDA logits is bit-identical (forward only).
Tiny tensors (a few KB): no model is loaded. Skipped without CUDA; GPU tier, human-run."""

from __future__ import annotations

import pytest
import torch

from dllm_planners.training.layout import pack_batch
from dllm_planners.training.losses import active_set, block_contribution, block_terms
from dllm_planners.training.masks import count_update, draw
from tests.unit.test_ft_losses import PAD, V, many

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("arm", ["m1", "m2"])
def test_block_terms_on_cuda_logits_match_cpu(arm):
    # Batch and Draws stay on the CPU; only the [B, 32, V] logits live on the accelerator.
    # Tiny tensors (a few KB): no model is loaded.
    batch = pack_batch(many(6, seed=8), pad_id=PAD)
    d = draw(batch, arm=arm, seed=0, epoch=0)
    c = count_update([batch], [d])
    g = torch.Generator().manual_seed(9)
    n_pard = 0
    for b in range(batch.n_blocks):
        tgt = batch.target[:, b]
        s = torch.randn(6, 32, V, generator=g) + 4.0 * torch.nn.functional.one_hot(tgt, V)
        t = torch.randn(6, 32, V, generator=g) + 3.0 * torch.nn.functional.one_hot(tgt, V)
        s_cpu = s.clone().requires_grad_(True)
        s_gpu = s.cuda().requires_grad_(True)
        ref = block_terms(s_cpu, t, batch, d, b, k=8)
        got = block_terms(s_gpu, t.cuda(), batch, d, b, k=8)
        assert torch.equal(active_set(s_gpu, batch, d, b).cpu(), active_set(s_cpu, batch, d, b))
        for name in ("rand_ce_sum", "pard_loss"):
            assert getattr(got, name).device.type == "cuda"
            assert torch.allclose(getattr(got, name).cpu(), getattr(ref, name), atol=1e-5)
        for name in ("pard_active", "argmax_agree", "n_active"):
            assert torch.equal(getattr(got, name).cpu(), getattr(ref, name))
        block_contribution(ref, c, arm).backward()
        block_contribution(got, c, arm).backward()
        assert torch.allclose(s_gpu.grad.cpu(), s_cpu.grad, atol=1e-5)
        # deterministic: the same call twice gives bit-identical terms and gradients
        again = block_terms(s_gpu, t.cuda(), batch, d, b, k=8)
        assert torch.equal(again.pard_loss, got.pard_loss)
        assert torch.equal(again.rand_ce_sum, got.rand_ce_sum)
        n_pard += int(got.pard_active.sum())
    assert (n_pard > 0) == (arm == "m2")  # the PARD path ran on the accelerator in M2
