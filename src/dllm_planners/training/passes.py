"""The two forward passes of the Spanish fine-tune (design §5.1): the teacher (pass A) and the
student block forward (pass B), built to see exactly what an inference denoise forward sees.

Pass A, `teacher_pass`: no grad, eval mode, adapter off (`diffusion_mode(model, False)`), causal,
over the whole left-padded prompt + EOS-padded target, with the cache kept. It gives the KV cache
of every position and the AR logits; `TeacherOut.ar_logits[:, t]` is the logit at absolute
position P + t - 1, the one that predicts target slot t (contract with `losses.block_terms`,
which takes `ar_logits[:, 32·b : 32·b + 32]`).

Pass B, `student_block`: the adapter on (`diffusion_mode(model, True)`), one block of 32 slots fed
against the teacher cache CROPPED to the P + 32·b positions before the block, `use_cache=False`,
with the row-local position ids and the padded key mask over the prefix plus the 32 block slots.
That is the batched decoder's denoise forward (`models/nemotron_batch._diffusion`), whose cache at
block b holds exactly the prompt and the committed blocks before it.

Why the crop is the whole guard [sourced: modeling_ministral.py of
nvidia/Nemotron-Labs-Diffusion-3B at revision 0d51902d, L154-176]: with `use_cache=False` the
attention concatenates EVERY cached key and value with the block's (L159-162) and, in diffusion
mode, calls the attention function with mask None and `is_causal=False` (L168-178). Fed the full
teacher cache, the student would attend to the clean answer of its own block and of later blocks.

What the remote forward does in `train()` mode, checked at the same revision:
- `NemotronLabsDiffusionModel.forward` (modeling_nemotron_labs_diffusion.py L235-379) switches to
  its training path (the internal `forward_process` noising, the doubled block-diff input and the
  loss) on `labels is not None`, never on `self.training` (L265-303, `is_training=(labels is not
  None)` at L293). These passes never pass labels, so the inference path runs.
- `dlm_paradigm` is `bidirectional` in the pinned config.json (L16), so the layers use
  `Ministral3Attention`, not the flex-attention block-diff class
  (modeling_nemotron_labs_diffusion.py L172-177).
- `self.training` only selects the attention dropout (modeling_ministral.py L175, L188), and
  `attention_dropout` is 0.0 in the pinned config (L7); the LoRA dropout is 0 (Global
  Constraints).
- The decoder layer is a `GradientCheckpointingLayer` (modeling_ministral.py L236). With
  checkpointing enabled and the module training, transformers 4.57.6 sets `past_key_values=None`
  (and `use_cache=False`) before the layer runs (`modeling_layers.py` L60-93), so pass B would
  silently lose its prefix. `assert_no_stock_checkpointing` refuses such a model and
  `student_block` calls it first. [measured: a one-off check on the tiny NLD, CPU fp32,
  2026-12-02, that is not kept as a test and whose output was not saved: in train mode with
  checkpointing enabled and the guard bypassed, changing a prompt token moved the student logits
  by 0.0; in eval mode by 1.31. What the tests keep: `test_stock_checkpointing_is_refused` (the
  guard refuses) and `test_prefix_change_moves_student_logits_in_train_mode` (without
  checkpointing, a prefix change does move the logits), both in tests/oracle/
  test_ft_passes_tiny.py; not reviewed by a human]

Tested on the tiny real-code model only (tests/oracle/test_ft_passes_tiny.py, CPU fp32); the
same equalities on the real weights in bf16 are not checked here [hypothesis: they hold up to
bf16 noise; the S1 gate re-runs them].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from dllm_planners.models.nemotron import diffusion_mode
from dllm_planners.models.nemotron_attention import padded_attention
from dllm_planners.training.layout import Batch


def assert_no_stock_checkpointing(model: Any) -> None:
    """Raise RuntimeError if stock gradient checkpointing is on anywhere in `model` (the model's
    `is_gradient_checkpointing`, or any module with `gradient_checkpointing=True`): in training
    it drops the cache that pass B needs (`modeling_layers.py` L60-93, transformers 4.57.6)."""
    flagged = [
        name or "<root>"
        for name, module in model.named_modules()
        if getattr(module, "gradient_checkpointing", False) is True
    ]
    if getattr(model, "is_gradient_checkpointing", False) or flagged:
        raise RuntimeError(
            "stock gradient checkpointing is enabled ("
            + (", ".join(flagged[:3]) or "is_gradient_checkpointing")
            + "): in training it sets past_key_values=None, so the student would lose its "
            "prefix; use an explicit recomputation that keeps the teacher cache"
        )


@dataclass(frozen=True)
class TeacherOut:
    cache: Any  # DynamicCache over all P + T positions (no grad)
    ar_logits: torch.Tensor  # [B, T, V]: ar_logits[:, t] = AR logit at P + t - 1 (predicts t)


def _device(model: Any) -> torch.device:
    return next(model.parameters()).device


def teacher_pass(model: Any, batch: Batch) -> TeacherOut:
    """Pass A over `batch.input_ids` (see the module doc). The model runs in eval mode and its
    previous mode (train or eval) is restored afterwards, also when the forward raises."""
    device = _device(model)
    p = batch.prompt_len
    total = batch.input_ids.shape[1]
    t_len = total - p
    if t_len != batch.block * batch.n_blocks or p < 1:
        raise ValueError(f"batch of width {total} does not hold P = {p} + {batch.n_blocks} blocks")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), padded_attention(model) as set_keep:
            set_keep(batch.keep.to(device))
            with diffusion_mode(model, False):
                out = model(
                    batch.input_ids.to(device),
                    position_ids=batch.position_ids.to(device),
                    use_cache=True,
                    use_causal_mask=True,
                )
    finally:
        model.train(was_training)
    cache = out.past_key_values
    if cache is None or int(cache.get_seq_length()) != total:
        found = None if cache is None else int(cache.get_seq_length())
        raise RuntimeError(f"teacher cache holds {found} positions, expected P + T = {total}")
    # the logit at P + t - 1 predicts target slot t (no logit shift in the model's head). A copy,
    # not a view: a view would keep the whole [B, P + T, V] logits alive through every student
    # forward and backward of the micro-batch (as `nemotron_batch` copies its prefill logits).
    ar_logits = out.logits[:, p - 1 : p - 1 + t_len].clone()
    del out
    return TeacherOut(cache=cache, ar_logits=ar_logits)


def cropped_cache(cache: Any, length: int) -> Any:
    """A new `DynamicCache` holding the first `length` positions of every layer of `cache`, in
    fresh storage (the input is never mutated, and writing to the copy does not touch it)."""
    from transformers import DynamicCache

    total = int(cache.get_seq_length())
    if not 1 <= length <= total:
        raise ValueError(f"crop length {length} outside [1, {total}]")
    out = DynamicCache()
    for idx, layer in enumerate(cache.layers):
        # DynamicLayer.update concatenates onto an empty tensor: always a new tensor
        out.update(layer.keys[:, :, :length], layer.values[:, :, :length], idx)
    return out


def student_block(
    model: Any, batch: Batch, teacher: TeacherOut, b: int, block_input: torch.Tensor
) -> torch.Tensor:
    """Pass B for block `b`: `[B, 32, V]` logits (the logit at slot k predicts slot k), on the
    model's device, with grad if grad is enabled. `block_input` is the block's noisy canvas,
    `masks.student_input(batch, draws, b)`. Runs in whatever mode the model is in (train mode
    for training: the inference path either way, see the module doc). Refuses (ValueError) a
    `teacher` whose cache length is not the batch's width P + T or whose AR logits are not
    `[B, T, ...]`: the teacher of another batch (a same-shape one cannot be told apart)."""
    assert_no_stock_checkpointing(model)
    if not 0 <= b < batch.n_blocks:
        raise ValueError(f"block {b} outside [0, {batch.n_blocks})")
    blk = batch.block
    n, total = batch.input_ids.shape
    if tuple(block_input.shape) != (n, blk):
        raise ValueError(f"block_input {tuple(block_input.shape)} is not [B, {blk}]")
    cached = int(teacher.cache.get_seq_length())
    t_len = blk * batch.n_blocks
    if cached != total or tuple(teacher.ar_logits.shape[:2]) != (n, t_len):
        raise ValueError(
            f"the teacher does not belong to this batch: cache of {cached} positions and AR "
            f"logits {tuple(teacher.ar_logits.shape[:2])}, expected {total} and ({n}, {t_len})"
        )
    device = _device(model)
    start = batch.prompt_len + blk * b
    cache = cropped_cache(teacher.cache, start)
    with padded_attention(model) as set_keep:
        set_keep(batch.keep[:, : start + blk].to(device))
        with diffusion_mode(model, True):
            out = model(
                block_input.to(device),
                past_key_values=cache,
                use_cache=False,
                position_ids=batch.position_ids[:, start : start + blk].to(device),
            )
    return out.logits
