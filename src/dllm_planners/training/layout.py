"""The inference-faithful training canvas (design §5.1, "tres tensores distintos por bloque").

A micro-batch of `TrainExample`s becomes one `Batch`:

- `input_ids [B, P+T]`: every prompt left-padded with `pad_id` to the longest one (width P), then
  the saved target padded with EOS to T = 32·nb. This is pass A's input (the teacher sees the
  true target).
- `target [B, nb, 32]`: the saved target, EOS-padded, cut into blocks of 32 aligned with the
  target's start (inference opens its first block right after the prompt).
- `canvas [B, nb, 32]`: the student's clean block input. Every slot after the first EOS is the
  mask id, as at inference, where the decoder opens a block with all its slots masked; a student
  that saw the EOS padding would know where the answer ends before predicting it. Ruling R12: a
  block wholly after the first EOS is all mask, position 0 included ("every slot after the first
  EOS is a mask" wins over "position 0 is visible"). Otherwise position 0 is the saved token (the
  seed that the causal pass fixes at inference).
- `loss_ok [B, nb, 32]`: False at position 0 of every block and after the first EOS; True at the
  first EOS unless it falls on position 0. A block with `loss_ok[:, b].any()` False has no
  supervised slot in any row: Task 7 does not forward it.

`keep` marks the non-pad columns of `input_ids` and `position_ids` are the row-local RoPE
positions `cumsum(keep) - 1` clamped at 0, exactly as the batched decoder builds them
(`models/nemotron_batch.row_positions`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from dllm_planners.models.nemotron_batch import row_positions


class _Example(Protocol):
    id: str
    prompt_ids: list[int]
    target_ids: list[int]


@dataclass(frozen=True)
class Batch:
    example_ids: list[str]
    input_ids: torch.Tensor  # [B, P+T] long: left-padded prompt + EOS-padded target (pass A)
    keep: torch.Tensor  # [B, P+T] bool: False on the left padding only
    position_ids: torch.Tensor  # [B, P+T] long: row-local RoPE positions
    prompt_len: int  # P, the padded prompt width (the target starts at column P in every row)
    n_blocks: int  # nb, so T = 32·nb
    target: torch.Tensor  # [B, nb, 32] long: saved target, EOS-padded
    canvas: torch.Tensor  # [B, nb, 32] long: target with every slot after the first EOS = mask
    loss_ok: torch.Tensor  # [B, nb, 32] bool: supervised slots
    block: int = 32
    mask_id: int = 100
    eos_id: int = 11

    def blocks_with_loss(self) -> list[int]:
        """Blocks with at least one supervised slot in some row: the only ones to forward."""
        return self.loss_ok.any(dim=(0, 2)).nonzero().flatten().tolist()


def _check_target(ex: _Example, eos_id: int, mask_id: int) -> None:
    tgt = list(ex.target_ids)
    if not tgt or tgt[-1] != eos_id:
        raise ValueError(f"example {ex.id!r}: target must end with its EOS {eos_id}")
    if eos_id in tgt[:-1]:
        raise ValueError(f"example {ex.id!r}: target has an EOS {eos_id} before its last token")
    if mask_id in tgt:
        # on the canvas it would be indistinguishable from a masked slot
        raise ValueError(f"example {ex.id!r}: target contains the mask id {mask_id}")
    if not ex.prompt_ids:
        raise ValueError(f"example {ex.id!r}: empty prompt")


def pack_batch(
    examples: Sequence[_Example],
    *,
    pad_id: int,
    eos_id: int = 11,
    mask_id: int = 100,
    block: int = 32,
) -> Batch:
    """Pack `examples` (each `target_ids` ending with its single EOS, Task 4) into one `Batch`."""
    if not examples:
        raise ValueError("pack_batch needs at least one example")
    for ex in examples:
        _check_target(ex, eos_id, mask_id)
    n = len(examples)
    width = max(len(ex.prompt_ids) for ex in examples)
    nb = max(-(-len(ex.target_ids) // block) for ex in examples)
    t_len = nb * block

    input_ids = torch.full((n, width + t_len), eos_id, dtype=torch.long)
    keep = torch.ones((n, width + t_len), dtype=torch.bool)
    eos_at = torch.empty(n, dtype=torch.long)  # target index of each row's (first) EOS
    for i, ex in enumerate(examples):
        p = len(ex.prompt_ids)
        input_ids[i, : width - p] = pad_id
        keep[i, : width - p] = False
        input_ids[i, width - p : width] = torch.tensor(ex.prompt_ids, dtype=torch.long)
        input_ids[i, width : width + len(ex.target_ids)] = torch.tensor(
            ex.target_ids, dtype=torch.long
        )
        eos_at[i] = len(ex.target_ids) - 1

    target = input_ids[:, width:].reshape(n, nb, block).clone()
    idx = torch.arange(t_len).view(1, nb, block)
    after = idx > eos_at.view(n, 1, 1)
    canvas = target.masked_fill(after, mask_id)
    loss_ok = ~after & (idx % block != 0)
    return Batch(
        example_ids=[str(ex.id) for ex in examples],
        input_ids=input_ids,
        keep=keep,
        position_ids=row_positions(keep),
        prompt_len=width,
        n_blocks=nb,
        target=target,
        canvas=canvas,
        loss_ok=loss_ok,
        block=block,
        mask_id=mask_id,
        eos_id=eos_id,
    )
