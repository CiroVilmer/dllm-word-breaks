"""Keyed random draws for the M1 and M2 training losses (design §5.1-5.3).

Every draw comes from its own generator keyed by (seed, epoch, example id, block, stream), with
streams `mask`, `branch` and `frontier`. A draw therefore depends on nothing else: not on the arm,
not on the micro-batch an example lands in, not on its row or on the other rows' lengths. So the
random mask of a block is the same in M1 and in M2's random branch, and splitting an update into
micro-batches differently changes no draw.

- `mask`, block -1 (ruling R11): the sequence-level t ~ U(0, 1); p_mask = (1 - 1e-3)·t + 1e-3,
  the NLD diffusion term's per-sequence masking probability (design §5.2).
- `mask`, block b: 32 uniforms; slot k is masked iff u_k < p_mask and `loss_ok` (so never
  position 0, never after the first EOS).
- `branch`, block b (M2 only): the block is in the random branch iff u < rho, else in the PARD
  branch.
- `frontier`, block b: f uniform in {1, ..., 31}. The PARD state masks slots f..31 within the
  loss mask (slots after the first EOS are already the mask id on the canvas).

The frontier is drawn in both arms (it is a keyed draw, so drawing it changes nothing else); in M1
`is_pard` is all False, so it is never used.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from dllm_planners.training.layout import Batch

STREAMS = ("mask", "branch", "frontier")
ARMS = ("m1", "m2")
P_EPS = 1e-3  # p = (1 - eps)·t + eps (Global Constraints, M1)


def block_generator(
    seed: int, epoch: int, example_id: str, block: int, stream: str
) -> torch.Generator:
    """A CPU generator keyed by (seed, epoch, example id, block, stream). Block -1 is the
    sequence-level draw (ruling R11)."""
    if stream not in STREAMS:
        raise ValueError(f"stream must be one of {STREAMS}, got {stream!r}")
    key = f"{int(seed)}|{int(epoch)}|{example_id}|{int(block)}|{stream}".encode()
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)
    return torch.Generator().manual_seed(value)


@dataclass(frozen=True)
class Draws:
    random_mask: torch.Tensor  # [B, nb, 32] bool: M1 / random-branch masked slots (in loss_ok)
    p_mask: torch.Tensor  # [B] float32: per-sequence masking probability
    is_pard: torch.Tensor  # [B, nb] bool: block in M2's PARD branch (all False in M1)
    frontier: torch.Tensor  # [B, nb] long: PARD frontier f in {1..31}
    pard_mask: torch.Tensor  # [B, nb, 32] bool: slots >= f within loss_ok, PARD blocks only


def draw(batch: Batch, *, arm: str, seed: int, epoch: int, rho: float = 0.5) -> Draws:
    """The draws of every row and block of `batch` for `arm` ("m1" or "m2")."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    n, nb, blk = batch.target.shape
    u_mask = torch.empty(n, nb, blk)
    p_mask = torch.empty(n)
    is_pard = torch.zeros(n, nb, dtype=torch.bool)
    frontier = torch.empty(n, nb, dtype=torch.long)
    for i, eid in enumerate(batch.example_ids):
        t = torch.rand((), generator=block_generator(seed, epoch, eid, -1, "mask"))
        p_mask[i] = (1.0 - P_EPS) * t + P_EPS
        for b in range(nb):
            u_mask[i, b] = torch.rand(blk, generator=block_generator(seed, epoch, eid, b, "mask"))
            u_branch = torch.rand((), generator=block_generator(seed, epoch, eid, b, "branch"))
            if arm == "m2":
                is_pard[i, b] = bool(u_branch >= rho)
            frontier[i, b] = torch.randint(
                1, blk, (), generator=block_generator(seed, epoch, eid, b, "frontier")
            )
    random_mask = (u_mask < p_mask.view(n, 1, 1)) & batch.loss_ok
    pos = torch.arange(blk)
    pard_mask = (pos >= frontier[..., None]) & batch.loss_ok & is_pard[..., None]
    return Draws(
        random_mask=random_mask,
        p_mask=p_mask.float(),
        is_pard=is_pard,
        frontier=frontier,
        pard_mask=pard_mask,
    )


def block_mask(draws: Draws, b: int) -> torch.Tensor:
    """`[B, 32]` bool: the slots masked in the student input of block `b` (PARD suffix for PARD
    blocks, the random mask otherwise)."""
    return torch.where(draws.is_pard[:, b, None], draws.pard_mask[:, b], draws.random_mask[:, b])


def student_input(batch: Batch, draws: Draws, b: int) -> torch.Tensor:
    """`[B, 32]` long: the student's input for block `b` (Task 6's `block_input`): the canvas with
    the branch's masked slots set to the mask id."""
    return batch.canvas[:, b].masked_fill(block_mask(draws, b), batch.mask_id)


@dataclass(frozen=True)
class UpdateCounts:
    n_masked_rand: int  # m_r: masked slots of random-branch blocks (all blocks in M1)
    n_rand_blocks: int  # n_r: random-branch (row, block)s with at least one masked slot
    n_pard_blocks: int  # n_p: PARD (row, block)s with a non-empty active set


def count_update(batches: Sequence[Batch], draws_list: Sequence[Draws]) -> UpdateCounts:
    """The update's counts, before any forward. A PARD active set A = f..j* is non-empty iff the
    frontier f is a supervised slot: then f itself is in A, whatever the student predicts."""
    if len(batches) != len(draws_list):
        raise ValueError("one Draws per Batch")
    m_r = n_r = n_p = 0
    for batch, d in zip(batches, draws_list, strict=True):
        rand = d.random_mask & ~d.is_pard[..., None]
        m_r += int(rand.sum())
        n_r += int(rand.any(dim=-1).sum())
        f_ok = batch.loss_ok.gather(2, d.frontier[..., None]).squeeze(-1)
        n_p += int((d.is_pard & f_ok).sum())
    return UpdateCounts(n_masked_rand=m_r, n_rand_blocks=n_r, n_pard_blocks=n_p)
