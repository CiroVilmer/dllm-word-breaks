"""Per-block loss terms that sum over an optimizer update to exactly L_M1 or L_M2 (design §5).

The reduction is defined over one optimizer update (the 32 sequences), never per micro-batch or
per block. `count_update` (masks.py) gives the update's counts before any forward; each block's
`block_contribution` is then backpropagated on its own, and the sum of all contributions is

    M1:  L_M1 = sum CE/p_mask / m_r
    M2:  L_M2 = (n_r · L_rand + n_p · L_PARD) / (n_r + n_p),   0 if n_r + n_p = 0
         L_rand = sum CE/p_mask / m_r over the random-branch blocks
         L_PARD = mean over the n_p PARD blocks with a non-empty active set of
                  [mean_A LK-hybrid + sum_A CE / #(A with the saved token in the union)]

so the gradient does not depend on how the update is split into micro-batches.

Teacher index (contract with Task 6). `TeacherOut.ar_logits[:, t]` is the AR logit at absolute
position P + t - 1, the one that predicts target slot t. `block_terms` takes
`teacher_logits = ar_logits[:, 32·b : 32·b + 32]`, so `teacher_logits[:, k]` is the AR logit at
absolute position P + 32·b + k - 1 and predicts the same slot k as `student_logits[:, k]`.

The PARD-branch loss is NVIDIA's self-speculation LoRA loss, unchanged except that CE and the
first error j* use the saved target (the AR mode's greedy output at generation time) instead of
the verifier's recomputed argmax (design §5.3, item 4) [sourced: 2607.05722 §3.3, Eq. 6-9,
literature/pdfs/2607.05722-nemotron-labs-diffusion.pdf p. 6-7]:

- p_j = softmax(z^AR_j / tau), q_j = softmax(z^student_j / tau), tau = 3, p_j stop-gradient;
- U_j = top-K(p_j) ∪ top-K(q_j), K = 200; p~, q~ = p, q zeroed outside U_j and renormalized;
- alpha_j = sum_U min(p~, q~); lambda_j = exp(-eta · sg[alpha_j]), eta = 0.5;
- LK_j = lambda_j · KL(p~ || q~) + (1 - lambda_j) · 1/2 sum_U |p~ - q~|      (Eq. 6)
- l_j = -log q^(U)_j(y_j) at tau = 1 if y_j in U_j, else 0                     (Eq. 7)
- L_LK = mean_A LK_j; L_CE = sum_A l_j / sum_A 1{y_j in U_j}                   (Eq. 8)
- L = L_LK + L_CE (lambda_KL = lambda_CE = 1)                                   (Eq. 9)

The paper's active set {1..j*} starts at the first draft slot; here it starts at the PARD
frontier f, the first masked slot (design §5.3, item 3). All reductions are in fp32.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from dllm_planners.training.layout import Batch
from dllm_planners.training.masks import ARMS, Draws, UpdateCounts


def _union(teacher: torch.Tensor, student: torch.Tensor, k: int) -> torch.Tensor:
    """`[..., V]` bool: the union of the teacher's and the student's top-k ids (no gradient; the
    top-k of a softmax at any temperature is the top-k of the logits)."""
    v = teacher.shape[-1]
    k = min(int(k), v)
    u = torch.zeros(teacher.shape, dtype=torch.bool, device=teacher.device)
    u.scatter_(-1, teacher.detach().topk(k, dim=-1).indices, True)
    u.scatter_(-1, student.detach().topk(k, dim=-1).indices, True)
    return u


def lk_hybrid(
    teacher: torch.Tensor,
    student: torch.Tensor,
    *,
    k: int = 200,
    temp: float = 3.0,
    eta: float = 0.5,
) -> torch.Tensor:
    """Per-position LK-hybrid loss `[...]` (fp32) between teacher and student logits `[..., V]`
    [sourced: 2607.05722 §3.3, Eq. 6]. The teacher is detached (stop-gradient)."""
    t = teacher.detach().float()
    s = student.float()
    u = _union(t, s, k)
    lp = torch.log_softmax((t / temp).masked_fill(~u, float("-inf")), dim=-1)
    lq = torch.log_softmax((s / temp).masked_fill(~u, float("-inf")), dim=-1)
    # zero the -inf entries outside U before any arithmetic, so no inf - inf reaches autograd
    lp = lp.masked_fill(~u, 0.0)
    lq = lq.masked_fill(~u, 0.0)
    p = lp.exp().masked_fill(~u, 0.0)
    q = lq.exp().masked_fill(~u, 0.0)
    kl = (p * (lp - lq)).sum(dim=-1)
    tv = 0.5 * (p - q).abs().sum(dim=-1)
    alpha = torch.minimum(p, q).sum(dim=-1)
    lam = torch.exp(-eta * alpha.detach())
    return lam * kl + (1.0 - lam) * tv


def ce_on_union(
    teacher: torch.Tensor, student: torch.Tensor, targets: torch.Tensor, *, k: int = 200
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position CE `[...]` (fp32, temperature 1) of the student restricted to the top-k union
    against the **saved** `targets`, and `in_union` `[...]` bool [sourced: 2607.05722 §3.3,
    Eq. 7]. CE is 0 where the target is outside the union."""
    s = student.float()
    u = _union(teacher, s, k)
    tgt = targets.to(s.device).long()[..., None]
    in_union = u.gather(-1, tgt).squeeze(-1)
    lq = torch.log_softmax(s.masked_fill(~u, float("-inf")), dim=-1).masked_fill(~u, 0.0)
    ce = -lq.gather(-1, tgt).squeeze(-1)
    return ce.masked_fill(~in_union, 0.0), in_union


def active_set(student_logits: torch.Tensor, batch: Batch, draws: Draws, b: int) -> torch.Tensor:
    """`[B, 32]` bool: the PARD active set A = {f, ..., j*} of block `b`, where j* is the first
    slot >= f whose student argmax differs from the saved target (the last supervised slot if
    none). Empty for random-branch rows and when f is not a supervised slot.

    Device contract: as `block_terms`; the result is on the logits' device."""
    dev = student_logits.device
    pm = draws.pard_mask[:, b].to(dev)
    wrong = student_logits.detach().argmax(dim=-1) != batch.target[:, b].to(dev)
    err = (pm & wrong).long()
    before_or_at_first = (err.cumsum(dim=-1) - err) == 0
    return pm & before_or_at_first


@dataclass(frozen=True)
class BlockTerms:
    rand_ce_sum: torch.Tensor  # [B] fp32: sum CE/p_mask over the random-branch masked slots
    pard_loss: torch.Tensor  # [B] fp32: mean_A LK + sum_A CE / #in-union (0 when A is empty)
    pard_active: torch.Tensor  # [B] bool: PARD block with a non-empty active set
    argmax_agree: torch.Tensor  # [B] long: supervised slots where the teacher argmax == saved
    n_active: torch.Tensor  # [B] long: |A| (the active-prefix length; 0 for random rows)


def block_terms(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    batch: Batch,
    draws: Draws,
    b: int,
    *,
    k: int = 200,
    temp: float = 3.0,
    eta: float = 0.5,
) -> BlockTerms:
    """The loss terms of block `b` of a micro-batch, in fp32.

    `student_logits [B, 32, V]`: pass B on `student_input(batch, draws, b)`.
    `teacher_logits [B, 32, V]`: `TeacherOut.ar_logits[:, 32·b : 32·b + 32]`;
    `teacher_logits[:, k]` is the AR logit at absolute position P + 32·b + k - 1 (it predicts
    slot k). The teacher is never differentiated.

    `argmax_agree` counts, over the block's `loss_ok` slots, where the recomputed teacher argmax
    equals the saved target (its denominator is `batch.loss_ok[:, b].sum(-1)`).

    Device contract: `Batch` and `Draws` may live on any device (`pack_batch` and `draw` build
    them on the CPU). Only their small `[B, 32]` / `[B]` slices of block `b` are moved to the
    logits' device; the `[B, 32, V]` logits never move, and every returned tensor is on their
    device. Student and teacher logits must share one device.

    Reduction: per-row sums scatter the per-slot values into a zero `[B, 32]` buffer
    (`masked_scatter`, in row-major order of the active slots) and reduce with `.sum(-1)`; the
    per-row reduction uses no atomic `index_add` [read from the code, not proven for every CUDA
    kernel upstream of it, e.g. the full-vocabulary softmax and top-k]. What a test shows:
    `test_block_terms_on_cuda_logits_match_cpu` (tests/gpu/test_ft_losses_gpu.py) checks that a
    repeated call on the same CUDA logits gives bit-identical terms (forward only; not the
    gradients, and not across devices or runs); not reviewed by a human."""
    n, blk = batch.target.shape[0], batch.target.shape[2]
    if student_logits.shape[:2] != (n, blk) or teacher_logits.shape != student_logits.shape:
        raise ValueError(
            f"logits must be [B={n}, {blk}, V] and equal in shape, got "
            f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    if teacher_logits.device != student_logits.device:
        raise ValueError(
            f"student logits on {student_logits.device}, teacher logits on "
            f"{teacher_logits.device}: they must share one device"
        )
    dev = student_logits.device
    s = student_logits.float()
    t = teacher_logits.detach().float()
    tgt = batch.target[:, b].to(dev)
    loss_ok = batch.loss_ok[:, b].to(dev)
    v = s.shape[-1]

    # random branch (all of M1): sum CE / p_mask over the masked slots
    rm = (draws.random_mask[:, b] & ~draws.is_pard[:, b, None]).to(dev)
    ce_full = F.cross_entropy(s.reshape(-1, v), tgt.reshape(-1), reduction="none").view(n, blk)
    rand_ce_sum = torch.where(rm, ce_full, torch.zeros_like(ce_full)).sum(dim=-1)
    rand_ce_sum = rand_ce_sum / draws.p_mask.to(dev)

    # PARD branch: LK-hybrid + CE on the active set, only on the active positions
    a = active_set(s, batch, draws, b)
    n_active = a.sum(dim=-1)
    lk = lk_hybrid(t[a], s[a], k=k, temp=temp, eta=eta)
    ce, in_union = ce_on_union(t[a], s[a], tgt[a], k=k)
    buf = torch.zeros(n, blk, dtype=torch.float32, device=dev)
    lk_sum = buf.masked_scatter(a, lk).sum(dim=-1)
    ce_sum = buf.masked_scatter(a, ce).sum(dim=-1)
    n_in = buf.masked_scatter(a, in_union.float()).sum(dim=-1)
    zeros = torch.zeros(n, dtype=torch.float32, device=dev)
    pard_loss = torch.where(n_active > 0, lk_sum / n_active.clamp(min=1), zeros)
    pard_loss = pard_loss + torch.where(n_in > 0, ce_sum / n_in.clamp(min=1), zeros)

    agree = (t.argmax(dim=-1) == tgt) & loss_ok
    return BlockTerms(
        rand_ce_sum=rand_ce_sum,
        pard_loss=pard_loss,
        pard_active=n_active > 0,
        argmax_agree=agree.sum(dim=-1),
        n_active=n_active,
    )


def block_contribution(terms: BlockTerms, counts: UpdateCounts, arm: str) -> torch.Tensor:
    """This block's share of the update loss (a 0-dim fp32 tensor). Summed over every block of
    every micro-batch of the update it is exactly L_M1 or L_M2; each term is 0 (still attached to
    the graph, never NaN) when its denominator is 0."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    rand = terms.rand_ce_sum.sum()
    m_r, n_r, n_p = counts.n_masked_rand, counts.n_rand_blocks, counts.n_pard_blocks
    if arm == "m1":
        return rand / m_r if m_r > 0 else rand * 0.0
    pard = terms.pard_loss.sum()
    denom = n_r + n_p
    if denom == 0:
        return (rand + pard) * 0.0
    rand_part = rand * (n_r / (denom * m_r)) if m_r > 0 else rand * 0.0
    return rand_part + pard / denom
