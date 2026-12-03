"""Task 5: the inference-faithful training canvas, the keyed draws and the update-level M1/M2
losses (design §5.1-5.3, vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-
design.md). Pure tensor code: no model."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from dllm_planners.training.filter import TrainExample
from dllm_planners.training.layout import pack_batch
from dllm_planners.training.losses import (
    active_set,
    block_contribution,
    block_terms,
    ce_on_union,
    lk_hybrid,
)
from dllm_planners.training.masks import (
    block_generator,
    count_update,
    draw,
    student_input,
)

EOS, MASK, PAD = 11, 100, 0
V = 128  # > MASK so the mask id is a real vocabulary entry, as in NLD


def ex(i: int | str, prompt: list[int], body: list[int]) -> TrainExample:
    """A kept example: `body` followed by its single EOS."""
    return TrainExample(
        id=str(i), split="train", source="math", prompt_ids=prompt, target_ids=[*body, EOS]
    )


def body(n: int, start: int = 20) -> list[int]:
    """`n` ordinary tokens (never EOS or the mask id)."""
    return [start + (j % 60) for j in range(n)]


# --- canvas -------------------------------------------------------------------------------------


def test_canvas_masks_every_slot_after_first_eos():
    # row 0: 39 tokens + EOS -> EOS at target index 39 = block 1, slot 7
    # row 1: 4 tokens + EOS -> EOS at block 0 slot 4; block 1 lies wholly after it (ruling R12)
    batch = pack_batch([ex("a", [1, 2, 3], body(39)), ex("b", [5, 6], body(4))], pad_id=PAD)
    assert batch.example_ids == ["a", "b"]
    assert batch.prompt_len == 3 and batch.n_blocks == 2
    assert batch.input_ids.shape == (2, 3 + 64)
    # left-padded prompt, then the EOS-padded target (pass A sees the saved target)
    assert batch.input_ids[1, :3].tolist() == [PAD, 5, 6]
    assert batch.keep[1].tolist() == [False] + [True] * 66
    assert batch.position_ids[1, :4].tolist() == [0, 0, 1, 2]
    assert batch.position_ids[0, :4].tolist() == [0, 1, 2, 3]
    assert batch.input_ids[0, 3:].tolist() == batch.target[0].flatten().tolist()

    # the stored target keeps its EOS padding
    assert batch.target[0, 1, 7].item() == EOS
    assert batch.target[0, 1, 8:].tolist() == [EOS] * 24
    assert batch.target[1, 1].tolist() == [EOS] * 32
    # the student canvas has the mask id on every slot after the first EOS
    assert batch.canvas[0, 1, 7].item() == EOS
    assert batch.canvas[0, 1, 8:].tolist() == [MASK] * 24
    assert batch.canvas[0, 0].tolist() == batch.target[0, 0].tolist()
    assert batch.canvas[1, 0, :5].tolist() == [*body(4), EOS]
    assert batch.canvas[1, 0, 5:].tolist() == [MASK] * 27
    # R12: a block wholly after the first EOS is all mask, position 0 included
    assert batch.canvas[1, 1].tolist() == [MASK] * 32

    # loss mask: never position 0, True up to and including the first EOS, False after it
    assert batch.loss_ok[0, 0].tolist() == [False] + [True] * 31
    assert batch.loss_ok[0, 1].tolist() == [False] + [True] * 7 + [False] * 24
    assert batch.loss_ok[1, 0].tolist() == [False] + [True] * 4 + [False] * 27
    assert not batch.loss_ok[1, 1].any()
    # blocks Task 7 must forward: any row with a supervised slot
    assert batch.loss_ok.any(dim=(0, 2)).tolist() == [True, True]


def test_first_eos_at_position_zero_is_not_supervised():
    batch = pack_batch([ex("a", [1, 2], body(32))], pad_id=PAD)  # EOS at block 1, slot 0
    assert batch.n_blocks == 2
    assert batch.canvas[0, 1, 0].item() == EOS  # position 0 stays visible (the seed)
    assert batch.canvas[0, 1, 1:].tolist() == [MASK] * 31
    assert not batch.loss_ok[0, 1].any()
    assert batch.loss_ok[0, 0].sum().item() == 31


def test_pack_batch_refuses_mask_id_or_missing_eos():
    with pytest.raises(ValueError, match="mask id"):
        pack_batch([ex("a", [1], [20, MASK, 21])], pad_id=PAD)
    bad = TrainExample(id="b", split="train", source="math", prompt_ids=[1], target_ids=[20, 21])
    with pytest.raises(ValueError, match="EOS"):
        pack_batch([bad], pad_id=PAD)
    early = TrainExample(
        id="c", split="train", source="math", prompt_ids=[1], target_ids=[20, EOS, 21, EOS]
    )
    with pytest.raises(ValueError, match="EOS"):
        pack_batch([early], pad_id=PAD)


# --- draws --------------------------------------------------------------------------------------


def many(n: int, seed: int = 0) -> list[TrainExample]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        tl = int(torch.randint(1, 95, (1,), generator=g))
        pl = int(torch.randint(1, 6, (1,), generator=g))
        toks = torch.randint(12, V, (tl,), generator=g).tolist()
        toks = [t if t != MASK else 99 for t in toks]
        out.append(ex(f"ex{i}", list(range(1, pl + 1)), toks))
    return out


def test_block_generator_is_keyed():
    a = torch.rand(4, generator=block_generator(0, 1, "x", 2, "mask"))
    assert torch.equal(a, torch.rand(4, generator=block_generator(0, 1, "x", 2, "mask")))
    for other in [
        (1, 1, "x", 2, "mask"),
        (0, 2, "x", 2, "mask"),
        (0, 1, "y", 2, "mask"),
        (0, 1, "x", 3, "mask"),
        (0, 1, "x", 2, "branch"),
    ]:
        assert not torch.equal(a, torch.rand(4, generator=block_generator(*other)))
    with pytest.raises(ValueError):
        block_generator(0, 1, "x", 2, "noise")


def test_random_masks_identical_across_arms():
    exs = many(12)
    batch = pack_batch(exs, pad_id=PAD)
    d1 = draw(batch, arm="m1", seed=0, epoch=1)
    d2 = draw(batch, arm="m2", seed=0, epoch=1)
    assert torch.equal(d1.random_mask, d2.random_mask)
    assert torch.equal(d1.p_mask, d2.p_mask)
    assert not d1.is_pard.any()
    assert d2.is_pard.any() and (~d2.is_pard).any()
    # masks only inside the loss mask, so never at position 0 nor after the first EOS
    assert not (d1.random_mask & ~batch.loss_ok).any()
    assert d1.random_mask.any()
    assert ((d1.p_mask >= 1e-3) & (d1.p_mask <= 1.0)).all()
    # keyed by example: the same example in another micro-batch gets the same draws
    solo = pack_batch([exs[3]], pad_id=PAD)
    ds = draw(solo, arm="m2", seed=0, epoch=1)
    nb = solo.n_blocks
    assert torch.equal(ds.random_mask[0], d2.random_mask[3, :nb])
    assert torch.equal(ds.is_pard[0], d2.is_pard[3, :nb])
    assert torch.equal(ds.frontier[0], d2.frontier[3, :nb])
    assert ds.p_mask[0] == d2.p_mask[3]
    # another epoch draws again
    assert not torch.equal(draw(batch, arm="m1", seed=0, epoch=2).random_mask, d1.random_mask)


def test_pard_mask_is_suffix_from_frontier_within_loss_ok():
    batch = pack_batch(many(16, seed=3), pad_id=PAD)
    d = draw(batch, arm="m2", seed=0, epoch=0)
    assert ((d.frontier >= 1) & (d.frontier <= 31)).all()
    pos = torch.arange(32)
    expect = (pos >= d.frontier[..., None]) & batch.loss_ok & d.is_pard[..., None]
    assert torch.equal(d.pard_mask, expect)
    # the student input: canvas with the branch's masked slots set to the mask id
    for b in range(batch.n_blocks):
        x = student_input(batch, d, b)
        m = torch.where(d.is_pard[:, b, None], d.pard_mask[:, b], d.random_mask[:, b])
        assert torch.equal(x[m], torch.full_like(x[m], MASK))
        assert torch.equal(x[~m], batch.canvas[:, b][~m])
    # M1 never has PARD blocks, whatever the frontier draw
    d1 = draw(batch, arm="m1", seed=0, epoch=0)
    assert not d1.pard_mask.any()


def test_count_update_before_any_forward():
    batch = pack_batch(many(10, seed=5), pad_id=PAD)
    d = draw(batch, arm="m2", seed=0, epoch=0)
    c = count_update([batch], [d])
    rand = d.random_mask & ~d.is_pard[..., None]
    assert c.n_masked_rand == int(rand.sum())
    assert c.n_rand_blocks == int(rand.any(-1).sum())
    f_ok = batch.loss_ok.gather(2, d.frontier[..., None]).squeeze(-1)
    assert c.n_pard_blocks == int((d.is_pard & f_ok).sum())
    c1 = count_update([batch], [draw(batch, arm="m1", seed=0, epoch=0)])
    assert c1.n_pard_blocks == 0


# --- losses -------------------------------------------------------------------------------------


def one_row_pard(f: int):
    """A single-row batch whose block 0 is forced into the PARD branch with frontier `f`."""
    batch = pack_batch([ex("a", [1, 2], body(40))], pad_id=PAD)
    d = draw(batch, arm="m2", seed=0, epoch=0)
    is_pard = torch.zeros_like(d.is_pard)
    is_pard[0, 0] = True
    frontier = torch.full_like(d.frontier, f)
    pos = torch.arange(32)
    pard_mask = (pos >= frontier[..., None]) & batch.loss_ok & is_pard[..., None]
    d = replace(d, is_pard=is_pard, frontier=frontier, pard_mask=pard_mask)
    return batch, d


def peaked(targets: torch.Tensor, wrong: set[int] = frozenset(), scale: float = 6.0):
    """[1, 32, V] logits whose argmax is the target, except at slots in `wrong`."""
    g = torch.Generator().manual_seed(7)
    z = torch.randn(1, 32, V, generator=g)
    for k in range(32):
        tok = int(targets[k]) if k not in wrong else (int(targets[k]) + 1) % V
        z[0, k, tok] += scale
    return z


def test_first_error_and_active_set():
    batch, d = one_row_pard(f=5)
    tgt = batch.target[0, 0]
    # argmax right at 5, 6, 7, wrong at 8 (and at 12): A = {5..8}
    student = peaked(tgt, wrong={8, 12})
    a = active_set(student, batch, d, 0)
    assert a[0].nonzero().flatten().tolist() == [5, 6, 7, 8]
    # an error before the frontier is visible context, never part of A
    a = active_set(peaked(tgt, wrong={2, 30}), batch, d, 0)
    assert a[0].nonzero().flatten().tolist() == list(range(5, 31))
    # no error: A runs to the last supervised slot
    a = active_set(peaked(tgt), batch, d, 0)
    assert a[0].nonzero().flatten().tolist() == list(range(5, 32))
    # the block terms report the active set and match the per-position formula
    teacher = peaked(tgt, scale=4.0)
    student = peaked(tgt, wrong={8})
    terms = block_terms(student, teacher, batch, d, 0)
    assert terms.pard_active.tolist() == [True]
    assert terms.n_active.tolist() == [4]
    lk = lk_hybrid(teacher[0, 5:9], student[0, 5:9])
    ce, inu = ce_on_union(teacher[0, 5:9], student[0, 5:9], tgt[5:9])
    expect = lk.mean() + ce.sum() / inu.sum()
    assert torch.allclose(terms.pard_loss[0], expect, atol=1e-6)
    assert terms.rand_ce_sum.tolist() == [0.0]
    # a frontier past the first EOS: A is empty and the block adds nothing
    batch2 = pack_batch([ex("a", [1, 2], body(5))], pad_id=PAD)  # EOS at slot 5
    d2 = draw(batch2, arm="m2", seed=0, epoch=0)
    d2 = replace(
        d2,
        is_pard=torch.ones_like(d2.is_pard),
        frontier=torch.full_like(d2.frontier, 9),
        pard_mask=torch.zeros_like(d2.pard_mask),
    )
    t2 = block_terms(peaked(batch2.target[0, 0]), teacher, batch2, d2, 0)
    assert t2.pard_active.tolist() == [False] and t2.pard_loss.tolist() == [0.0]
    assert count_update([batch2], [d2]).n_pard_blocks == 0


def test_ce_uses_saved_targets_and_zero_when_none_in_union():
    torch.manual_seed(0)
    teacher = torch.randn(3, V)
    student = torch.randn(3, V)
    # the saved target is the teacher's second choice, never its argmax
    saved = teacher.argsort(-1, descending=True)[:, 1].clone()
    ce, inu = ce_on_union(teacher, student, saved, k=5)
    assert inu.all()
    for r in range(3):
        u = set(teacher[r].topk(5).indices.tolist()) | set(student[r].topk(5).indices.tolist())
        idx = torch.tensor(sorted(u))
        want = -torch.log_softmax(student[r, idx], -1)[idx.tolist().index(int(saved[r]))]
        assert torch.allclose(ce[r], want, atol=1e-6)
    # a saved target outside the union: CE 0 and in_union False
    out = torch.tensor(
        [
            min(
                set(range(V))
                - set(teacher[r].topk(5).indices.tolist())
                - set(student[r].topk(5).indices.tolist())
            )
            for r in range(3)
        ]
    )
    ce, inu = ce_on_union(teacher, student, out, k=5)
    assert not inu.any() and ce.abs().sum() == 0
    # Block level. With k = 1 the union is {teacher argmax, student argmax}. The teacher's
    # argmax is token 50, never a saved token of this row at 29..31 (49, 20, 21).
    batch, d = one_row_pard(f=29)
    tgt = batch.target[0, 0]
    k = 1
    teach = torch.zeros(1, 32, V)
    teach[0, :, 50] = 10.0
    stud2 = peaked(tgt, scale=50.0)
    for j in range(29, 32):
        stud2[0, j] = 0.0
        stud2[0, j, int(tgt[j])] = 1.0
    # the student is right at 29..31: A = {29, 30, 31}, every saved token in the union
    terms = block_terms(stud2, teach, batch, d, 0, k=k)
    assert terms.n_active.tolist() == [3]
    assert terms.pard_active.tolist() == [True]
    lk = lk_hybrid(teach[0, 29:], stud2[0, 29:], k=k)
    ce, inu = ce_on_union(teach[0, 29:], stud2[0, 29:], tgt[29:], k=k)
    assert torch.allclose(terms.pard_loss[0], lk.mean() + ce.sum() / inu.sum(), atol=1e-6)
    # now the student is wrong at 29 (A = {29}) and the saved token is outside the union:
    # the CE term is 0 and the LK term is kept
    stud3 = stud2.clone()
    stud3[0, 29] = 0.0
    stud3[0, 29, 60] = 1.0
    terms = block_terms(stud3, teach, batch, d, 0, k=k)
    assert terms.n_active.tolist() == [1]
    lk = lk_hybrid(teach[0, 29:30], stud3[0, 29:30], k=k)
    assert lk.item() > 0
    assert torch.allclose(terms.pard_loss[0], lk.mean(), atol=1e-6)
    assert math.isfinite(terms.pard_loss[0].item())


def test_lk_hybrid_zero_when_equal_and_positive_otherwise():
    torch.manual_seed(1)
    z = torch.randn(4, V)
    assert torch.allclose(lk_hybrid(z, z.clone()), torch.zeros(4), atol=1e-6)
    s = torch.randn(4, V)
    lk = lk_hybrid(z, s)
    assert (lk > 0).all()
    # no truncation (k >= V): KL(p || q) and TV at temperature 3, lambda = exp(-eta * alpha)
    p = torch.softmax(z / 3.0, -1)
    q = torch.softmax(s / 3.0, -1)
    kl = (p * (p.log() - q.log())).sum(-1)
    alpha = torch.minimum(p, q).sum(-1)
    lam = torch.exp(-0.5 * alpha)
    want = lam * kl + (1 - lam) * (1 - alpha)
    assert torch.allclose(lk_hybrid(z, s, k=V), want, atol=1e-6)
    # half precision in, fp32 out; the teacher never carries gradient
    t = z.clone().requires_grad_(True)
    st = s.to(torch.bfloat16).requires_grad_(True)
    out = lk_hybrid(t, st)
    assert out.dtype == torch.float32
    out.sum().backward()
    assert t.grad is None and st.grad is not None


# --- update-level reduction ---------------------------------------------------------------------


def update_grads(exs, sizes, arm, leaves_s, leaves_t, k=8):
    """Gradient of the summed block contributions of one update, split into micro-batches of
    `sizes`. `leaves_s[id]` is the leaf `[nb_i, 32, V]` student logits of one example."""
    for leaf in leaves_s.values():
        leaf.grad = None
    parts, start = [], 0
    for n in sizes:
        parts.append(exs[start : start + n])
        start += n
    batches = [pack_batch(p, pad_id=PAD) for p in parts]
    draws = [draw(b, arm=arm, seed=0, epoch=0) for b in batches]
    counts = count_update(batches, draws)
    total = torch.zeros(())
    for batch, d in zip(batches, draws, strict=True):
        for b in range(batch.n_blocks):
            if not batch.loss_ok[:, b].any():
                continue
            rows_s, rows_t = [], []
            for eid in batch.example_ids:
                leaf = leaves_s[eid]
                if b < leaf.shape[0]:
                    rows_s.append(leaf[b])
                    rows_t.append(leaves_t[eid][b])
                else:  # a block past this row's own blocks: no loss_ok slot, constant logits
                    rows_s.append(torch.zeros(32, V))
                    rows_t.append(torch.zeros(32, V))
            terms = block_terms(torch.stack(rows_s), torch.stack(rows_t), batch, d, b, k=k)
            c = block_contribution(terms, counts, arm)
            c.backward()
            total = total + c.detach()
    return total, {eid: leaf.grad.clone() for eid, leaf in leaves_s.items()}


@pytest.mark.parametrize("arm", ["m1", "m2"])
def test_update_gradient_is_partition_invariant(arm):
    exs = many(32, seed=11)
    g = torch.Generator().manual_seed(2)
    leaves_s, leaves_t = {}, {}
    for e in exs:
        nb = -(-len(e.target_ids) // 32)
        tgt = torch.tensor(e.target_ids + [EOS] * (nb * 32 - len(e.target_ids))).view(nb, 32)
        z = torch.randn(nb, 32, V, generator=g)
        # mostly right, so PARD active sets run past the frontier
        z.scatter_add_(2, tgt[..., None], torch.full((nb, 32, 1), 4.0))
        leaves_s[e.id] = z.requires_grad_(True)
        leaves_t[e.id] = torch.randn(nb, 32, V, generator=g) + 3.0 * torch.nn.functional.one_hot(
            tgt, V
        )
    ref_loss, ref = update_grads(exs, [32], arm, leaves_s, leaves_t)
    assert ref_loss.item() > 0
    assert any(gr.abs().sum() > 0 for gr in ref.values())
    for sizes in ([8, 8, 8, 8], [4] * 8, [5, 3, 9, 15]):
        loss, grads = update_grads(exs, sizes, arm, leaves_s, leaves_t)
        assert torch.allclose(loss, ref_loss, atol=1e-6)
        for eid in ref:
            assert torch.allclose(grads[eid], ref[eid], atol=1e-6), (sizes, eid)


def test_block_contribution_sums_to_the_design_equation():
    exs = many(6, seed=21)
    batch = pack_batch(exs, pad_id=PAD)
    d = draw(batch, arm="m2", seed=0, epoch=0)
    c = count_update([batch], [d])
    torch.manual_seed(4)
    rand_sum, pard_sum, total = 0.0, 0.0, 0.0
    for b in range(batch.n_blocks):
        s = torch.randn(len(exs), 32, V)
        t = torch.randn(len(exs), 32, V)
        terms = block_terms(s, t, batch, d, b, k=8)
        rand_sum += float(terms.rand_ce_sum.sum())
        pard_sum += float(terms.pard_loss.sum())
        total += float(block_contribution(terms, c, "m2"))
    n_r, n_p, m_r = c.n_rand_blocks, c.n_pard_blocks, c.n_masked_rand
    l_rand = rand_sum / m_r
    l_pard = pard_sum / n_p
    assert math.isclose(total, (n_r * l_rand + n_p * l_pard) / (n_r + n_p), rel_tol=1e-5)


def test_m2_all_empty_is_zero_not_nan():
    batch = pack_batch([ex("a", [1], body(3)), ex("b", [2, 3], body(40))], pad_id=PAD)
    d = draw(batch, arm="m2", seed=0, epoch=0)
    # every block in the PARD branch with a frontier past every supervised slot -> A empty
    d = replace(
        d,
        random_mask=torch.zeros_like(d.random_mask),
        is_pard=torch.ones_like(d.is_pard),
        frontier=torch.full_like(d.frontier, 31),
        pard_mask=torch.zeros_like(d.pard_mask),
    )
    # row "b" has slot 31 supervised in block 0: put it in the random branch with no mask
    d.is_pard[1, 0] = False
    d = replace(
        d,
        pard_mask=(torch.arange(32) >= d.frontier[..., None])
        & batch.loss_ok
        & d.is_pard[..., None],
    )
    c = count_update([batch], [d])
    assert (c.n_masked_rand, c.n_rand_blocks, c.n_pard_blocks) == (0, 0, 0)
    for arm in ("m1", "m2"):
        for b in range(batch.n_blocks):
            s = torch.randn(2, 32, V, requires_grad=True)
            terms = block_terms(s, torch.randn(2, 32, V), batch, d, b)
            out = block_contribution(terms, c, arm)
            assert out.item() == 0.0
            out.backward()
            assert torch.isfinite(s.grad).all() and s.grad.abs().sum() == 0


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
