"""Training passes (Task 6) on a tiny random-weight Nemotron built from the REAL remote code of
the pinned revision (CPU, fp32, LoRA r = 4 with random B): the teacher pass (adapter off, causal,
cache of the whole sequence, AR logits indexed so that `ar_logits[:, t]` predicts target slot t)
and the student block forward (adapter on, bidirectional within the block, the teacher cache
cropped to the positions before the block).

The guard against a student that sees the answer through a side channel (design §5.1 "cuidado con
la caché", §6.1 X4, Review Focus 1): the student tests run with the model in `train()` mode, and
- changing the clean tokens of the evaluated block and of the later blocks (noisy input fixed)
  leaves the student logits unchanged, which equal a forward fed only the prefix;
- changing a prefix token moves them (a student that ignored the prefix passes the leak test);
- on the batched decoder's own noisy canvases (a left-padded row whose last block is partial),
  the training canvas rebuilds the decoder's block input and the student logits equal the
  decoder's denoise logits.

Skipped when the config and code files of the pinned revision are not in the local HF cache.
Random weights check the mechanics, not quality.
"""

from dataclasses import dataclass, replace

import pytest
import torch

from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.models.nemotron import BLOCK, MASK_ID, PAD_ID, STOP_ID, diffusion_mode
from dllm_planners.models.nemotron_attention import padded_attention
from dllm_planners.models.nemotron_batch import decode_batch_nemotron
from dllm_planners.models.nemotron_lora import lora_layers
from dllm_planners.training.layout import pack_batch
from dllm_planners.training.masks import draw, student_input
from dllm_planners.training.passes import (
    TeacherOut,
    assert_no_stock_checkpointing,
    cropped_cache,
    student_block,
    teacher_pass,
)
from tests.support.tiny_nemotron import VOCAB, tiny_base, with_lora

ATOL = 1e-5
RTOL = 1e-4


@dataclass
class Ex:
    id: str
    prompt_ids: list[int]
    target_ids: list[int]


def toks(n: int, seed: int) -> list[int]:
    """`n` random ids in [200, VOCAB): never the mask (100), the EOS (11) or the pad (0)."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(200, VOCAB, (n,), generator=gen).tolist()


@pytest.fixture(scope="module")
def lora():
    """(PEFT wrapper, bare model with the LoRA layers)."""
    return with_lora()


@pytest.fixture
def model(lora):
    """The bare LoRA model in train mode (the student tests' mode)."""
    bare = lora[1]
    bare.train()
    yield bare
    bare.eval()
    bare.zero_grad(set_to_none=True)


def three_block_batch():
    """Row 0: prompt 6 (left-padded by 4), target 45 tokens (blocks 0-1, partial last block).
    Row 1: prompt 10, target 70 tokens (blocks 0-2, partial last block). P = 10, nb = 3."""
    examples = [
        Ex("a", toks(6, 1), toks(44, 2) + [STOP_ID]),
        Ex("b", toks(10, 3), toks(69, 4) + [STOP_ID]),
    ]
    return pack_batch(examples, pad_id=PAD_ID)


def block_input_for(batch, b):
    """The arm's real student input (Task 5), plus slot 5 masked in every row so the block has
    masked slots whatever the draw."""
    d = draw(batch, arm="m2", seed=0, epoch=0)
    x = student_input(batch, d, b).clone()
    x[:, 5] = MASK_ID
    return x


def prefix_only_reference(m, batch, b, block_input):
    """A harness-style forward that receives only the prefix: a causal pass over the first
    P + 32·b columns (diffusion off, cache kept), then the denoise forward of the block against
    that cache, as `nemotron_batch._diffusion` runs it."""
    end = batch.prompt_len + BLOCK * b
    with padded_attention(m) as set_keep, torch.no_grad():
        set_keep(batch.keep[:, :end])
        with diffusion_mode(m, False):
            out = m(
                batch.input_ids[:, :end],
                position_ids=batch.position_ids[:, :end],
                use_cache=True,
                use_causal_mask=True,
            )
        cache = out.past_key_values
        set_keep(batch.keep[:, : end + BLOCK])
        with diffusion_mode(m, True):
            ref = m(
                block_input,
                past_key_values=cache,
                use_cache=False,
                position_ids=batch.position_ids[:, end : end + BLOCK],
            )
    return ref.logits


def test_student_logits_ignore_current_and_future_clean_tokens(model):  # X4
    batch = three_block_batch()
    b = 1
    x = block_input_for(batch, b)
    assert model.training
    teacher = teacher_pass(model, batch)
    with torch.no_grad():
        base = student_block(model, batch, teacher, b, x)
    assert base.shape == (2, BLOCK, VOCAB)

    # change every clean token from block b on (target columns >= P + 32·b), input fixed
    start = batch.prompt_len + BLOCK * b
    changed = batch.input_ids.clone()
    changed[:, start:] = torch.tensor(toks(changed.shape[1] - start, 9))
    batch2 = replace(batch, input_ids=changed)
    teacher2 = teacher_pass(model, batch2)
    # the teacher did see the change (the full cache differs from the block on)...
    k1 = teacher.cache.layers[0].keys
    k2 = teacher2.cache.layers[0].keys
    assert not torch.allclose(k1[:, :, start:], k2[:, :, start:])
    torch.testing.assert_close(k1[:, :, :start], k2[:, :, :start], atol=ATOL, rtol=RTOL)
    # ...the student did not
    with torch.no_grad():
        after = student_block(model, batch2, teacher2, b, x)
    torch.testing.assert_close(after, base, atol=ATOL, rtol=RTOL)

    # and it equals a forward that only ever received the prefix
    ref = prefix_only_reference(model, batch, b, x)
    torch.testing.assert_close(base, ref, atol=ATOL, rtol=RTOL)


def test_prefix_change_moves_student_logits_in_train_mode(model):
    batch = three_block_batch()
    b = 1
    x = block_input_for(batch, b)
    assert model.training
    with torch.no_grad():
        base = student_block(model, batch, teacher_pass(model, batch), b, x)

    # a prompt token of row 0 (its last real prompt token)
    ids = batch.input_ids.clone()
    col = batch.prompt_len - 1
    ids[0, col] = 201 if int(ids[0, col]) != 201 else 202
    moved = replace(batch, input_ids=ids)
    with torch.no_grad():
        got = student_block(model, moved, teacher_pass(model, moved), b, x)
    assert (got[0] - base[0]).abs().max() > 1e-3, "row 0 ignored a change of its prompt"
    torch.testing.assert_close(got[1], base[1], atol=ATOL, rtol=RTOL)  # rows are independent

    # a clean token of the previous block (block 0, slot 3) of row 1
    ids = batch.input_ids.clone()
    col = batch.prompt_len + 3
    ids[1, col] = 201 if int(ids[1, col]) != 201 else 202
    moved = replace(batch, input_ids=ids)
    with torch.no_grad():
        got = student_block(model, moved, teacher_pass(model, moved), b, x)
    assert (got[1] - base[1]).abs().max() > 1e-3, "row 1 ignored a change of block 0"
    torch.testing.assert_close(got[0], base[0], atol=ATOL, rtol=RTOL)


class DenoiseSpy:
    """Records every diffusion-mode forward of the model: the block fed, the cache length it was
    fed against, and its logits."""

    def __init__(self, m):
        self.m = m
        self.calls: list[tuple[torch.Tensor, int, torch.Tensor]] = []
        self.handle = m.register_forward_hook(self.hook, with_kwargs=True)

    def hook(self, module, args, kwargs, out):
        if not self.m.encoder.layers[0].self_attn.diffusion_lm:
            return
        block = args[0] if args else kwargs["input_ids"]
        n_ctx = int(kwargs["past_key_values"].get_seq_length())
        self.calls.append((block.detach().clone(), n_ctx, out.logits.detach().clone()))

    def close(self):
        self.handle.remove()


def test_student_matches_harness_partial_block_canvas(lora):
    """The batched decoder (PARD, left padding, LoRA active in its denoise forwards) decodes two
    prompts; the stop id is a token that row 0 (the left-padded one) first emits mid block 1, so
    its last block is partial. The training batch built from the decoded outputs rebuilds each
    denoise forward's block input from its canvas, and the student (train mode) gives the
    decoder's logits on every forward the decoder ran for that row before its stop."""
    bare = lora[1]
    bare.eval()
    prompts = [toks(5, 11), toks(9, 12)]
    planner = build_planner("threshold-prefix", tau=0.9)
    free = decode_batch_nemotron(
        bare, prompts, 2 * BLOCK, mode="diffusion", planner=planner, stop_ids=(VOCAB + 5,)
    )
    out0 = list(free.rows[0].output_ids[len(prompts[0]) :])
    out1 = list(free.rows[1].output_ids[len(prompts[1]) :])
    assert len(out0) == len(out1) == 2 * BLOCK
    stop = next(
        (
            t
            for k, t in enumerate(out0)
            if k > BLOCK and t not in out0[:k] and t not in out1 and t != MASK_ID
        ),
        None,
    )
    assert stop is not None, "no usable stop token in row 0's block 1 (change the prompts)"

    spy = DenoiseSpy(bare)
    try:
        run = decode_batch_nemotron(
            bare, prompts, 2 * BLOCK, mode="diffusion", planner=planner, stop_ids=(stop,)
        )
    finally:
        spy.close()
    tgt0 = list(run.rows[0].output_ids[len(prompts[0]) :])
    tgt1 = list(run.rows[1].output_ids[len(prompts[1]) :])
    assert tgt0[-1] == stop and BLOCK < len(tgt0) < 2 * BLOCK  # partial last block
    assert tgt1 == out1  # row 1 never stopped
    assert spy.calls

    # the training batch: row 1 gets an EOS after its 64 tokens (a third block, never compared)
    batch = pack_batch(
        [Ex("r0", prompts[0], tgt0), Ex("r1", prompts[1], tgt1 + [stop])],
        pad_id=PAD_ID,
        eos_id=stop,
    )
    width = batch.prompt_len
    assert width == len(prompts[1]) and not bool(batch.keep[0, 0])  # row 0 is left-padded

    bare.train()
    try:
        teacher = teacher_pass(bare, batch)
        compared = {0: 0, 1: 0}
        partial_seen = False
        for block, n_ctx, logits in spy.calls:
            b, rem = divmod(n_ctx - width, BLOCK)
            assert rem == 0
            with torch.no_grad():
                got = student_block(bare, batch, teacher, b, block)
            for r in (0, 1):
                if stop in block[r].tolist():
                    continue  # the row's stop is revealed: done, its logits are never read
                masked = block[r] == MASK_ID
                # the training canvas plus the arm's masks rebuilds the decoder's block input,
                # so no EOS padding (and no clean token the decoder had not revealed) leaks
                rebuilt = batch.canvas[r, b].masked_fill(masked, MASK_ID)
                assert torch.equal(rebuilt, block[r])
                torch.testing.assert_close(got[r], logits[r], atol=ATOL, rtol=RTOL)
                compared[r] += 1
                partial_seen |= r == 0 and b == 1
        assert compared[0] > 0 and compared[1] > 0 and partial_seen
    finally:
        bare.eval()


def test_teacher_index_alignment(lora):
    """`ar_logits[:, t]` is the AR logit at absolute position P + t - 1 (it predicts target slot
    t): the last logit of a causal forward over the row's own prompt + target[:t], unpadded."""
    bare = lora[1]
    bare.eval()
    batch = three_block_batch()
    teacher = teacher_pass(bare, batch)
    t_len = BLOCK * batch.n_blocks
    assert teacher.ar_logits.shape == (2, t_len, VOCAB)
    for r in (0, 1):
        real = batch.input_ids[r][batch.keep[r]]
        n_prompt = int(batch.keep[r, : batch.prompt_len].sum())
        for t in (0, 1, BLOCK - 1, BLOCK, BLOCK + 7, t_len - 1):
            with torch.no_grad(), diffusion_mode(bare, False):
                ref = bare(real[: n_prompt + t].unsqueeze(0), use_causal_mask=True).logits[0, -1]
            torch.testing.assert_close(teacher.ar_logits[r, t], ref, atol=ATOL, rtol=RTOL)


class LoraCalls:
    def __init__(self, m):
        self.n = 0
        self.handles = [
            mod.register_forward_pre_hook(self.pre)
            for layer in lora_layers(m)
            for mod in layer.lora_A.values()
        ]

    def pre(self, *_):
        self.n += 1

    def close(self):
        for h in self.handles:
            h.remove()


def test_teacher_pass_ignores_lora_and_fills_cache(model):
    batch = three_block_batch()
    total = batch.prompt_len + BLOCK * batch.n_blocks
    modes: list[bool] = []
    hook = model.encoder.layers[0].register_forward_pre_hook(
        lambda mod, _: modes.append(mod.training)
    )
    spy = LoraCalls(model)
    flags = [layer.self_attn.diffusion_lm for layer in model.encoder.layers]
    try:
        teacher = teacher_pass(model, batch)
    finally:
        spy.close()
        hook.remove()
    assert isinstance(teacher, TeacherOut)
    assert spy.n == 0, "the adapter ran in the teacher pass"
    assert modes and not any(modes), "the teacher pass did not run in eval mode"
    assert model.training  # train mode restored
    assert [layer.self_attn.diffusion_lm for layer in model.encoder.layers] == flags
    assert teacher.cache.get_seq_length() == total
    assert not teacher.ar_logits.requires_grad
    assert all(not layer.keys.requires_grad for layer in teacher.cache.layers)
    # the base model (same seed-0 weights, no LoRA) gives the same AR logits
    base = tiny_base()
    torch.testing.assert_close(
        teacher.ar_logits, teacher_pass(base, batch).ar_logits, atol=ATOL, rtol=RTOL
    )
    # while the student does run the adapter
    spy = LoraCalls(model)
    try:
        with torch.no_grad():
            student_block(model, batch, teacher, 0, block_input_for(batch, 0))
    finally:
        spy.close()
    assert spy.n > 0


def test_cropped_cache_does_not_mutate_its_input(model):
    batch = three_block_batch()
    teacher = teacher_pass(model, batch)
    total = teacher.cache.get_seq_length()
    keys = [layer.keys.clone() for layer in teacher.cache.layers]
    crop = cropped_cache(teacher.cache, batch.prompt_len + BLOCK)
    assert crop.get_seq_length() == batch.prompt_len + BLOCK
    assert teacher.cache.get_seq_length() == total
    for layer, k in zip(teacher.cache.layers, keys, strict=True):
        assert torch.equal(layer.keys, k)
    crop.layers[0].keys.zero_()  # no storage shared with the teacher cache
    assert torch.equal(teacher.cache.layers[0].keys, keys[0])
    for bad in (0, total + 1):
        with pytest.raises(ValueError):
            cropped_cache(teacher.cache, bad)


def test_only_lora_params_get_gradients(model):
    batch = three_block_batch()
    teacher = teacher_pass(model, batch)
    model.zero_grad(set_to_none=True)
    for b in batch.blocks_with_loss():
        x = block_input_for(batch, b)
        logits = student_block(model, batch, teacher, b, x)
        target = batch.target[:, b]
        ok = (x == MASK_ID) & batch.loss_ok[:, b]
        loss = torch.nn.functional.cross_entropy(logits[ok].float(), target[ok])
        loss.backward()
    with_grad = {n for n, p in model.named_parameters() if p.grad is not None}
    assert with_grad, "no parameter got a gradient"
    assert all("lora_" in n for n in with_grad), sorted(n for n in with_grad if "lora_" not in n)
    lora_names = {n for n, p in model.named_parameters() if "lora_" in n}
    assert with_grad == lora_names
    assert all(float(p.grad.abs().sum()) > 0 for n, p in model.named_parameters() if n in with_grad)
    assert all(layer.keys.grad is None for layer in teacher.cache.layers)
    assert teacher.cache.get_seq_length() == batch.prompt_len + BLOCK * batch.n_blocks


def test_stock_checkpointing_is_refused():
    m = tiny_base()
    assert_no_stock_checkpointing(m)  # clean model: no error
    m.gradient_checkpointing_enable()
    with pytest.raises(RuntimeError, match="checkpointing"):
        assert_no_stock_checkpointing(m)
    batch = three_block_batch()
    m.train()
    teacher = teacher_pass(m, batch)
    with pytest.raises(RuntimeError, match="checkpointing"):
        student_block(m, batch, teacher, 0, block_input_for(batch, 0))

    m2 = tiny_base()
    m2.encoder.layers[1].gradient_checkpointing = True  # one layer, set by hand
    with pytest.raises(RuntimeError, match="checkpointing"):
        assert_no_stock_checkpointing(m2)


def test_teacher_ar_logits_own_their_storage(model):
    """`ar_logits` is a copy of the [B, T, V] slice: it must not keep the whole [B, P + T, V]
    logits alive through every student forward and backward."""
    batch = three_block_batch()
    teacher = teacher_pass(model, batch)
    logits = teacher.ar_logits
    assert logits.is_contiguous()
    assert logits.untyped_storage().nbytes() == logits.numel() * logits.element_size()


def test_student_refuses_a_teacher_of_another_batch(model):
    batch = three_block_batch()
    shorter = pack_batch(
        [
            Ex("a", toks(6, 1), toks(44, 2) + [STOP_ID]),
            Ex("c", toks(4, 5), toks(20, 6) + [STOP_ID]),
        ],
        pad_id=PAD_ID,
    )
    one_row = pack_batch([Ex("b", toks(10, 3), toks(69, 4) + [STOP_ID])], pad_id=PAD_ID)
    x = block_input_for(batch, 0)
    for other in (shorter, one_row):
        foreign = teacher_pass(model, other)
        with pytest.raises(ValueError, match="teacher"):
            student_block(model, batch, foreign, 0, x)
    # same width, wrong rows: the cache length matches, the logits' batch size does not
    own = teacher_pass(model, batch)
    cut = TeacherOut(cache=own.cache, ar_logits=own.ar_logits[:1])
    with pytest.raises(ValueError, match="teacher"):
        student_block(model, batch, cut, 0, x)
