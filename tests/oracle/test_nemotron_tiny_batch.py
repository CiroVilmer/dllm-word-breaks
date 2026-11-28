"""Nemotron batched decoding with left padding, on a tiny random-weight model built from the REAL
remote code of the pinned revision (CPU, fp32, no weights): a padded batch against each prompt
decoded alone, a batch of one against the single-sample loop (`decode` with the B = 1 adapters),
padding that leaves the logits of the real positions unchanged, and rows that stop early (a stop
forced from a commit and one mid-block) under `finished_rows` keep and drop.

Skipped when the config and code files of the pinned revision are not in the local HF cache.
Random weights check the mechanics (masks, positions, cache, counters), not output quality.
"""

from types import SimpleNamespace

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import OneSlotWindow, PromptAlignedBlocks
from dllm_planners.models.nemotron import (
    BLOCK,
    MASK_ID,
    PAD_ID,
    STOP_ID,
    NemotronAdapter,
    diffusion_mode,
)
from dllm_planners.models.nemotron_ar import NemotronARAdapter
from dllm_planners.models.nemotron_attention import PADDED_ATTENTION, padded_attention
from dllm_planners.models.nemotron_batch import decode_batch_nemotron, row_positions
from tests.support.tiny_remote import tiny_remote_model

VOCAB = 512
MAX_NEW = 64
SHRINK = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": VOCAB,
}
ROLES = ("prefill", "decode", "commit")


@pytest.fixture(scope="module")
def tiny():
    model = tiny_remote_model("nemotron-labs-diffusion-3b", "AutoModel", SHRINK)
    with torch.no_grad():
        # spread the confidences over (0, 1) as the B = 1 parity test does, and never let the
        # argmax be the mask id (a reveal of the mask id is refused)
        model.diffusion_head.weight.mul_(40.0)
        model.diffusion_head.weight[MASK_ID].zero_()
    return model


def rand_prompt(n, seed=0):
    gen = torch.Generator().manual_seed(seed * 1000 + n)
    return torch.randint(200, VOCAB, (n,), generator=gen).tolist()


def pard():
    return build_planner("threshold-prefix", tau=0.9)


def planner_for(mode):
    return pard() if mode == "diffusion" else None


def roles(counters):
    return {r: counters.nfe_by_role.get(r, 0) for r in ROLES}


def trace(result):
    return [(s.role, s.chosen, s.tok, s.why) for s in result.steps]


def loop_decode(model, prompt, mode, stop_id=STOP_ID):
    ids = torch.tensor(prompt)
    if mode == "diffusion":
        adapter = NemotronAdapter(model, max_new_tokens=MAX_NEW)
        stop = StopPolicy(stop_ids=(stop_id,), mask_id=MASK_ID)
        return decode(adapter, pard(), PromptAlignedBlocks(BLOCK), stop, ids, MAX_NEW)
    adapter = NemotronARAdapter(model, stop_ids=(stop_id,))
    stop = StopPolicy(stop_ids=(stop_id,), mask_id=adapter.spec.mask_id, early_exit=True)
    return decode(adapter, build_planner("top-k", k=1), OneSlotWindow(), stop, ids, MAX_NEW)


def assert_same_row(batched, single, batched_stats=None, single_stats=None):
    assert batched.output_ids == single.output_ids
    assert batched.tokens.tolist() == single.tokens.tolist()
    assert batched.prompt_len == single.prompt_len
    assert batched.stopped_by == single.stopped_by
    assert roles(batched.counters) == roles(single.counters)
    assert batched.counters.tokens_processed == single.counters.tokens_processed
    assert trace(batched) == trace(single)
    if batched_stats is not None:
        assert batched_stats.nfe_by_role == single_stats.nfe_by_role


@pytest.mark.parametrize("mode", ["diffusion", "ar"])
def test_padded_rows_match_b1(tiny, mode):
    prompts = [rand_prompt(n) for n in (7, 19, 40, 33)]  # different lengths
    batched = decode_batch_nemotron(tiny, prompts, MAX_NEW, mode=mode, planner=planner_for(mode))
    assert batched.batch_size == 4 and len(batched.rows) == 4
    for i, p in enumerate(prompts):
        single = decode_batch_nemotron(tiny, [p], MAX_NEW, mode=mode, planner=planner_for(mode))
        assert_same_row(batched.rows[i], single.rows[0], batched.stats[i], single.stats[0])
        assert batched.rows[i].prompt_len == len(p)
        assert batched.rows[i].output_ids[: len(p)] == tuple(p)


@pytest.mark.parametrize("mode", ["diffusion", "ar"])
def test_a_batch_of_one_matches_the_single_sample_loop(tiny, mode):
    """The B = 1 adapters driven by `decode` are the reviewed reference (Tasks 2 and 3, checked
    against the remote `generate` / `ar_generate`): same tokens, counters and step trace."""
    for n in (7, 32, 45):
        prompt = rand_prompt(n, seed=1)
        ours = decode_batch_nemotron(tiny, [prompt], MAX_NEW, mode=mode, planner=planner_for(mode))
        ref = loop_decode(tiny, prompt, mode)
        assert_same_row(ours.rows[0], ref)
        costs = [(s.cost["q_tokens"], s.cost["n_ctx"]) for s in ours.rows[0].steps]
        assert costs == [(s.cost["q_tokens"], s.cost["n_ctx"]) for s in ref.steps]


def test_padded_rows_match_b1_with_the_top_k_planner(tiny):
    prompts = [rand_prompt(n, seed=2) for n in (12, 50)]
    planner = build_planner("top-k", k=3)
    batched = decode_batch_nemotron(tiny, prompts, MAX_NEW, mode="diffusion", planner=planner)
    for i, p in enumerate(prompts):
        single = decode_batch_nemotron(tiny, [p], MAX_NEW, mode="diffusion", planner=planner)
        assert_same_row(batched.rows[i], single.rows[0])


def test_mode_flags_and_attention_implementation_are_restored(tiny):
    before = tiny.config._attn_implementation
    for layer in tiny.encoder.layers:
        layer.self_attn.diffusion_lm = True
    decode_batch_nemotron(
        tiny, [rand_prompt(5), rand_prompt(9)], BLOCK, mode="diffusion", planner=pard()
    )
    decode_batch_nemotron(tiny, [rand_prompt(5), rand_prompt(9)], BLOCK, mode="ar")
    assert tiny.config._attn_implementation == before != PADDED_ATTENTION
    assert tiny.encoder.config._attn_implementation != PADDED_ATTENTION
    assert all(layer.self_attn.diffusion_lm for layer in tiny.encoder.layers)


PAD = 13


def _padded(prompt):
    ids = torch.tensor([[PAD_ID] * PAD + prompt])
    keep = torch.tensor([[False] * PAD + [True] * (len(prompt) + BLOCK)])
    return ids, keep


def test_artificial_padding_keeps_logits(tiny):
    """The same prompt alone (stock attention, no position ids) vs with 13 pad tokens on the
    left (padded attention, per-row positions): max |delta logit| on the real positions < 1e-4
    in fp32, for the causal prefill, a diffusion block against its cache, the commit pass, and the
    AR-mode encoder call."""
    prompt = rand_prompt(21, seed=3)
    n = len(prompt)
    block = torch.tensor([[prompt[-1]] + [MASK_ID] * (BLOCK - 1)])
    with torch.no_grad():
        with diffusion_mode(tiny, on=False):
            ref_pre = tiny(torch.tensor([prompt]), use_cache=True, use_causal_mask=True)
        with diffusion_mode(tiny, on=True):
            ref_blk = tiny(block, past_key_values=ref_pre.past_key_values, use_cache=False).logits
        with diffusion_mode(tiny, on=False):
            ref_com = tiny(
                block, past_key_values=ref_pre.past_key_values, use_cache=True, use_causal_mask=True
            ).logits

        ids, keep = _padded(prompt)
        pos = row_positions(keep)
        with padded_attention(tiny) as set_keep:
            set_keep(keep)
            with diffusion_mode(tiny, on=False):
                pre = tiny(
                    ids, position_ids=pos[:, : PAD + n], use_cache=True, use_causal_mask=True
                )
            blk_pos = pos[:, PAD + n : PAD + n + BLOCK]
            with diffusion_mode(tiny, on=True):
                blk = tiny(
                    block,
                    past_key_values=pre.past_key_values,
                    use_cache=False,
                    position_ids=blk_pos,
                ).logits
            with diffusion_mode(tiny, on=False):
                com = tiny(
                    block,
                    past_key_values=pre.past_key_values,
                    use_cache=True,
                    use_causal_mask=True,
                    position_ids=blk_pos,
                ).logits
    assert (pre.logits[0, PAD:] - ref_pre.logits[0]).abs().max() < 1e-4
    assert (blk - ref_blk).abs().max() < 1e-4
    assert (com - ref_com).abs().max() < 1e-4
    assert torch.isfinite(pre.logits).all()


def test_artificial_padding_keeps_logits_ar_mode(tiny):
    from transformers import DynamicCache

    prompt = rand_prompt(17, seed=4)
    n = len(prompt)
    with torch.no_grad(), diffusion_mode(tiny, on=False):
        cache_pos = torch.arange(n)
        ref = tiny.encoder(
            input_ids=torch.tensor([prompt]),
            position_ids=cache_pos[None],
            past_key_values=DynamicCache(),
            use_cache=True,
            cache_position=cache_pos,
        )
        ids, keep = _padded(prompt)
        with padded_attention(tiny) as set_keep:
            set_keep(keep)
            ours = tiny.encoder(
                input_ids=ids,
                position_ids=row_positions(keep)[:, : PAD + n],
                past_key_values=DynamicCache(),
                use_cache=True,
                cache_position=torch.arange(PAD + n),
            )
    ref_logits = tiny.diffusion_head(ref.last_hidden_state)[0]
    our_logits = tiny.diffusion_head(ours.last_hidden_state)[0, PAD:]
    assert (our_logits - ref_logits).abs().max() < 1e-4


class StopAt:
    """The tiny model with two forced stops, by ROW-LOCAL position (so a row stops at the same
    place padded or alone): in a diffusion forward the logit at position `mid` makes STOP_ID the
    argmax with confidence about 1 (a stop revealed mid-block); in a causal forward whose last fed
    position is `seed - 1`, the last logit makes STOP_ID the argmax (a stop forced as the next
    block's first token by a commit, or by the prefill). Everything else is the model."""

    def __init__(self, model, *, mid, seed):
        self._model, self._mid, self._seed = model, mid, seed

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __call__(self, input_ids, past_key_values=None, position_ids=None, **kwargs):
        if position_ids is None:  # the B = 1 adapter: positions are the cache layout
            start = 0 if past_key_values is None else int(past_key_values.get_seq_length())
            position_ids = torch.arange(start, start + input_ids.shape[1])[None]
            position_ids = position_ids.expand(input_ids.shape[0], -1)
        out = self._model(
            input_ids, past_key_values=past_key_values, position_ids=position_ids, **kwargs
        )
        logits = out.logits.clone()
        big = logits.max() + 50.0
        if self._model.encoder.layers[0].self_attn.diffusion_lm:
            logits[..., STOP_ID] = torch.where(position_ids == self._mid, big, logits[..., STOP_ID])
        else:
            hit = position_ids[:, -1] == self._seed - 1
            logits[hit, -1, STOP_ID] = big
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


# n = 7: its block 0 is [7, 39), the commit forces STOP at 39 (stop from a commit);
# n = 19, 40, 33: position 50 lies in block 0 (stop mid-block; for 19 it is the block's last
# slot); n = 60: no stop at all (length).
STOP_LENGTHS = (7, 19, 40, 33, 60)


@pytest.mark.parametrize("finished_rows", ["keep", "drop"])
def test_rows_that_stop_early(tiny, finished_rows):
    model = StopAt(tiny, mid=50, seed=39)
    prompts = [rand_prompt(n, seed=5) for n in STOP_LENGTHS]
    out = decode_batch_nemotron(
        model, prompts, MAX_NEW, mode="diffusion", planner=pard(), finished_rows=finished_rows
    )
    assert out.finished_rows == finished_rows
    by_len = dict(zip(STOP_LENGTHS, zip(out.rows, out.stats, strict=True), strict=True))
    row7, stats7 = by_len[7]
    assert row7.stopped_by == "stop_token"
    assert row7.output_ids[-1] == STOP_ID and len(row7.output_ids) == 40  # STOP at position 39
    assert stats7.nfe_by_role["commit"] == 1 and stats7.nfe_by_role["prefill"] == 1
    assert row7.steps[-1].role == "commit" and row7.steps[-1].chosen == (39,)
    for n in (19, 40, 33):
        row, stats = by_len[n]
        assert row.stopped_by == "stop_token"
        assert len(row.output_ids) == 51 and row.output_ids[-1] == STOP_ID  # STOP at 50
        assert stats.nfe_by_role["commit"] == 0  # settled inside block 0: no commit forward
        assert stats.nfe_by_role["decode"] >= 1 and row.steps[-1].role == "decode"
    row60, stats60 = by_len[60]
    assert row60.stopped_by == "length" and len(row60.output_ids) == 60 + MAX_NEW
    assert stats60.nfe_by_role["commit"] == MAX_NEW // BLOCK
    for n, p in zip(STOP_LENGTHS, prompts, strict=True):
        row, stats = by_len[n]
        assert_same_row(row, loop_decode(model, p, "diffusion"))
        assert stats.row_active_fwd == stats.nfe_by_role["decode"]
        assert stats.row_present_fwd <= out.batch_fwd


def test_keep_and_drop_give_the_same_rows(tiny):
    model = StopAt(tiny, mid=50, seed=39)
    prompts = [rand_prompt(n, seed=5) for n in STOP_LENGTHS]
    keep = decode_batch_nemotron(model, prompts, MAX_NEW, mode="diffusion", planner=pard())
    drop = decode_batch_nemotron(
        model, prompts, MAX_NEW, mode="diffusion", planner=pard(), finished_rows="drop"
    )
    for a, b in zip(keep.rows, drop.rows, strict=True):
        assert a.output_ids == b.output_ids and roles(a.counters) == roles(b.counters)
    # a dropped row leaves the batch: it is present in fewer forwards than under keep
    assert drop.stats[0].row_present_fwd < keep.stats[0].row_present_fwd
    assert all(s.row_present_fwd == keep.batch_fwd for s in keep.stats)


@pytest.mark.parametrize("finished_rows", ["keep", "drop"])
def test_ar_rows_that_stop_early(tiny, finished_rows):
    """AR mode with a stop id taken from a free run: row 0 stops after 5 tokens, the others at
    their own first occurrence (or never); every row equals the single-sample loop."""
    prompts = [rand_prompt(n, seed=6) for n in (9, 23, 14)]
    free = decode_batch_nemotron(tiny, prompts, MAX_NEW, mode="ar", stop_ids=(VOCAB + 5,))
    gen0 = list(free.rows[0].output_ids[9:])
    step = next(i for i in range(4, len(gen0)) if gen0[i] not in gen0[:i])
    eos = gen0[step]
    out = decode_batch_nemotron(
        tiny, prompts, MAX_NEW, mode="ar", stop_ids=(eos,), finished_rows=finished_rows
    )
    row0 = out.rows[0]
    assert row0.stopped_by == "stop_token" and row0.n_generated == step + 1
    assert out.stats[0].nfe_by_role == {"prefill": 1, "decode": step, "commit": 0}
    for p, row in zip(prompts, out.rows, strict=True):
        assert_same_row(row, loop_decode(tiny, p, "ar", stop_id=eos))


def test_diffusion_needs_a_planner(tiny):
    with pytest.raises(ValueError, match="planner"):
        decode_batch_nemotron(tiny, [rand_prompt(5)], MAX_NEW, mode="diffusion")


def test_smoke_padding_reference_uses_the_masked_kernel(tiny, monkeypatch):
    """The smoke's artificial-padding reference (`forced_keep`, N = 0) goes through the explicit
    boolean-mask SDPA call (`_allowed` builds the mask) even with an all-True mask, where
    `padded_attention`'s own setter would fall back to the stock call; and `padding_logits`
    reports the pad deltas against it (tiny in fp32) plus the kernel columns."""
    from dllm_planners.analysis import nemotron_smoke as S
    from dllm_planners.models import nemotron_attention as A

    calls = []
    real = A._allowed
    monkeypatch.setattr(A, "_allowed", lambda *a, **k: calls.append(1) or real(*a, **k))
    prompt = rand_prompt(15, seed=8)
    ids = torch.tensor([prompt])
    block = torch.tensor([[prompt[-1]] + [MASK_ID] * (BLOCK - 1)])
    with torch.no_grad():
        with padded_attention(tiny) as set_keep, diffusion_mode(tiny, on=False):
            set_keep(torch.ones(1, 15, dtype=torch.bool))
            tiny(ids, use_cache=True, use_causal_mask=True, position_ids=torch.arange(15)[None])
        assert calls == []  # all-True mask through the setter: the stock call
        S._diffusion_forwards(tiny, ids, block, None)  # stock reference: no mask built either
        assert calls == []
        keep0 = torch.ones(1, 15 + BLOCK, dtype=torch.bool)
        with S.forced_keep(tiny, keep0):
            S._diffusion_forwards(tiny, ids, block, row_positions(keep0))
        assert len(calls) > 0
    out = S.padding_logits(tiny, prompt, 13, torch.device("cpu"))
    for key in S.DELTA_KEYS:
        assert out[key] < 1e-4
        assert f"kernel_{key}" in out and f"vs_stock_{key}" in out


@pytest.mark.parametrize("mode", ["diffusion", "ar"])
def test_left_pad_at_batch_of_one_matches_no_padding(tiny, mode):
    """`left_pad` (the smoke's artificial padding): one prompt after N pad columns decodes the
    same row (tokens, counters, step trace) as without them."""
    prompt = rand_prompt(21, seed=7)
    ref = decode_batch_nemotron(tiny, [prompt], MAX_NEW, mode=mode, planner=planner_for(mode))
    for n_pad in (1, 13, 64):
        padded = decode_batch_nemotron(
            tiny, [prompt], MAX_NEW, mode=mode, planner=planner_for(mode), left_pad=n_pad
        )
        assert_same_row(padded.rows[0], ref.rows[0], padded.stats[0], ref.stats[0])
    with pytest.raises(ValueError, match="left_pad"):
        decode_batch_nemotron(tiny, [prompt], MAX_NEW, mode=mode, planner=pard(), left_pad=-1)


def test_prefill_and_commit_logits_are_freed_before_the_next_forward(tiny):
    """The last-row logits are copied, not viewed: a view keeps the whole [B, L, V] logits of a
    prefill (or a commit) alive while the next forward runs (final review A, Minor 4). Tokens do
    not change (`test_padded_rows_match_b1` and the single-loop test cover that)."""
    import gc
    import weakref

    refs: list[weakref.ref] = []
    seen_alive: list[bool] = []
    original = tiny.forward

    def spy(*args, **kwargs):
        gc.collect()
        # every earlier prefill / commit logits tensor must be gone before this forward starts
        seen_alive.extend(ref() is not None for ref in refs)
        out = original(*args, **kwargs)
        if kwargs.get("use_causal_mask"):  # prefill and commit forwards (causal, diffusion off)
            refs.append(weakref.ref(out.logits))
        return out

    tiny.forward = spy
    try:
        prompts = [rand_prompt(n, seed=4) for n in (9, 25)]
        decode_batch_nemotron(tiny, prompts, MAX_NEW, mode="diffusion", planner=pard())
    finally:
        del tiny.forward  # drop the instance attribute: the class forward is back
    assert refs and seen_alive, "the spy saw no causal forward followed by another forward"
    assert not any(seen_alive), "a causal forward's logits stayed alive into the next forward"


def _mask_seed_hook(model, which):
    """Make the `which`-th causal forward (1 = the prefill, 2 = the first commit) predict MASK_ID
    at its last position (a bias on the head output), as a stub that predicts the mask."""
    calls = {"n": 0}

    def hook(_module, _inputs, out):
        if model.encoder.layers[0].self_attn.diffusion_lm:
            return None  # a diffusion block forward, not a causal one
        calls["n"] += 1
        if calls["n"] == which:
            out = out.clone()
            out[..., MASK_ID] += 1e4
            return out
        return None

    return model.diffusion_head.register_forward_hook(hook)


@pytest.mark.parametrize("which", [1, 2], ids=["prefill-seed", "commit-seed"])
def test_a_mask_seed_is_refused_as_the_single_sample_loop_refuses_it(tiny, which):
    """Codex finding 6: a prefill or commit seed that is the mask id would be recorded as
    revealed and then offered to the planner again. The loop raises in `DecodeState.reveal`; the
    batched path raises the same error before writing the seed."""
    prompts = [rand_prompt(n, seed=8) for n in (9, 25)]
    handle = _mask_seed_hook(tiny, which)
    try:
        with pytest.raises(ValueError, match="refusing to reveal the mask id"):
            decode_batch_nemotron(tiny, prompts, MAX_NEW, mode="diffusion", planner=pard())
    finally:
        handle.remove()
    handle = _mask_seed_hook(tiny, which)
    try:
        with pytest.raises(ValueError, match="refusing to reveal the mask id"):
            loop_decode(tiny, prompts[0], "diffusion")  # the reference refuses the same case
    finally:
        handle.remove()
