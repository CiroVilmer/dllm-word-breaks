"""Check a: `decode_batch` (vectorized threshold, `drop`) equals the official `batch_sample`
token for token on the batch stub, and its per-row forward counters are what the loop did.

Within gf's canvas only: the loop's block budget reaches every row's own cap (DIFF 7 of
`batch_loop.py`), while gf:33 ends the canvas at `max_new_tokens // 32 + max_len // 32` blocks,
so a long row that never stops gets up to 31 more tokens from the loop than from gf. Each row
is compared on gf's output (already cut at its cap); past it the loop's row runs to its cap."""

import sys
from collections import Counter
from functools import partial

import pytest
import torch

from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from tests.support.official_v2_batch import official_batch_sample
from tests.support.stub_v2_batch import StubV2BatchModel

MASK, STOP, PAD = 63, 62, 61
BLOCK, SUB = 32, 8
TAU = 0.9
MNT = 96
SEED = 1


def make_prompts(lens, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 50, (n,), generator=gen) for n in lens]


def cut(row, n, max_new_tokens):
    """The per-row output rule: prompt, then at most `max_new_tokens` generated ids, cut after
    the first stop (and before a mask, which is never a generated token)."""
    gen = row[n:][:max_new_tokens]
    if MASK in gen:
        gen = gen[: gen.index(MASK)]
    if STOP in gen:
        gen = gen[: gen.index(STOP) + 1]
    return row[:n] + gen


def run_oracle(prompts, *, stop_rate, block_cache, mnt=MNT):
    lens = [len(p) for p in prompts]
    model = StubV2BatchModel(seed=SEED, stop_rate=stop_rate)
    ids = torch.full((len(lens), max(lens)), MASK, dtype=torch.long)  # gf caller pads with mask
    for r, p in enumerate(prompts):
        ids[r, : len(p)] = p
    crashed = False
    try:
        out = official_batch_sample(
            model,
            ids,
            torch.tensor(lens),
            min(lens),
            mask_id=MASK,
            stop_token=STOP,
            pad_token_id=PAD,
            max_new_tokens=mnt,
            threshold=TAU,
            use_block_cache=block_cache,
        )
    except AttributeError:
        out = recover_from_none_cache_crash(sys.exc_info()[2], len(lens))
        crashed = True
    return [cut(out[r].tolist(), n, mnt) for r, n in enumerate(lens)], model, crashed


def recover_from_none_cache_crash(tb, batch_size):
    """Review Focus 2: when every row stops in the first decoded block with min_len <= 32, no
    commit ran, the prefix cache is still None and gf:153 raises. Every row was already stored
    in `finished_samples` (gf:146-149) just before, so read them from the crashed frame."""
    while tb is not None and tb.tb_frame.f_code.co_name != "batch_sample":
        tb = tb.tb_next
    assert tb is not None, "the oracle failed outside batch_sample"
    loc = tb.tb_frame.f_locals
    assert loc["past_key_values"] is None, "unexpected oracle crash"
    assert bool(loc["finished_flag"].all()), "unexpected oracle crash"
    assert len(loc["finished_samples"]) == batch_size
    return loc["finished_samples"]


def run_loop(prompts, *, stop_rate, block_cache, mnt=MNT, adapter_cls=FastDLLMv2BatchAdapter):
    model = StubV2BatchModel(seed=SEED, stop_rate=stop_rate)
    adapter = adapter_cls(model, mask_id=MASK, stop_id=STOP, pad_id=PAD, block_cache=block_cache)
    res = decode_batch(
        adapter,
        [p.clone() for p in prompts],
        mnt,
        selection="threshold",
        tau=TAU,
        finished_rows="drop",
    )
    return res, model, adapter


LENS = [[40], [5], [32], [64], [5, 32, 40, 64, 70], [33, 33, 33], [64, 70], [32, 40]]


@pytest.mark.parametrize("lens", LENS, ids=lambda v: "-".join(map(str, v)))
@pytest.mark.parametrize("block_cache", [True, False])
@pytest.mark.parametrize("stop_rate", [0.0, 0.3])
def test_threshold_drop_matches_official_tokens(lens, block_cache, stop_rate):
    prompts = make_prompts(lens)
    expected, _, _ = run_oracle(prompts, stop_rate=stop_rate, block_cache=block_cache)
    res, _, _ = run_loop(prompts, stop_rate=stop_rate, block_cache=block_cache)
    assert res.batch_size == len(lens)
    assert res.finished_rows == "drop"
    assert len(res.rows) == len(lens)
    for r, n in enumerate(lens):
        row = res.rows[r]
        assert row.prompt_len == n
        assert row.steps == ()
        got = list(row.output_ids)
        # within gf's canvas (cut at min(gf's output length, the row's cap)) the tokens agree
        assert got[: len(expected[r])] == expected[r], f"row {r} (len {n})"
        gen = got[n:]
        assert len(gen) <= MNT
        if STOP in expected[r][n:]:
            assert got == expected[r]
        else:  # gf may end short of the cap; the loop reaches it unless the row stops later
            assert STOP in gen or len(gen) == MNT, f"row {r} (len {n})"
        assert row.stopped_by == ("stop_token" if STOP in gen else "length")
    if stop_rate == 0.0:
        assert all(row.stopped_by == "length" for row in res.rows)
    else:
        assert any(row.stopped_by == "stop_token" for row in res.rows)


def test_forward_count_matches_stub_calls():
    prompts = make_prompts([5, 32, 40, 64, 70])
    res, model, _ = run_loop(prompts, stop_rate=0.3, block_cache=True)
    assert res.batch_fwd == sum(model.calls.values())
    assert model.calls["partial"] > 0
    for st in res.stats:
        assert st.batch_fwd == res.batch_fwd
        assert st.row_present_fwd <= res.batch_fwd
        assert st.row_active_fwd == st.row_full_fwd + st.row_partial_fwd
        assert st.nfe_by_role["decode"] == st.row_active_fwd
    for row, st in zip(res.rows, res.stats, strict=True):
        assert row.counters.nfe_by_role == st.nfe_by_role

    # B = 1, no stop: every decode forward is active, so the split equals the stub's counts
    res1, model1, _ = run_loop(make_prompts([40]), stop_rate=0.0, block_cache=True)
    (st,) = res1.stats
    assert res1.batch_fwd == sum(model1.calls.values())
    assert st.row_present_fwd == res1.batch_fwd
    assert st.row_full_fwd == model1.calls["full"]
    assert st.row_partial_fwd == model1.calls["partial"] > 0
    assert st.nfe_by_role == {
        "prefill": model1.calls["prefill"],
        "decode": model1.calls["full"] + model1.calls["partial"],
        "commit": model1.calls["commit"],
    }
    assert sum(st.nfe_by_role.values()) == res1.batch_fwd


def test_all_rows_finish_in_first_block_no_crash():
    """Review Focus 2: min_len <= 32 and every row stops in block 0, so no commit runs and the
    official code calls batch_select_indices on a None cache. The loop returns every row."""
    prompts = make_prompts([3, 4])
    expected, _, crashed = run_oracle(prompts, stop_rate=1.0, block_cache=True)
    assert crashed
    res, model, ad = run_loop(
        prompts,
        stop_rate=1.0,
        block_cache=True,
        adapter_cls=partial(RecordingAdapter, lens=[3, 4], mnt=MNT),
    )
    assert len(res.rows) == 2
    for r, p in enumerate(prompts):
        assert list(res.rows[r].output_ids) == p.tolist() + [STOP] == expected[r]
        assert res.rows[r].stopped_by == "stop_token"
        assert res.stats[r].nfe_by_role["commit"] == 0
        assert res.stats[r].nfe_by_role["prefill"] == 0
        # settled rows are not active: decode counts only the forwards before the row settled
        assert res.stats[r].nfe_by_role["decode"] == ad.full[r] + ad.partial[r] >= 1
    assert model.calls["commit"] == 0 and model.calls["prefill"] == 0


class RecordingAdapter(FastDLLMv2BatchAdapter):
    """Records, per original row, the decode forwards in which the row was active: a mask in the
    active sub-block and not settled (`StopPolicy.settled` on the row's canvas from its own prompt
    length, the batch-1 rule). The canvas is the stub's prefix cache row plus the fed block; a
    partial forward reads the block through the view of the loop's canvas that the last full
    forward received (the loop edits that canvas in place within a block). With `mnt`, only
    masks at absolute positions `< lens[r] + mnt` (the row's cap) count. Row identity is
    followed through `select_rows`."""

    def __init__(self, *a, lens, mnt=None, **kw):
        super().__init__(*a, **kw)
        self.lens = lens
        self.mnt = mnt
        self.beyond_cap_present = Counter()
        self.stop = StopPolicy(stop_ids=(self.stop_id,), mask_id=self.mask_id)
        self.rows: list[int] | None = None
        self.block_view = None
        self.full = Counter()
        self.partial = Counter()
        self.present_decode = Counter()
        self.settled_present = Counter()

    def _ensure_rows(self, b):
        if self.rows is None:
            self.rows = list(range(b))
        assert len(self.rows) == b

    def _settled(self, i, orig, cache):
        prefix = cache.rows[i] if cache is not None else []
        assert len(prefix) % BLOCK == 0
        canvas = torch.tensor(list(prefix) + self.block_view[i].tolist())
        return self.stop.settled(canvas, self.lens[orig])

    def _in_cap_mask(self, i, orig, cache, ids, offset):
        """`ids` sit at block positions offset.. of the current block: any mask inside the cap?"""
        block_start = len(cache.rows[i]) if cache is not None else 0
        has = [(block_start + offset + j, t == self.mask_id) for j, t in enumerate(ids[i].tolist())]
        masks = [pos for pos, m in has if m]
        if self.mnt is None:
            return bool(masks)
        cap = self.lens[orig] + self.mnt
        inside = any(pos < cap for pos in masks)
        if masks and not inside:
            self.beyond_cap_present[orig] += 1
        return inside

    def forward_full(self, x_block, cache):
        b = x_block.shape[0]
        self._ensure_rows(b)
        self.block_view = x_block
        sub = (x_block == self.mask_id).view(b, BLOCK // SUB, SUB).any(-1)  # [b, n_sub]
        first = int(sub.any(0).nonzero()[0, 0])  # the loop only leaves mask-free sub-blocks
        fed = x_block[:, first * SUB : (first + 1) * SUB]
        for i, orig in enumerate(self.rows):
            self.present_decode[orig] += 1
            settled = self._settled(i, orig, cache)
            self.settled_present[orig] += settled
            if self._in_cap_mask(i, orig, cache, fed, first * SUB) and not settled:
                self.full[orig] += 1
        return super().forward_full(x_block, cache)

    def forward_partial(self, x_sub, cache, block_cache, replace_position):
        self._ensure_rows(x_sub.shape[0])
        for i, orig in enumerate(self.rows):
            self.present_decode[orig] += 1
            settled = self._settled(i, orig, cache)
            self.settled_present[orig] += settled
            if self._in_cap_mask(i, orig, cache, x_sub, replace_position) and not settled:
                self.partial[orig] += 1
        return super().forward_partial(x_sub, cache, block_cache, replace_position)

    def commit(self, x_block, cache):
        self._ensure_rows(x_block.shape[0])
        return super().commit(x_block, cache)

    def select_rows(self, cache, keep):
        self.rows = [r for r, k in zip(self.rows, keep.tolist(), strict=True) if k]
        return FastDLLMv2BatchAdapter.select_rows(cache, keep)


@pytest.mark.parametrize("stop_rate", [0.0, 0.3])
@pytest.mark.parametrize("block_cache", [True, False])
def test_row_active_fwd_bruteforce(block_cache, stop_rate):
    lens = [5, 32, 40, 64, 70]
    res, _, ad = run_loop(
        make_prompts(lens),
        stop_rate=stop_rate,
        block_cache=block_cache,
        adapter_cls=partial(RecordingAdapter, lens=lens, mnt=MNT),
    )
    for r in range(len(lens)):
        st = res.stats[r]
        assert st.row_full_fwd == ad.full[r], f"row {r}"
        assert st.row_partial_fwd == ad.partial[r], f"row {r}"
        assert st.row_active_fwd == ad.full[r] + ad.partial[r]
    # non-vacuous: some row sat in the batch without a mask in the active sub-block
    assert any(res.stats[r].row_active_fwd < ad.present_decode[r] for r in range(len(lens)))
    if stop_rate == 0.0:
        # non-vacuous: gf decodes the short row past its cap (global num_blocks), not active
        assert ad.beyond_cap_present[0] > 0
        return
    # non-vacuous: some row was dropped before the end
    assert any(st.row_present_fwd < res.batch_fwd for st in res.stats)
    # non-vacuous: under drop a settled row sat in some decode forward (its leftover masks are
    # still decoded, as in gf) without counting as active
    assert sum(ad.settled_present.values()) > 0


@pytest.mark.parametrize(("lens", "mnt"), [([5], 16), ([40], 31), ([64, 70], 16)])
def test_short_max_new_tokens_reaches_the_cap(lens, mnt):
    """max_new_tokens < 32 with every prompt in one block: gf's loop never runs (gf:33 gives
    start_block_idx >= num_blocks) and gf reads an undefined x_t. With DIFF 7 the budget opens
    the block that holds each cap, so every row gets exactly max_new_tokens tokens."""
    res, _, _ = run_loop(make_prompts(lens), stop_rate=0.0, block_cache=True, mnt=mnt)
    assert [row.n_generated for row in res.rows] == [mnt] * len(lens)
    assert all(row.stopped_by == "length" for row in res.rows)


def test_zero_max_new_tokens_raises():
    with pytest.raises(ValueError, match="max_new_tokens"):
        run_loop(make_prompts([5]), stop_rate=0.0, block_cache=True, mnt=0)


def test_nfe_by_role_prefill_commit_and_generation_commits():
    """min_len 5: no prefill forward. The block-0 commit only processes the prompt of the row of
    length 40, so it is that row's `prefill`. num_blocks = ceil((40 + 96) / 32) = 5 (DIFF 7;
    gf:33 gave 4, which cut the row of length 40 at 88 tokens and its commits at 3). The row of
    length 40 commits its generation blocks 1-4 (cap 136); the row of length 5 its blocks 0-3
    (cap 101), not block 4, which lies past its cap."""
    res, _, _ = run_loop(make_prompts([5, 40]), stop_rate=0.0, block_cache=True)
    st5, st40 = res.stats
    assert st40.nfe_by_role["prefill"] == 1 and st40.nfe_by_role["commit"] == 4
    assert st5.nfe_by_role["prefill"] == 0 and st5.nfe_by_role["commit"] == 4
    assert [row.n_generated for row in res.rows] == [MNT, MNT]


def test_commit_excludes_the_finishing_block():
    """A row that stops mid-batch counts the commits of its generation blocks before the block
    that holds its first stop (that block's commit is inert or never runs). This holds whether
    the stop is revealed by a decode step or is the forced token of the previous commit."""
    lens = [5, 32, 40, 64, 70]
    res, _, _ = run_loop(make_prompts(lens), stop_rate=0.3, block_cache=True)
    checked = 0
    for row, st, n in zip(res.rows, res.stats, lens, strict=True):
        if row.stopped_by != "stop_token":
            continue
        stop_pos = len(row.output_ids) - 1
        assert st.nfe_by_role["commit"] == stop_pos // 32 - n // 32, f"len {n}"
        checked += 1
    assert checked >= 2
