"""Check a: `decode_batch` (vectorized threshold, `drop`) equals the official `batch_sample`
token for token on the batch stub, and its per-row forward counters are what the loop did."""

import sys
from collections import Counter

import pytest
import torch

from dllm_planners.decoding.batch_loop import decode_batch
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
        assert list(row.output_ids) == expected[r], f"row {r} (len {n})"
        gen = list(row.output_ids[n:])
        assert len(gen) <= MNT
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
    res, model, _ = run_loop(prompts, stop_rate=1.0, block_cache=True)
    assert len(res.rows) == 2
    for r, p in enumerate(prompts):
        assert list(res.rows[r].output_ids) == p.tolist() + [STOP] == expected[r]
        assert res.rows[r].stopped_by == "stop_token"
        assert res.stats[r].nfe_by_role["commit"] == 0
        assert res.stats[r].nfe_by_role["prefill"] == 0
    assert model.calls["commit"] == 0 and model.calls["prefill"] == 0


class RecordingAdapter(FastDLLMv2BatchAdapter):
    """Records, per original row, the decode forwards in which the row had a mask in the active
    sub-block. Row identity is followed through `select_rows`."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rows: list[int] | None = None
        self.full = Counter()
        self.partial = Counter()
        self.present_decode = Counter()

    def _ensure_rows(self, b):
        if self.rows is None:
            self.rows = list(range(b))
        assert len(self.rows) == b

    def forward_full(self, x_block, cache):
        b = x_block.shape[0]
        self._ensure_rows(b)
        sub = (x_block == self.mask_id).view(b, BLOCK // SUB, SUB).any(-1)  # [b, n_sub]
        first = int(sub.any(0).nonzero()[0, 0])  # the loop only leaves mask-free sub-blocks
        for i, orig in enumerate(self.rows):
            self.present_decode[orig] += 1
            if sub[i, first]:
                self.full[orig] += 1
        return super().forward_full(x_block, cache)

    def forward_partial(self, x_sub, cache, block_cache, replace_position):
        self._ensure_rows(x_sub.shape[0])
        has = (x_sub == self.mask_id).any(-1)
        for i, orig in enumerate(self.rows):
            self.present_decode[orig] += 1
            if has[i]:
                self.partial[orig] += 1
        return super().forward_partial(x_sub, cache, block_cache, replace_position)

    def commit(self, x_block, cache):
        self._ensure_rows(x_block.shape[0])
        return super().commit(x_block, cache)

    def select_rows(self, cache, keep):
        self.rows = [r for r, k in zip(self.rows, keep.tolist(), strict=True) if k]
        return FastDLLMv2BatchAdapter.select_rows(cache, keep)


@pytest.mark.parametrize("block_cache", [True, False])
def test_row_active_fwd_bruteforce(block_cache):
    lens = [5, 32, 40, 64, 70]
    res, _, ad = run_loop(
        make_prompts(lens), stop_rate=0.3, block_cache=block_cache, adapter_cls=RecordingAdapter
    )
    for r in range(len(lens)):
        st = res.stats[r]
        assert st.row_full_fwd == ad.full[r], f"row {r}"
        assert st.row_partial_fwd == ad.partial[r], f"row {r}"
        assert st.row_active_fwd == ad.full[r] + ad.partial[r]
    # non-vacuous: some row sat in the batch without a mask in the active sub-block
    assert any(res.stats[r].row_active_fwd < ad.present_decode[r] for r in range(len(lens)))
    # non-vacuous: some row was dropped before the end
    assert any(st.row_present_fwd < res.batch_fwd for st in res.stats)
