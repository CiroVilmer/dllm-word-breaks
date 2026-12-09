"""`decode_rows="active"` (compacted denoise forwards) against `"all"` on the tiny random-weight
Nemotron-Labs-Diffusion built from the REAL remote code of the pinned revision (CPU, fp32): the
same rows (tokens, output ids, counters, the full step records minus timings), with at least one
denoise forward on a strict, non-consecutive subset of rows with different left pads; with a LoRA
adapter; with `finished_rows="drop"`, also after a drop shifted the batch indices; AR mode refuses
it; `batch.cache` and the batch key-padding mask are untouched by a compacted forward; the lazy
cache view returns the eager gather's tensors, is a view for contiguous rows, and gathers only on
read.

Exact equality across batch compositions is what `test_nemotron_tiny_batch.py` already pins for
B = 4 vs B = 1 in fp32 on CPU (tokens and traces equal); these tests rely on the same property.
Skipped when the config and code files of the pinned revision are not in the local HF cache.
"""

import dataclasses

import pytest
import torch

from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.models import nemotron_batch as NB
from dllm_planners.models.nemotron import BLOCK
from dllm_planners.models.nemotron_attention import KEY_PADDING_ATTR
from dllm_planners.models.nemotron_batch import decode_batch_nemotron
from tests.oracle.test_nemotron_tiny_batch import StopAt, rand_prompt
from tests.support.tiny_nemotron import tiny_base, with_lora

MAX_NEW = 64  # two blocks
ROLES = ("prefill", "decode", "commit")
# different lengths, so different left pads. With PARD at tau = 0.5 on the tiny model the rows of
# lengths 40 and 33 need 32 denoise forwards for two blocks and the others 2-3 (seed 11; at
# tau = 0.9 every row needs one forward per mask, so no row ever waits): the slow rows sit at
# batch indices 0 and 2, so compacted forwards run on non-consecutive rows
LENGTHS = (40, 7, 33, 19, 60, 12)


@pytest.fixture(scope="module")
def tiny():
    return tiny_base()


def pard():
    return build_planner("threshold-prefix", tau=0.5)


def roles(counters):
    return {r: counters.nfe_by_role.get(r, 0) for r in ROLES}


# StopAt's stop logit is `logits.max() + 50`, which depends on the fed rows, so for a StopAt model
# the logit-derived record fields (not the tokens, not the schedule) differ between policies
LOGIT_FIELDS = ("entropy", "top_p", "conf", "chosen_conf")


def step_records(result, *, reduced=False):
    """`dataclasses.asdict` of every step record, minus the `t_*` cost keys (wall clocks). With
    `reduced=True` also minus `LOGIT_FIELDS` (only for the `StopAt` wrapper, see above)."""
    out = []
    for s in result.steps:
        d = dataclasses.asdict(s)
        d["cost"] = {k: v for k, v in d["cost"].items() if not k.startswith("t_")}
        if reduced:
            for k in LOGIT_FIELDS:
                d.pop(k)
        out.append(d)
    return out


def assert_same_rows(a, b, *, reduced=False):
    assert len(a.rows) == len(b.rows)
    for ra, rb, sa, sb in zip(a.rows, b.rows, a.stats, b.stats, strict=True):
        assert ra.tokens.tolist() == rb.tokens.tolist()
        assert ra.output_ids == rb.output_ids
        assert ra.stopped_by == rb.stopped_by
        assert roles(ra.counters) == roles(rb.counters)
        assert ra.counters.tokens_processed == rb.counters.tokens_processed
        assert step_records(ra, reduced=reduced) == step_records(rb, reduced=reduced)
        assert sa.nfe_by_role == sb.nfe_by_role
        assert sa.row_active_fwd == sb.row_active_fwd
        assert sa.batch_fwd == sb.batch_fwd
    assert a.batch_fwd == b.batch_fwd


class FedRecorder:
    """Wraps `_denoise_logits`: records each denoise forward's fed rows (batch indices) and live
    batch size, checks the model saw exactly `len(fed)` rows, and that a compacted forward leaves
    `batch.cache` (same tensors, same values) and the batch key-padding mask untouched."""

    def __init__(self, monkeypatch, model):
        self.calls: list[tuple[list[int], int]] = []
        self.alive: list[list[int]] = []
        self.compacted_checked = 0
        real = NB._denoise_logits
        attns = [layer.self_attn for layer in model.encoder.layers]

        def spy(model_, batch, bs, be, fed):
            live = batch.x.shape[0]
            before = None
            if len(fed) < live:
                before = [
                    (layer.keys, layer.values, layer.keys.clone(), layer.values.clone())
                    for layer in batch.cache.layers
                ]
                keep_before = getattr(attns[0], KEY_PADDING_ATTR, None)
            logits = real(model_, batch, bs, be, fed)
            assert logits.shape[0] == len(fed)
            if before is not None:
                assert len(batch.cache.layers) == len(before)
                for layer, (k, v, k0, v0) in zip(batch.cache.layers, before, strict=True):
                    assert layer.keys is k and layer.values is v
                    assert torch.equal(layer.keys, k0) and torch.equal(layer.values, v0)
                    assert layer.keys.shape[0] == live and layer.keys.shape[-2] == bs
                for attn in attns:
                    assert getattr(attn, KEY_PADDING_ATTR, None) is keep_before
                self.compacted_checked += 1
            self.calls.append((list(fed), live))
            self.alive.append(list(batch.alive))
            return logits

        monkeypatch.setattr(NB, "_denoise_logits", spy)

    def compacted(self):
        return [(fed, live) for fed, live in self.calls if len(fed) < live]

    def after_a_drop(self, total):
        """Compacted forwards that ran when a drop had already shifted the batch indices."""
        return [
            (fed, alive)
            for (fed, live), alive in zip(self.calls, self.alive, strict=True)
            if len(fed) < live and alive != list(range(total))
        ]

    def non_consecutive(self):
        return [fed for fed, _ in self.compacted() if fed != list(range(fed[0], fed[-1] + 1))]


def model_batch_sizes(model):
    """Forward pre-hook on the bare model: the input batch size of every denoise forward."""
    sizes: list[int] = []

    def hook(_module, args, kwargs):
        if model.encoder.layers[0].self_attn.diffusion_lm:
            ids = args[0] if args else kwargs["input_ids"]
            sizes.append(int(ids.shape[0]))

    return sizes, model.register_forward_pre_hook(hook, with_kwargs=True)


def run(model, prompts, max_new=MAX_NEW, **kw):
    return decode_batch_nemotron(model, prompts, max_new, mode="diffusion", planner=pard(), **kw)


def test_active_equals_all_and_compacts_non_consecutive_rows(tiny, monkeypatch):
    prompts = [rand_prompt(n, seed=11) for n in LENGTHS]
    ref = run(tiny, prompts)
    rec = FedRecorder(monkeypatch, tiny)
    sizes, handle = model_batch_sizes(tiny)
    try:
        ours = run(tiny, prompts, decode_rows="active")
    finally:
        handle.remove()
    assert_same_rows(ours, ref)
    # the model saw exactly the fed rows, forward by forward
    assert sizes == [len(fed) for fed, _ in rec.calls]
    assert rec.compacted(), "no denoise forward ran on a strict subset of rows"
    assert rec.non_consecutive(), "no compacted forward ran on non-consecutive rows"
    assert rec.compacted_checked == len(rec.compacted())
    # presence counts only fed forwards: never above "all", lower for some row
    pairs = list(zip(ours.stats, ref.stats, strict=True))
    assert all(a.row_present_fwd <= b.row_present_fwd for a, b in pairs)
    assert any(a.row_present_fwd < b.row_present_fwd for a, b in pairs)


def test_active_equals_all_with_a_lora_adapter(monkeypatch):
    _, bare = with_lora()
    prompts = [rand_prompt(n, seed=11) for n in LENGTHS]
    ref = run(bare, prompts)
    rec = FedRecorder(monkeypatch, bare)
    ours = run(bare, prompts, decode_rows="active")
    assert_same_rows(ours, ref)
    assert rec.non_consecutive(), "no compacted forward ran on non-consecutive rows"
    base = run(tiny_base(), prompts)  # the adapter does change the rows (it is really applied)
    assert any(a.output_ids != b.output_ids for a, b in zip(ref.rows, base.rows, strict=True))


@pytest.mark.parametrize("finished_rows", ["keep", "drop"])
def test_active_equals_all_with_rows_that_stop_early(tiny, monkeypatch, finished_rows):
    """Rows that stop (from a commit and mid-block, `StopAt`) under keep and drop: done rows are
    inactive too, so compaction also skips them under keep. Reduced step records, see
    `LOGIT_FIELDS`."""
    model = StopAt(tiny, mid=50, seed=39)
    prompts = [rand_prompt(n, seed=5) for n in (7, 19, 40, 33, 60)]
    ref = run(model, prompts, finished_rows=finished_rows)
    rec = FedRecorder(monkeypatch, tiny)
    ours = run(model, prompts, finished_rows=finished_rows, decode_rows="active")
    assert_same_rows(ours, ref, reduced=True)
    assert ours.finished_rows == finished_rows
    assert rec.compacted()
    assert any(r.stopped_by == "stop_token" for r in ours.rows)


def test_active_equals_all_after_a_drop_shifts_the_batch_indices(tiny, monkeypatch):
    """Four blocks of a longer decode with `finished_rows="drop"`: rows leave the batch, so later
    compacted forwards select rows of a batch whose indices no longer are the input order
    (`batch.alive != range(B)`). With these lengths the compacted sets after a drop are single
    rows (fed = [1] of alive = [1, 3, 4, 5], then of [1, 4, 5]); non-consecutive sets are covered
    without a drop by the first test. Reduced step records, see `LOGIT_FIELDS`."""
    model = StopAt(tiny, mid=50, seed=39)
    prompts = [rand_prompt(n, seed=5) for n in (40, 60, 33, 12, 70, 55, 25)]
    ref = run(model, prompts, max_new=96, finished_rows="drop")
    rec = FedRecorder(monkeypatch, tiny)
    ours = run(model, prompts, max_new=96, finished_rows="drop", decode_rows="active")
    assert_same_rows(ours, ref, reduced=True)
    assert rec.compacted_checked == len(rec.compacted())
    shifted = rec.after_a_drop(len(prompts))
    assert shifted, "no compacted forward ran after a drop shifted the batch indices"
    assert all(len(alive) < len(prompts) for _, alive in shifted)
    assert any(r.stopped_by == "stop_token" for r in ours.rows)


def test_ar_mode_refuses_active_and_unknown_values_raise(tiny):
    prompts = [rand_prompt(9), rand_prompt(14)]
    with pytest.raises(ValueError, match="decode_rows"):
        decode_batch_nemotron(tiny, prompts, BLOCK, mode="ar", decode_rows="active")
    with pytest.raises(ValueError, match="decode_rows"):
        decode_batch_nemotron(
            tiny, prompts, BLOCK, mode="diffusion", planner=pard(), decode_rows="some"
        )
    decode_batch_nemotron(tiny, prompts, BLOCK, mode="ar", decode_rows="all")  # the default


def make_cache(layers=3, rows=5):
    from transformers import DynamicCache

    gen = torch.Generator().manual_seed(0)
    cache = DynamicCache()
    for layer_idx in range(layers):
        k = torch.randn(rows, 2, 7, 4, generator=gen)
        cache.update(k, k + 1.0, layer_idx)
    return cache


def storage_ptr(t):
    return t.untyped_storage().data_ptr()


def test_rows_cache_returns_the_eager_gather_without_touching_the_source():
    cache = make_cache()
    snapshot = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
    ptrs = [(layer.keys.data_ptr(), layer.values.data_ptr()) for layer in cache.layers]
    for fed in ([1, 2, 3], [0, 2, 4], [3], [0, 1, 2, 3, 4]):
        sub = NB._RowsCache(cache, fed)
        assert len(sub.layers) == len(cache.layers)
        assert sub.get_seq_length() == cache.get_seq_length() == 7
        assert sub.get_seq_length(2) == cache.get_seq_length(2)
        for new, old in zip(sub.layers, cache.layers, strict=True):
            assert new.get_seq_length() == 7
            assert torch.equal(new.keys, old.keys[fed]) and torch.equal(new.values, old.values[fed])
    for layer, (k, v), (pk, pv) in zip(cache.layers, snapshot, ptrs, strict=True):
        assert layer.keys.data_ptr() == pk and layer.values.data_ptr() == pv
        assert layer.keys.shape[0] == 5
        assert torch.equal(layer.keys, k) and torch.equal(layer.values, v)
    with pytest.raises(AttributeError):  # nothing beyond the read path exists on the view
        NB._RowsCache(cache, [0]).update(None, None, 0)


def test_rows_cache_contiguous_rows_are_views_and_others_are_copies():
    cache = make_cache()
    for fed in ([1, 2, 3], [3], [0, 1, 2, 3, 4]):
        sub = NB._RowsCache(cache, fed)
        for new, old in zip(sub.layers, cache.layers, strict=True):
            for got, src in ((new.keys, old.keys), (new.values, old.values)):
                assert storage_ptr(got) == storage_ptr(src)  # same storage: no copy
                assert got.data_ptr() == src[fed[0]].data_ptr()  # at the first fed row
    for fed in ([0, 2, 4], [1, 3]):
        sub = NB._RowsCache(cache, fed)
        for new, old in zip(sub.layers, cache.layers, strict=True):
            assert storage_ptr(new.keys) != storage_ptr(old.keys)
            assert storage_ptr(new.values) != storage_ptr(old.values)


def test_rows_cache_gathers_a_layer_only_when_it_is_read():
    """A fake source counts reads: building the view reads no tensor, each `.keys`/`.values` read
    gathers once, and the view keeps no gathered tensor alive (it holds none)."""

    class CountingLayer:
        def __init__(self, t):
            self.t, self.reads = t, 0

        @property
        def keys(self):
            self.reads += 1
            return self.t

        @property
        def values(self):
            self.reads += 1
            return self.t + 1.0

        def get_seq_length(self):
            return self.t.shape[-2]

    class FakeCache:
        def __init__(self, layers):
            self.layers = layers

        def get_seq_length(self, layer_idx=0):
            return self.layers[layer_idx].get_seq_length()

    src = [CountingLayer(torch.randn(4, 2, 5, 3)) for _ in range(3)]
    # the device lookup in the constructor reads layer 0 once, for non-contiguous rows only
    view = NB._RowsCache(FakeCache(src), [0, 2])
    assert [layer.reads for layer in src] == [1, 0, 0]
    got = view.layers[1].keys
    assert [layer.reads for layer in src] == [1, 1, 0]
    assert torch.equal(got, src[1].t[[0, 2]])
    assert view.get_seq_length() == 5
    assert all(not hasattr(layer, "__dict__") for layer in view.layers)  # __slots__: holds nothing


def test_only_rows_restores_the_batch_mask_when_the_forward_raises():
    seen: list[torch.Tensor] = []
    x = torch.zeros(3, 6, dtype=torch.long)
    keep = torch.tensor([[False] * k + [True] * (6 - k) for k in (0, 2, 1)])
    batch = NB._Batch(x, keep, seen.append)
    idx = torch.tensor([0, 2])
    with pytest.raises(RuntimeError, match="boom"), batch.only_rows(idx):
        assert torch.equal(seen[-1], keep[idx])
        raise RuntimeError("boom")
    assert torch.equal(seen[-1], keep) and torch.equal(batch.keep, keep)


def test_only_rows_restore_uses_the_cached_all_true_flag_and_follows_a_drop():
    seen: list = []
    x = torch.zeros(3, 6, dtype=torch.long)
    idx = torch.tensor([0, 2])
    # no padding anywhere: the restore passes None (what the setter turns an all-True mask into)
    batch = NB._Batch(x, torch.ones(3, 6, dtype=torch.bool), seen.append)
    with batch.only_rows(idx):
        pass
    assert seen[-1] is None and seen[-2] is not None  # the subset's mask went in, then None
    # padding on rows 1 and 2: the restore passes the batch's mask; after dropping both padded
    # rows (row 0 is unpadded) the cached flag follows and the restore passes None again
    keep = torch.tensor([[True] * 6, [False] * 2 + [True] * 4, [False] + [True] * 5])
    batch = NB._Batch(x, keep, seen.append)
    with batch.only_rows(idx):
        pass
    assert seen[-1] is keep
    batch.drop([False, True, True])
    with batch.only_rows(torch.tensor([0])):
        pass
    assert seen[-1] is None


def test_the_batch_reads_keep_all_on_the_host_once_at_init_and_after_a_drop(monkeypatch):
    reads = []
    real_all = torch.Tensor.all

    def counting_all(self, *args, **kwargs):
        reads.append(tuple(self.shape))
        return real_all(self, *args, **kwargs)

    seen: list = []
    x = torch.zeros(3, 6, dtype=torch.long)
    monkeypatch.setattr(torch.Tensor, "all", counting_all)
    # no padding: one read, and the mask goes in resolved (None), so a setter that reduces
    # again (the real one) has nothing left to read
    batch = NB._Batch(x, torch.ones(3, 6, dtype=torch.bool), seen.append)
    assert reads == [(3, 6)] and seen == [None]
    # padding on rows 1 and 2; dropping them leaves an all-True mask: one read, None installed
    keep = torch.tensor([[True] * 6, [False] * 2 + [True] * 4, [False] + [True] * 5])
    reads.clear()
    seen.clear()
    batch = NB._Batch(x, keep, seen.append)
    assert reads == [(3, 6)] and seen == [keep] and not batch._keep_all
    reads.clear()
    batch.drop([False, True, True])
    assert reads == [(1, 6)] and seen[-1] is None and batch._keep_all


def test_rows_cache_reuses_the_callers_index_tensor_for_a_gather():
    cache = make_cache()
    idx = torch.tensor([0, 2, 4])
    sub = NB._RowsCache(cache, [0, 2, 4], idx)
    assert all(layer._rows is idx for layer in sub.layers)
    for new, old in zip(sub.layers, cache.layers, strict=True):
        assert torch.equal(new.keys, old.keys[[0, 2, 4]])
    contiguous = NB._RowsCache(cache, [1, 2], torch.tensor([1, 2]))
    assert all(isinstance(layer._rows, slice) for layer in contiguous.layers)  # still a view
