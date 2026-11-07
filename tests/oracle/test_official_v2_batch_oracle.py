"""The batch stub models the cache semantics, and the verbatim official batch_sample runs on it."""

import re
from pathlib import Path

import pytest
import torch

from tests.support.official_v2_batch import official_batch_sample
from tests.support.stub_v2_batch import StubBatchCache, StubV2BatchModel

MASK, STOP, PAD = 63, 62, 61
SOURCE = Path(__file__).resolve().parents[1] / "support" / "official_v2_batch.py"


def block_forward(model, ids, prefix, **kw):
    return model.forward(
        input_ids=ids, use_cache=True, past_key_values=prefix, update_past_key_values=False, **kw
    )


def test_stub_partial_forward_sees_stale_block_snapshot():
    model = StubV2BatchModel()
    prefix = model.forward(
        input_ids=torch.arange(32).unsqueeze(0), use_cache=True, update_past_key_values=True
    ).past_key_values
    block = torch.full((1, 32), MASK)
    full = block_forward(model, block, prefix, use_block_cache=True)
    cache = full.block_past_key_values
    assert cache.rows[0] == [MASK] * 32

    def partial(cur, cache_):
        return block_forward(
            model,
            cur[:, 8:16],
            prefix,
            use_block_cache=True,
            block_past_key_values=cache_,
            replace_position=8,
        )

    cur = block.clone()
    cur[0, 8:16] = 5
    cur[0, 16:32] = 7  # current tokens beyond the fed window must NOT matter
    a = partial(cur, cache).logits
    assert cache.rows[0][8:16] == [5] * 8 and cache.rows[0][16:] == [MASK] * 16
    # a snapshot with different [16:32) gives different logits: they depend on the snapshot
    other = block_forward(model, torch.full((1, 32), 9), prefix, use_block_cache=True)
    b = partial(cur, other.block_past_key_values).logits
    assert not torch.equal(a, b)
    # same snapshot, same fed ids -> same logits whatever the current tokens at [16:32)
    again = block_forward(model, block, prefix, use_block_cache=True)
    cur2 = cur.clone()
    cur2[0, 16:32] = 3
    assert torch.equal(a, partial(cur2, again.block_past_key_values).logits)
    assert model.calls["partial"] == 3
    assert model.calls["full"] == 3
    assert model.calls["prefill"] == 1


def test_stub_rows_are_independent():
    model = StubV2BatchModel(seed=3)
    ids = torch.randint(0, 50, (3, 40))
    pre = ids[:, :32]
    batched = model.forward(input_ids=pre, use_cache=True, update_past_key_values=True)
    out = block_forward(model, ids[:, 32:], batched.past_key_values).logits
    for r in range(3):
        solo = model.forward(input_ids=pre[r : r + 1], use_cache=True, update_past_key_values=True)
        alone = block_forward(model, ids[r : r + 1, 32:], solo.past_key_values).logits
        assert torch.equal(out[r : r + 1], alone)
    keep = block_forward(model, ids[:, 32:], batched.past_key_values, logits_to_keep=1).logits
    assert keep.shape == (3, 1, 64)
    assert torch.equal(keep, out[:, -1:])


def test_stub_batch_select_indices_drops_rows():
    cache = StubBatchCache([[1, 2], [3, 4], [5, 6]])
    cache.batch_select_indices(torch.tensor([True, False, True]))
    assert cache.rows == [[1, 2], [5, 6]]
    assert len(cache) == 2
    cache.batch_select_indices(torch.tensor([1]))
    assert cache.rows == [[5, 6]]
    assert cache.get_seq_length() == 2


@pytest.mark.parametrize("use_block_cache", [True, False])
def test_oracle_runs_on_stub_mixed_lengths(use_block_cache, monkeypatch):
    selects = []
    orig = StubBatchCache.batch_select_indices

    def spy(self, indices):
        selects.append(torch.as_tensor(indices).clone())
        return orig(self, indices)

    monkeypatch.setattr(StubBatchCache, "batch_select_indices", spy)
    lengths = [5, 32, 40, 64, 70]
    model = StubV2BatchModel(seed=1, stop_rate=0.15)
    ids = torch.full(
        (len(lengths), max(lengths)), MASK, dtype=torch.long
    )  # caller pads with mask_id
    gen = torch.Generator().manual_seed(0)
    for r, n in enumerate(lengths):
        ids[r, :n] = torch.randint(0, 50, (n,), generator=gen)
    out = official_batch_sample(
        model,
        ids,
        torch.tensor(lengths),
        min(lengths),
        mask_id=MASK,
        stop_token=STOP,
        pad_token_id=PAD,
        max_new_tokens=96,
        threshold=0.9,
        use_block_cache=use_block_cache,
    )
    assert sorted(out) == list(range(len(lengths)))
    # rows really finish in different blocks: some removal keeps a strict subset of rows
    assert any(0 < int(m.sum()) < len(m) for m in selects), "no staggered row removal happened"
    assert len({len(out[r]) for r in out}) > 1
    assert any(STOP in out[r][lengths[r] :].tolist() for r in out)
    for r, n in enumerate(lengths):
        row = out[r].tolist()
        assert row[:n] == ids[r, :n].tolist()
        tail = row[n:]
        if STOP in tail:
            first = tail.index(STOP)
            assert all(t == PAD for t in tail[first + 1 :])
    if use_block_cache:
        assert model.calls["partial"] > 0
    else:
        assert model.calls["partial"] == 0


def test_oracle_patch_markers_present():
    src = SOURCE.read_text(encoding="utf-8")
    assert "Apache-2.0" in src
    patch_lines = [line for line in src.splitlines() if "# PATCH:" in line]
    assert any("batch_select_indices(~finished_flag)" in line for line in patch_lines)
    for line in patch_lines:
        assert re.search(r"key_cache/value_cache", line), f"PATCH with a disallowed reason: {line}"
