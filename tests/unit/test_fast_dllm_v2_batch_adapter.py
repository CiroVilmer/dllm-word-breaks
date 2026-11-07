"""Unit tests for the batched Fast-dLLM v2 adapter primitives, on the CPU batch stub."""

import pytest
import torch

from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from tests.support.stub_v2_batch import StubV2BatchModel

BLOCK = 32


def _adapter(**kw):
    stub = StubV2BatchModel()
    ad = FastDLLMv2BatchAdapter(
        stub, mask_id=stub.mask_id, stop_id=stub.stop_id, pad_id=stub.pad_id, **kw
    )
    return stub, ad


def _prompt(b=2, p=64):
    return torch.randint(0, 50, (b, p))


def _block(b=2):
    x = torch.randint(0, 50, (b, BLOCK))
    x[:, 8:] = 63
    return x


def test_spec_name():
    _, ad = _adapter()
    assert ad.spec.name == "fast-dllm-v2"
    assert ad.spec.native_block == BLOCK


def test_forward_full_shifts_logits():
    stub, ad = _adapter()
    cache, _ = ad.prefill(_prompt(), min_len=64)
    x = _block()
    logits, bc = ad.forward_full(x, cache)
    raw = stub.forward(
        input_ids=x, use_cache=True, past_key_values=cache, update_past_key_values=False
    ).logits
    assert logits.shape == raw.shape
    assert torch.equal(logits[:, 0], raw[:, 0])
    assert torch.equal(logits[:, 1:], raw[:, :-1])
    assert bc is not None


def test_forward_full_without_block_cache_returns_none():
    _, ad = _adapter(block_cache=False)
    cache, _ = ad.prefill(_prompt(), min_len=64)
    _, bc = ad.forward_full(_block(), cache)
    assert bc is None
    with pytest.raises(ValueError):
        ad.forward_partial(_block()[:, :8], cache, None, 0)


def test_forward_partial_writes_block_cache_in_place():
    stub, ad = _adapter()
    cache, _ = ad.prefill(_prompt(), min_len=64)
    x = _block()
    _, bc = ad.forward_full(x, cache)
    sub = torch.randint(0, 50, (2, 8))
    logits = ad.forward_partial(sub, cache, bc, 8)
    assert logits.shape == (2, 8, stub.vocab)
    for r in range(2):
        assert bc.rows[r][8:16] == sub[r].tolist()
        assert bc.rows[r][:8] == x[r, :8].tolist()
    assert stub.calls["partial"] == 1
    raw = stub.forward(
        input_ids=sub,
        use_cache=True,
        past_key_values=cache,
        update_past_key_values=False,
        use_block_cache=True,
        block_past_key_values=bc,
        replace_position=8,
    ).logits
    assert torch.equal(logits[:, 0], raw[:, 0])
    assert torch.equal(logits[:, 1:], raw[:, :-1])


def test_prefill_uses_logits_to_keep_one():
    stub, ad = _adapter()
    seen = {}
    orig = stub.forward

    def spy(*a, **kw):
        seen.update(kw)
        return orig(*a, **kw)

    stub.forward = spy
    ids = _prompt(2, 64)
    cache, nxt = ad.prefill(ids, min_len=64)
    assert seen["logits_to_keep"] == 1
    assert seen["update_past_key_values"] is True and seen["block_size"] == BLOCK
    assert cache.get_seq_length() == 64
    assert nxt.shape == (2,)
    full = orig(input_ids=ids, use_cache=True, update_past_key_values=True).logits
    assert torch.equal(nxt, full[:, -1].argmax(-1))


def test_prefill_min_len_is_required():
    _, ad = _adapter()
    with pytest.raises(TypeError):
        ad.prefill(_prompt(2, 64))


def test_prefill_token_only_when_min_len_multiple_of_block():
    """gf:47: the prefill argmax is a token only when min_len % 32 == 0."""
    _, ad = _adapter()
    cache, nxt = ad.prefill(_prompt(2, 70), min_len=70)
    assert cache.get_seq_length() == 64
    assert nxt is None


def test_prefill_none_when_min_len_le_block():
    stub, ad = _adapter()
    assert ad.prefill(_prompt(2, 32), min_len=32) == (None, None)
    assert ad.prefill(_prompt(2, 70), min_len=20) == (None, None)
    assert sum(stub.calls.values()) == 0


def test_prefill_min_len_overrides_prefix_length():
    _, ad = _adapter()
    cache, _ = ad.prefill(_prompt(2, 100), min_len=70)
    assert cache.get_seq_length() == 64


def test_suppress_stop_masks_stop_logit():
    stub = StubV2BatchModel(stop_rate=1.0)
    ad = FastDLLMv2BatchAdapter(stub, mask_id=63, stop_id=62, pad_id=61, suppress_stop=True)
    cache, _ = ad.prefill(_prompt(), min_len=64)
    x = _block()
    full, bc = ad.forward_full(x, cache)
    part = ad.forward_partial(x[:, 8:16], cache, bc, 8)
    assert torch.isinf(full[..., 62]).all() and (full[..., 62] < 0).all()
    assert torch.isinf(part[..., 62]).all()
    _, nxt = ad.commit(x, cache)
    assert (nxt != 62).all()
    _, ad2 = _adapter()
    plain, _ = ad2.forward_full(x, cache)
    assert torch.isfinite(plain[..., 62]).all()


def test_commit_updates_cache_and_returns_argmax():
    stub, ad = _adapter()
    cache, _ = ad.prefill(_prompt(), min_len=64)
    x = _block()
    x[:] = torch.randint(0, 50, x.shape)
    cache, nxt = ad.commit(x, cache)
    assert cache.get_seq_length() == 64 + BLOCK
    assert nxt.shape == (2,)
    assert stub.calls["commit"] == 1


def test_commit_without_cache_creates_one():
    _, ad = _adapter()
    x = torch.randint(0, 50, (2, BLOCK))
    cache, nxt = ad.commit(x, None)
    assert cache.get_seq_length() == BLOCK
    assert nxt.shape == (2,)


def test_select_rows_keeps_order():
    _, ad = _adapter()
    ids = _prompt(3, 64)
    cache, _ = ad.prefill(ids, min_len=64)
    out = ad.select_rows(cache, torch.tensor([True, False, True]))
    assert out is cache
    assert cache.rows == [ids[0].tolist(), ids[2].tolist()]
