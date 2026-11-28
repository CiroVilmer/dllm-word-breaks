"""Left-padding pieces of the Nemotron batch decoder that need no model: the length buckets, the
attention function's masks (on random tensors against an explicit reference) and its
registration in transformers' attention registry."""

from types import SimpleNamespace

import pytest
import torch

from dllm_planners.models.nemotron_attention import (
    KEY_PADDING_ATTR,
    PADDED_ATTENTION,
    padded_attention,
    padded_sdpa_attention,
    register_padded_attention,
)
from dllm_planners.models.nemotron_batch import bucket_by_length, row_positions


def test_bucket_by_length_groups_equal_lengths():
    assert bucket_by_length([[1] * 5, [1] * 7, [1] * 5], batch=16) == [[0, 2], [1]]


def test_bucket_by_length_chunks_to_the_batch_size():
    prompts = [[1] * 3] * 5 + [[1] * 4]
    assert bucket_by_length(prompts, batch=2) == [[0, 1], [2, 3], [4], [5]]


def test_bucket_by_length_refuses_a_bad_batch():
    with pytest.raises(ValueError):
        bucket_by_length([[1]], batch=0)


def test_row_positions_restart_at_each_rows_first_real_token():
    keep = torch.tensor([[False, False, True, True, True], [True, True, True, True, True]])
    assert row_positions(keep).tolist() == [[0, 0, 0, 1, 2], [0, 1, 2, 3, 4]]


def _qkv(b=2, h=4, kvh=2, q=3, k=7, d=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return (
        torch.randn(b, h, q, d, generator=gen),
        torch.randn(b, kvh, k, d, generator=gen),
        torch.randn(b, kvh, k, d, generator=gen),
    )


def _module(keep=None):
    module = SimpleNamespace(num_key_value_groups=2, is_causal=True)
    setattr(module, KEY_PADDING_ATTR, keep)
    return module


def _reference(query, key, value, allowed):
    """Plain softmax attention with an explicit [B, Q, K] allowed matrix (GQA by repeat)."""
    key = key.repeat_interleave(2, dim=1)
    value = value.repeat_interleave(2, dim=1)
    scores = query @ key.transpose(-1, -2) / query.shape[-1] ** 0.5
    scores = scores.masked_fill(~allowed[:, None], float("-inf"))
    return (scores.softmax(-1) @ value).transpose(1, 2)


KEEP = torch.tensor(
    [
        [False, False, True, True, True, True, True, True],
        [True, True, True, True, True, True, True, True],
    ]
)


def test_bidirectional_branch_masks_only_the_padded_keys():
    q, k, v = _qkv()
    out, _ = padded_sdpa_attention(_module(KEEP), q, k, v, None, is_causal=False)
    allowed = KEEP[:, None, :7].expand(2, 3, 7)
    assert torch.allclose(out, _reference(q, k, v, allowed), atol=1e-5)


def test_causal_branch_is_causal_over_the_cache_layout_and_masks_padding():
    q, k, v = _qkv()
    out, _ = padded_sdpa_attention(_module(KEEP), q, k, v, None)
    qpos = torch.arange(3)[:, None] + 7 - 3  # the queries are the last 3 of the 7 keys
    causal = torch.arange(7)[None, :] <= qpos
    allowed = causal[None] & KEEP[:, None, :7]
    assert torch.allclose(out, _reference(q, k, v, allowed), atol=1e-5)


def test_causal_branch_combines_a_passed_4d_mask():
    q, k, v = _qkv()
    passed = torch.ones(2, 1, 3, 7, dtype=torch.bool)
    passed[:, :, :, 4] = False  # the caller hides key 4
    out, _ = padded_sdpa_attention(_module(KEEP), q, k, v, passed)
    qpos = torch.arange(3)[:, None] + 4
    allowed = (torch.arange(7)[None, :] <= qpos)[None] & KEEP[:, None, :7] & passed[:, 0]
    assert torch.allclose(out, _reference(q, k, v, allowed), atol=1e-5)


def test_a_padded_query_attends_to_itself_so_no_row_is_nan():
    """A causal prefill over a left-padded row: the pad queries see no real key before them; they
    are allowed their own key so the softmax is finite (their output is never read)."""
    q, k, v = _qkv(q=7, k=7)
    out, _ = padded_sdpa_attention(_module(KEEP), q, k, v, None)
    assert torch.isfinite(out).all()
    real = _reference(
        q[:, :, 2:],
        k,
        v,
        ((torch.arange(7)[None, :] <= torch.arange(2, 7)[:, None])[None] & KEEP[:, None, :7]),
    )
    assert torch.allclose(out[0, 2:], real[0], atol=1e-5)


def test_without_padding_it_is_the_stock_sdpa_function():
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    q, k, v = _qkv(q=7, k=7)
    ours, _ = padded_sdpa_attention(_module(None), q, k, v, None, scaling=0.3)
    stock, _ = sdpa_attention_forward(_module(None), q, k, v, None, scaling=0.3)
    assert torch.equal(ours, stock)


def test_without_padding_a_cached_causal_pass_is_still_causal_bottom_right():
    """No mask on the module, 3 queries over 7 keys (a commit over the cache): SDPA's own
    `is_causal` would align top-left, so the function builds the mask itself."""
    q, k, v = _qkv()
    out, _ = padded_sdpa_attention(_module(None), q, k, v, None)
    causal = torch.arange(7)[None, :] <= torch.arange(4, 7)[:, None]
    assert torch.allclose(out, _reference(q, k, v, causal[None].expand(2, 3, 7)), atol=1e-5)


def test_registration_puts_the_function_in_the_attention_registry():
    from transformers import AttentionInterface
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    name = register_padded_attention()
    assert name == PADDED_ATTENTION
    assert AttentionInterface()[name] is padded_sdpa_attention
    assert ALL_ATTENTION_FUNCTIONS[name] is padded_sdpa_attention


def test_padded_attention_sets_and_restores_the_implementation_and_the_mask():
    configs = [SimpleNamespace(_attn_implementation="sdpa") for _ in range(2)]
    attns = [SimpleNamespace(config=configs[1]) for _ in range(2)]
    model = SimpleNamespace(
        config=configs[0],
        encoder=SimpleNamespace(
            config=configs[1], layers=[SimpleNamespace(self_attn=a) for a in attns]
        ),
    )
    keep = torch.tensor([[False, True]])
    with pytest.raises(RuntimeError), padded_attention(model) as set_keep:
        set_keep(keep)
        assert all(c._attn_implementation == PADDED_ATTENTION for c in configs)
        assert all(getattr(a, KEY_PADDING_ATTR) is keep for a in attns)
        set_keep(torch.ones(1, 2, dtype=torch.bool))  # no padding: the stock path
        assert all(getattr(a, KEY_PADDING_ATTR) is None for a in attns)
        raise RuntimeError("restored also when the body raises")
    assert all(c._attn_implementation == "sdpa" for c in configs)
    assert all(not hasattr(a, KEY_PADDING_ATTR) for a in attns)
