"""The analytic FLOPs of `speed/cost.py` against `torch.utils.flop_counter.FlopCounterMode` on tiny
random models with EAGER attention, on CPU. With SDPA the counter misses attention only under the
default CPU kernel (the 2026-10-31 audit measured 0.749 at 512 tokens); forced to the MATH backend
(`torch.nn.attention.sdpa_kernel(SDPBackend.MATH)`) it counts it, which the real-remote-code tests
in tests/integration/test_speed_cost_{trace,canvas}.py use. The counter counts matmuls only (mm,
addmm as a plain matmul, bmm); the analytic model counts the same ops, including HF's rotary
`inv_freq @ position_ids` product (`rope`), so the match is exact."""

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from dllm_planners.speed.arch import dims_from_config
from dllm_planners.speed.cost import forward_cost
from tests.support.tiny_ar import tiny_ar_model


def counted(model, **kwargs) -> tuple[int, object]:
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        out = model(**kwargs)
    return counter.get_total_flops(), out


def dims_of(model):
    return dims_from_config(model.config.to_dict())


def ids(batch: int, n: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(1, 90, (batch, n), generator=gen)


CASES = [
    # (family, overrides): GQA by default (4 query heads, 2 KV heads)
    ("qwen2", {}),
    ("qwen3", {}),
    ("llama", {}),
    ("qwen3", {"head_dim": 16}),  # d_q = 64 != d_model = 32, like Qwen3-0.6B
    ("llama", {"num_key_value_heads": 4}),  # MHA, like LLaDA
]


@pytest.mark.parametrize("family,overrides", CASES)
@pytest.mark.parametrize("batch", [1, 2])
def test_prefill_last_logit_only(family, overrides, batch):
    """AR prefill: the whole prompt, logits of the last position only (`logits_to_keep=1`)."""
    model = tiny_ar_model(family, attn_implementation="eager", **overrides)
    measured, _ = counted(model, input_ids=ids(batch, 16), use_cache=True, logits_to_keep=1)
    est = forward_cost(dims_of(model), q_tokens=16, n_ctx=16, n_logit_pos=1, batch=batch)
    assert measured / est.flops.total == 1.0


@pytest.mark.parametrize("family,overrides", CASES)
def test_single_token_decode_on_a_cache(family, overrides):
    """AR decode: one token on a DynamicCache of 16, logits of that one position."""
    model = tiny_ar_model(family, attn_implementation="eager", **overrides)
    with torch.no_grad():
        cache = model(input_ids=ids(1, 16), use_cache=True).past_key_values
    measured, _ = counted(model, input_ids=ids(1, 1, seed=1), past_key_values=cache, use_cache=True)
    est = forward_cost(dims_of(model), q_tokens=1, n_ctx=17, n_logit_pos=1)
    assert measured / est.flops.total == 1.0


@pytest.mark.parametrize("family,overrides", CASES)
def test_block_on_a_prefix_cache(family, overrides):
    """Fast-dLLM v2 shape: an 8-token block on a prefix cache of 16, logits of all 8."""
    model = tiny_ar_model(family, attn_implementation="eager", **overrides)
    with torch.no_grad():
        cache = model(input_ids=ids(1, 16), use_cache=True).past_key_values
    measured, _ = counted(model, input_ids=ids(1, 8, seed=2), past_key_values=cache, use_cache=True)
    est = forward_cost(dims_of(model), q_tokens=8, n_ctx=24, n_logit_pos=8)
    assert measured / est.flops.total == 1.0


@pytest.mark.parametrize("family,overrides", CASES)
def test_full_canvas_all_logits(family, overrides):
    """LLaDA / Dream shape: the whole canvas, no cache, logits of every position."""
    model = tiny_ar_model(family, attn_implementation="eager", **overrides)
    measured, _ = counted(model, input_ids=ids(1, 20), use_cache=False)
    est = forward_cost(dims_of(model), q_tokens=20, n_ctx=20, n_logit_pos=20)
    assert measured / est.flops.total == 1.0


def test_rope_term_is_negligible_but_counted():
    model = tiny_ar_model("llama", attn_implementation="eager")
    est = forward_cost(dims_of(model), q_tokens=16, n_ctx=16, n_logit_pos=1)
    measured, _ = counted(model, input_ids=ids(1, 16), use_cache=True, logits_to_keep=1)
    assert measured - (est.flops.total - est.flops.rope) == est.flops.rope == 8 * 16
