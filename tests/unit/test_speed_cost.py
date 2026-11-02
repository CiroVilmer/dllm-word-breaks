"""Analytic per-forward cost (`speed/cost.py`), KV traffic per family and role, L4 roofline. Hand
values on a small made-up architecture; the FlopCounterMode check is test_speed_flops_counter.py."""

import pytest

from dllm_planners.speed import cost
from dllm_planners.speed.arch import ArchDims
from dllm_planners.speed.hardware import L4, bound, roofline_flops_s, roofline_time_s
from tests.support.tiny_dims import TINY_DIMS

DIMS = TINY_DIMS


def test_flops_by_component():
    est = cost.forward_cost(DIMS, q_tokens=16, n_ctx=16, n_logit_pos=1)
    # P_l = 2*32*32 + 2*32*16 + 3*32*64 = 9216; linear = 2 * q * L * P_l
    assert est.flops.linear == 2 * 16 * 2 * 9216
    assert est.flops.attention == 4 * 16 * 16 * 32 * 2  # 4 q n d_q L
    assert est.flops.lm_head == 2 * 1 * 32 * 96
    assert est.flops.rope == 8 * 16  # head_dim * q, once per forward
    assert est.flops.total == sum(
        (est.flops.linear, est.flops.attention, est.flops.lm_head, est.flops.rope)
    )


def test_batch_scales_flops_and_activation_bytes_not_weights():
    one = cost.forward_cost(DIMS, q_tokens=4, n_ctx=10, n_logit_pos=4, kv_read_tokens=6)
    two = cost.forward_cost(DIMS, q_tokens=4, n_ctx=10, n_logit_pos=4, kv_read_tokens=6, batch=2)
    # the rotary product runs on batch-1 position ids (measured against FlopCounterMode)
    assert two.flops.total - two.flops.rope == 2 * (one.flops.total - one.flops.rope)
    assert two.flops.rope == one.flops.rope
    assert two.bytes.kv_read == 2 * one.bytes.kv_read
    assert two.bytes.activations == 2 * one.bytes.activations
    # weights: the matrices once, plus the gathered embedding rows (one per token and row)
    matrices = one.bytes.weights - 2 * 4 * 32
    assert two.bytes.weights == matrices + 2 * (2 * 4 * 32)


def test_weight_bytes_exclude_the_unread_embedding_table():
    est = cost.forward_cost(DIMS, q_tokens=1, n_ctx=1, n_logit_pos=1, bytes_per_param=2)
    read = DIMS.non_embedding_params + DIMS.vocab_size * DIMS.d_model + 1 * DIMS.d_model
    assert est.bytes.weights == 2 * read


def test_kv_bytes():
    est = cost.forward_cost(
        DIMS, q_tokens=1, n_ctx=11, n_logit_pos=1, kv_read_tokens=10, kv_write_tokens=1,
        kv_copy_tokens=10,
    )  # fmt: skip
    per_token = 2 * DIMS.n_layers * DIMS.d_kv * 2  # K and V, all layers, bf16
    assert est.bytes.kv_read == 10 * per_token
    assert est.bytes.kv_write == 1 * per_token
    assert est.bytes.kv_copy == 2 * 10 * per_token  # torch.cat reads and rewrites the old cache


def test_ai_with_and_without_activations():
    est = cost.forward_cost(DIMS, q_tokens=8, n_ctx=8, n_logit_pos=8, kv_write_tokens=8)
    b = est.bytes
    assert est.ai_core == est.flops.total / (b.weights + b.kv_read + b.kv_write)
    total = b.weights + b.kv_read + b.kv_write + b.kv_copy + b.activations
    assert est.ai_all == est.flops.total / total
    assert est.ai_all < est.ai_core


@pytest.mark.parametrize(
    "kwargs",
    [
        {"q_tokens": 0, "n_ctx": 0, "n_logit_pos": 0},
        {"q_tokens": 4, "n_ctx": 3, "n_logit_pos": 1},
        {"q_tokens": 4, "n_ctx": 4, "n_logit_pos": 5},
        {"q_tokens": 1, "n_ctx": 4, "n_logit_pos": 1, "kv_read_tokens": 4},
        {"q_tokens": 1, "n_ctx": 1, "n_logit_pos": 1, "batch": 0},
    ],
)
def test_rejects_inconsistent_shapes(kwargs):
    with pytest.raises(ValueError):
        cost.forward_cost(DIMS, **kwargs)


def test_non_gated_mlp_has_two_matrices():
    dims = ArchDims(**{**DIMS.__dict__, "mlp_gated": False})
    est = cost.forward_cost(dims, q_tokens=1, n_ctx=1, n_logit_pos=0)
    assert est.flops.linear == 2 * 1 * 2 * (2 * 32 * 32 + 2 * 32 * 16 + 2 * 32 * 64)


# KV traffic per family and role: (read, write, copy) for q tokens on a context of n_ctx.
@pytest.mark.parametrize(
    "policy,role,q,n_ctx,expected",
    [
        (cost.KV_AR_DYNAMIC_CACHE, "prefill", 200, 200, (0, 200, 0)),
        (cost.KV_AR_DYNAMIC_CACHE, "decode", 1, 301, (300, 1, 300)),
        (cost.KV_FAST_DLLM_V2, "prefill", 192, 192, (0, 192, 0)),
        (cost.KV_FAST_DLLM_V2, "decode", 32, 224, (192, 0, 192)),
        (cost.KV_FAST_DLLM_V2, "commit", 32, 224, (192, 32, 192)),
        (cost.KV_FAST_DLLM_V2, "decode", 32, 32, (0, 0, 0)),  # prompt <= 32: no cache yet
        (cost.KV_NO_CACHE, "decode", 456, 456, (0, 0, 0)),
        (cost.KV_DREAM, "decode", 456, 456, (0, 456, 0)),  # throwaway DynamicCache per forward
    ],
)
def test_kv_traffic(policy, role, q, n_ctx, expected):
    t = cost.kv_traffic(policy, role, q_tokens=q, n_ctx=n_ctx)
    assert (t.read, t.write, t.copy) == expected


@pytest.mark.parametrize(
    "policy,role",
    [
        (cost.KV_AR_DYNAMIC_CACHE, "commit"),
        (cost.KV_NO_CACHE, "prefill"),
        (cost.KV_DREAM, "commit"),
    ],
)
def test_kv_traffic_rejects_roles_the_adapter_never_records(policy, role):
    with pytest.raises(ValueError):
        cost.kv_traffic(policy, role, q_tokens=1, n_ctx=1)


@pytest.mark.parametrize(
    "key,policy",
    [
        ("qwen2.5-7b-instruct-ar", cost.KV_AR_DYNAMIC_CACHE),
        ("llama-3-8b-instruct-ar", cost.KV_AR_DYNAMIC_CACHE),
        ("fast-dllm-v2-7b", cost.KV_FAST_DLLM_V2),
        ("fast-dllm-v2-1.5b", cost.KV_FAST_DLLM_V2),
        ("llada-8b-instruct", cost.KV_NO_CACHE),
        ("qwen3-0.6b-mdlm", cost.KV_NO_CACHE),
        ("dream-7b-instruct", cost.KV_DREAM),
    ],
)
def test_kv_policy_per_registry_model(key, policy):
    assert cost.kv_policy_for(key) == policy


def test_kv_policy_unknown_dllm_raises():
    with pytest.raises(KeyError):
        cost.kv_policy_for("nemotron-labs-diffusion-8b", paradigm="block-diffusion")


def test_l4_constants_and_ridge():
    assert L4.peak_flops_s == 121e12  # dense BF16: half of the 242 "with sparsity"
    assert L4.peak_flops_sparse_s == 242e12
    assert L4.mem_bandwidth_bytes_s == 300e9
    assert L4.ridge_flops_per_byte == pytest.approx(403.33, abs=0.01)
    assert "nvidia.com" in L4.source_url


def test_roofline():
    assert roofline_flops_s(1.0, L4) == 300e9
    assert roofline_flops_s(1e4, L4) == 121e12
    assert bound(10.0, L4) == "memory" and bound(1e3, L4) == "compute"
    assert roofline_time_s(flops=121e12, bytes_moved=0.0, hw=L4) == 1.0
    assert roofline_time_s(flops=0.0, bytes_moved=600e9, hw=L4) == 2.0


def test_llada_rope_is_not_a_matmul():
    llada = ArchDims(**{**DIMS.__dict__, "family": "llada"})
    est = cost.forward_cost(llada, q_tokens=16, n_ctx=16, n_logit_pos=16)
    assert est.flops.rope == 0
    assert cost.forward_cost(DIMS, 16, 16, 16).flops.rope == 16 * DIMS.head_dim
