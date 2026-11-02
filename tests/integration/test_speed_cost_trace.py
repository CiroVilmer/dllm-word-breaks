"""The analytic cost over the rows a REAL adapter + loop write, against what the model did: the
FLOPs of the whole decode under `FlopCounterMode` (CPU; eager attention or SDPA forced to the MATH
backend: the counter does not see the default CPU SDPA kernel, but it does count the MATH one) and
the KV cache traffic per forward (a spy on `DynamicCache`: positions written, and the cache length
attention found before the forward's own positions). Checks that the adapters' `q_tokens`,
`n_ctx`, `n_logit_pos` and roles mean what `speed/cost.py` assumes."""

import dataclasses

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks, OneSlotWindow
from dllm_planners.models.ar import ARAdapter
from dllm_planners.models.fast_dllm_v2 import FastDLLMv2Adapter
from dllm_planners.speed import cost
from dllm_planners.speed.arch import dims_from_config
from tests.support.cache_spy import spy_cache
from tests.support.tiny_ar import VOCAB, prompt_ids, tiny_ar_model
from tests.support.tiny_remote import tiny_remote_model


def _traffic(policy, rows):
    return [
        cost.kv_traffic(policy, r["role"], q_tokens=r["cost"]["q_tokens"], n_ctx=r["cost"]["n_ctx"])
        for r in rows
    ]


def _check_cache(spy, rows, expected, n_layers):
    assert len(spy.forwards) == len(rows)
    # positions written: every layer of each writing forward, nothing else
    written = [(layer, t.write) for t in expected if t.write for layer in range(n_layers)]
    assert spy.writes() == written
    # positions read from the cache (= positions copied by torch.cat): the length found before
    assert spy.cached_before() == [{t.read} for t in expected]
    assert all(t.copy == t.read for t in expected)


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama"])
def test_ar_decode_matches_the_counter_and_the_cache(family, monkeypatch):
    model = tiny_ar_model(family, attn_implementation="eager")
    stop_ids = (VOCAB - 1,)  # the run may end early on it; the checks follow the rows written
    adapter = ARAdapter(model, name="tiny", stop_ids=stop_ids)
    stop = StopPolicy(stop_ids=stop_ids, mask_id=adapter.spec.mask_id, early_exit=True)
    spy = spy_cache(monkeypatch, model)
    with FlopCounterMode(display=False) as counter:
        planner = build_planner("top-k", k=1)
        result = decode(adapter, planner, OneSlotWindow(), stop, prompt_ids(7), 6)
    rows = [dataclasses.asdict(s) for s in result.steps]
    generated = {"output_ids": list(result.output_ids[result.prompt_len :])}
    dims = dims_from_config(model.config.to_dict())
    s = cost.sample_cost(rows, generated, dims, cost.KV_AR_DYNAMIC_CACHE, stop_ids)

    assert s.flops.total == counter.get_total_flops()
    assert len(rows) >= 2
    assert [r["role"] for r in rows] == ["prefill"] + ["decode"] * (len(rows) - 1)
    expected = _traffic(cost.KV_AR_DYNAMIC_CACHE, rows)
    assert [t.write for t in expected] == [7] + [1] * (len(rows) - 1)
    assert [t.read for t in expected] == [0] + list(range(7, 7 + len(rows) - 1))
    _check_cache(spy, rows, expected, dims.n_layers)


def test_fast_dllm_v2_real_code_matches_the_counter_and_the_cache(monkeypatch):
    """Fast-dLLM v2's real remote code (pinned 1.5B revision, tiny random config): the prefix
    cache is written by the prefill and by each commit (32 positions per layer), never by a
    decode forward, and every decode/commit reads the whole prefix. Its attention is hard-wired
    to SDPA (modeling.py L237); under the MATH backend the counter sees it, so the full analytic
    total (attention included, hence the rows' n_ctx) must match."""
    model = tiny_remote_model(
        "fast-dllm-v2-1.5b",
        "AutoModelForCausalLM",
        {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
         "num_attention_heads": 4, "num_key_value_heads": 2, "max_window_layers": 2},
    )  # fmt: skip
    adapter = FastDLLMv2Adapter(model, exclude_mask_logit=True)
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id)
    spy = spy_cache(monkeypatch, model)
    ids = torch.randint(0, 1000, (40,), generator=torch.Generator().manual_seed(0))
    planner = build_planner("threshold", tau=0.5)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        result = decode(adapter, planner, AbsoluteAlignedBlocks(), stop, ids, 64)
    rows = [dataclasses.asdict(s) for s in result.steps]
    dims = dims_from_config(model.config.to_dict())
    generated = {"output_ids": list(result.output_ids[result.prompt_len :])}
    s = cost.sample_cost(rows, generated, dims, cost.KV_FAST_DLLM_V2, adapter.spec.stop_ids)

    assert counter.get_total_flops() == s.flops.total
    assert s.flops.attention > 0
    assert {r["role"] for r in rows} == {"prefill", "decode", "commit"}
    expected = _traffic(cost.KV_FAST_DLLM_V2, rows)
    assert [t.write for t in expected if t.write] == [32] * (
        1 + sum(r["role"] == "commit" for r in rows)
    )
    _check_cache(spy, rows, expected, dims.n_layers)
