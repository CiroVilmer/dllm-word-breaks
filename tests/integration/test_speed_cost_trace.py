"""The analytic cost over the rows a REAL adapter + loop write, against what the model did: the
FLOPs of the whole decode under `FlopCounterMode` (eager attention, CPU) and the KV positions
written per forward (a spy on `DynamicCache.update`). Checks that the adapters' `q_tokens`,
`n_ctx`, `n_logit_pos` and roles mean what `speed/cost.py` assumes."""

import dataclasses

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers.cache_utils import DynamicCache

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import OneSlotWindow
from dllm_planners.models.ar import ARAdapter
from dllm_planners.speed import cost
from dllm_planners.speed.arch import dims_from_config
from tests.support.tiny_ar import VOCAB, prompt_ids, tiny_ar_model


def spy_cache_writes(monkeypatch) -> list[tuple[int, int]]:
    writes: list[tuple[int, int]] = []
    original = DynamicCache.update

    def spy(self, key_states, value_states, layer_idx, cache_kwargs=None):
        writes.append((layer_idx, int(key_states.shape[-2])))
        return original(self, key_states, value_states, layer_idx, cache_kwargs)

    monkeypatch.setattr(DynamicCache, "update", spy)
    return writes


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama"])
def test_ar_decode_matches_the_counter_and_the_cache_writes(family, monkeypatch):
    model = tiny_ar_model(family, attn_implementation="eager")
    stop_ids = (VOCAB - 1,)  # the run may end early on it; the checks follow the rows written
    adapter = ARAdapter(model, name="tiny", stop_ids=stop_ids)
    stop = StopPolicy(stop_ids=stop_ids, mask_id=adapter.spec.mask_id, early_exit=True)
    writes = spy_cache_writes(monkeypatch)
    ids = prompt_ids(7)
    with FlopCounterMode(display=False) as counter:
        result = decode(adapter, build_planner("top-k", k=1), OneSlotWindow(), stop, ids, 6)
    rows = [dataclasses.asdict(s) for s in result.steps]
    generated = {"output_ids": list(result.output_ids[result.prompt_len :])}
    dims = dims_from_config(model.config.to_dict())
    s = cost.sample_cost(rows, generated, dims, cost.KV_AR_DYNAMIC_CACHE, stop_ids)

    assert s.flops.total == counter.get_total_flops()
    assert [r["role"] for r in rows] == ["prefill"] + ["decode"] * (len(rows) - 1)
    assert len(rows) >= 2
    n_layers = dims.n_layers
    per_forward = [writes[i : i + n_layers] for i in range(0, len(writes), n_layers)]
    expected = [cost.kv_traffic(cost.KV_AR_DYNAMIC_CACHE, r["role"], **_shape(r)) for r in rows]
    assert [{w for _, w in f} for f in per_forward] == [{t.write} for t in expected]
    assert [t.write for t in expected] == [7] + [1] * (len(rows) - 1)
    assert s.bytes.kv_write == sum(t.write for t in expected) * 2 * n_layers * dims.d_kv * 2


def _shape(row):
    return {"q_tokens": row["cost"]["q_tokens"], "n_ctx": row["cost"]["n_ctx"]}


def test_fast_dllm_v2_real_code_cache_writes_and_matmuls(monkeypatch):
    """Fast-dLLM v2's real remote code (pinned 1.5B revision) on a tiny random config: the prefix
    cache is written by the prefill and by each commit (32 positions per layer), never by a
    decode forward. Its attention is hard-wired to SDPA (modeling.py L237), which
    FlopCounterMode does not count on CPU, so the counter must equal everything but attention.
    Skipped when the config and code are not in the local HF cache."""
    transformers = pytest.importorskip("transformers")
    from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
    from dllm_planners.models.fast_dllm_v2 import FastDLLMv2Adapter
    from dllm_planners.models.registry import get_entry

    entry = get_entry("fast-dllm-v2-1.5b")
    try:
        config = transformers.AutoConfig.from_pretrained(
            entry["hf_id"], revision=entry["revision"], trust_remote_code=True,
            local_files_only=True,
        )  # fmt: skip
    except OSError as err:
        pytest.skip(f"Fast-dLLM v2 config not in the local HF cache: {err}")
    config.hidden_size, config.intermediate_size = 64, 128
    config.num_hidden_layers, config.num_attention_heads, config.num_key_value_heads = 2, 4, 2
    config.layer_types, config.max_window_layers = config.layer_types[:2], 2
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(
        config, trust_remote_code=True, dtype=torch.float32
    ).eval()
    adapter = FastDLLMv2Adapter(model, exclude_mask_logit=True)
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id)
    writes = spy_cache_writes(monkeypatch)
    ids = torch.randint(0, 1000, (40,), generator=torch.Generator().manual_seed(0))
    planner = build_planner("threshold", tau=0.5)
    with FlopCounterMode(display=False) as counter:
        result = decode(adapter, planner, AbsoluteAlignedBlocks(), stop, ids, 64)
    rows = [dataclasses.asdict(s) for s in result.steps]
    dims = dims_from_config(model.config.to_dict())
    generated = {"output_ids": list(result.output_ids[result.prompt_len :])}
    s = cost.sample_cost(rows, generated, dims, cost.KV_FAST_DLLM_V2, adapter.spec.stop_ids)

    expected = [cost.kv_traffic(cost.KV_FAST_DLLM_V2, r["role"], **_shape(r)) for r in rows]
    writing = [t.write for t in expected if t.write]
    assert {r["role"] for r in rows} == {"prefill", "decode", "commit"}
    assert writing == [32] * (1 + sum(r["role"] == "commit" for r in rows))
    assert writes == [(layer, w) for w in writing for layer in range(dims.n_layers)]
    assert counter.get_total_flops() == s.flops.total - s.flops.attention
