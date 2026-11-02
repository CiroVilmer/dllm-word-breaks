"""One full-canvas forward through the repo adapter on the REAL remote code of LLaDA, Dream and
Qwen3 MDLM (pinned revisions, tiny random configs, CPU, SDPA forced to the MATH backend so that
FlopCounterMode counts attention): the analytic FLOPs of the adapter's `ForwardCost` must equal the
counter, and the KV cache writes must be what `speed/cost.py` assumes. Dream writes the whole
canvas into a new `DynamicCache` every forward: the adapter calls `self.model(canvas, "full",
None)` without `use_cache`, and Dream's base model takes `config.use_cache` (true) and builds a
fresh cache (modeling_dream.py L650, L667-668 @ 05334cb9). Skipped when the config and code of a
pinned revision are not in the local HF cache."""

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from dllm_planners.decoding.types import Counters, DecodeState, Window
from dllm_planners.models import dream, llada
from dllm_planners.models.mdlm import MDLMAdapter
from dllm_planners.models.qwen3_mdlm import Qwen3MDLMAdapter, ignoring_remote_imports
from dllm_planners.speed import cost
from dllm_planners.speed.arch import dims_from_config
from tests.support.cache_spy import spy_cache
from tests.support.tiny_remote import tiny_remote_model

QWEN_SHRINK = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
               "num_attention_heads": 4, "num_key_value_heads": 2}  # fmt: skip
N_PROMPT, N_GEN = 9, 7


def build(key):
    if key == "qwen3-0.6b-mdlm":
        model = tiny_remote_model(
            key, "AutoModelForMaskedLM", {**QWEN_SHRINK, "head_dim": 16},
            context=ignoring_remote_imports(),
        )  # fmt: skip
        return model, Qwen3MDLMAdapter(model), 151669, cost.KV_NO_CACHE
    if key == "llada-8b-instruct":
        shrink = {"d_model": 64, "n_heads": 4, "n_kv_heads": 4, "n_layers": 2,
                  "mlp_hidden_size": 128, "init_device": "cpu"}  # fmt: skip
        model = tiny_remote_model(key, "AutoModel", shrink)
        adapter = MDLMAdapter(model, name="llada", mask_id=llada.MASK_ID, stop_ids=llada.STOP_IDS)
        return model, adapter, llada.MASK_ID, cost.KV_NO_CACHE
    model = tiny_remote_model(key, "AutoModel", QWEN_SHRINK)
    return model, dream.DreamAdapter(model), dream.MASK_ID, cost.KV_DREAM


@pytest.mark.parametrize("key", ["qwen3-0.6b-mdlm", "llada-8b-instruct", "dream-7b-instruct"])
def test_canvas_forward_matches_the_counter_and_the_cache(key, monkeypatch):
    model, adapter, mask_id, policy = build(key)
    assert cost.kv_policy_for(key) == policy
    prompt = torch.randint(5, 50, (N_PROMPT,), generator=torch.Generator().manual_seed(1))
    canvas = torch.cat([prompt, torch.full((N_GEN,), mask_id)])
    n = int(canvas.numel())
    state = DecodeState(tokens=canvas, prompt_len=N_PROMPT, cache=None, counters=Counters())
    window = Window(start=N_PROMPT, end=n, block_start=0, block_end=n, region_start=N_PROMPT)
    spy = spy_cache(monkeypatch)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        view = adapter.forward_window(state, window)

    c = view.cost
    assert (c.q_tokens, c.n_ctx, c.n_logit_pos) == (n, n, n)
    dims = dims_from_config(model.config.to_dict())
    est = cost.forward_cost(dims, c.q_tokens, c.n_ctx, c.n_logit_pos)
    assert counter.get_total_flops() == est.flops.total
    assert est.flops.attention > 0
    traffic = cost.kv_traffic(policy, "decode", q_tokens=n, n_ctx=n)
    assert spy.writes() == [(layer, traffic.write) for layer in range(dims.n_layers)] * bool(
        traffic.write
    )
    assert traffic.read == 0 and traffic.copy == 0
    if key == "dream-7b-instruct":
        assert traffic.write == n  # the whole canvas, every forward
