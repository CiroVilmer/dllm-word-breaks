"""Why `KV_DREAM` writes the whole canvas: the adapter calls `self.model(canvas, "full", None)`
without `use_cache`, Dream's base model takes `config.use_cache` (true) and builds a fresh
`DynamicCache` (modeling_dream.py L650, L667-668 @ 05334cb9), so every forward stores the K/V of
every canvas position in a cache that is then thrown away. Checked on the real remote code with a
tiny random config, as tests/oracle/test_dream_tiny_real_code.py builds it; skipped when the
config and code of the pinned revision are not in the local HF cache."""

import pytest
import torch

from dllm_planners.decoding.types import Counters, DecodeState, Window
from dllm_planners.models import dream
from dllm_planners.models.registry import get_entry
from dllm_planners.speed import cost

ENTRY = get_entry("dream-7b-instruct")


def test_every_dream_forward_writes_the_canvas_into_a_new_cache(monkeypatch):
    transformers = pytest.importorskip("transformers")
    from transformers.cache_utils import DynamicCache

    try:
        config = transformers.AutoConfig.from_pretrained(
            ENTRY["hf_id"], revision=ENTRY["revision"], trust_remote_code=True,
            local_files_only=True,
        )  # fmt: skip
    except OSError as err:
        pytest.skip(f"Dream config not in the local HF cache: {err}")
    config.hidden_size, config.intermediate_size = 64, 128
    config.num_hidden_layers, config.num_attention_heads, config.num_key_value_heads = 2, 4, 2
    torch.manual_seed(0)
    model = transformers.AutoModel.from_config(config, trust_remote_code=True, dtype=torch.float32)
    model.eval()

    writes: list[tuple[int, int]] = []
    original = DynamicCache.update

    def spy(self, key_states, value_states, layer_idx, cache_kwargs=None):
        writes.append((layer_idx, int(key_states.shape[-2])))
        return original(self, key_states, value_states, layer_idx, cache_kwargs)

    monkeypatch.setattr(DynamicCache, "update", spy)
    prompt = torch.tensor([151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198])
    canvas = torch.cat([prompt, torch.full((7,), dream.MASK_ID)])
    adapter = dream.DreamAdapter(model)
    state = DecodeState(tokens=canvas, prompt_len=9, cache=None, counters=Counters())
    window = Window(start=9, end=16, block_start=0, block_end=16, region_start=9)
    adapter.forward_window(state, window)

    assert writes == [(0, 16), (1, 16)]  # both layers, all 16 canvas positions
    traffic = cost.kv_traffic(cost.KV_DREAM, "decode", q_tokens=16, n_ctx=16)
    assert traffic.write == 16
