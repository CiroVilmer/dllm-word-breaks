"""Dream's real remote code (pinned revision) on a tiny random-weight config, on CPU: the model's
own `diffusion_generate` against the adapter + loop. Unlike the stub test, this exercises the real
forward signature (`self(x, "full", None)`), SDPA attention and the `.logits` output.

Skipped when the config and code files of the pinned revision are not in the local HF cache
(no weights are needed; `snapshot_download` of the non-weight files is a few MB).
"""

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models import dream
from dllm_planners.models.registry import get_entry

ENTRY = get_entry("dream-7b-instruct")
# <|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n
PROMPT = [151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198]


@pytest.fixture(scope="module")
def tiny():
    transformers = pytest.importorskip("transformers")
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
    return model.eval()


def run_both(model, *, max_new, steps, alg, temperature, top_p, seed):
    ids = torch.tensor(PROMPT)
    torch.manual_seed(seed)
    official = model.diffusion_generate(
        ids.unsqueeze(0), attention_mask=torch.ones(1, len(PROMPT), dtype=torch.long),
        max_new_tokens=max_new, steps=steps, alg=alg, alg_temp=0.0, temperature=temperature,
        top_p=top_p, return_dict_in_generate=True,
    ).sequences[0].tolist()  # fmt: skip
    adapter = dream.DreamAdapter(
        model, alg=alg, temperature=temperature, top_p=top_p, top_k=dream.OFFICIAL_DEFAULT_TOP_K
    )
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=dream.MASK_ID, early_exit=False)
    planner = build_planner("top-k-schedule-dream", steps=steps, n_masked=max_new)
    torch.manual_seed(seed)
    result = decode(adapter, planner, SingleWindow(), stop, ids, max_new)
    return official, result


@pytest.mark.parametrize(
    "max_new,steps,alg,temperature,top_p",
    [
        (16, 16, "entropy", 0.0, None),
        (16, 8, "maskgit_plus", 0.0, None),
        (16, 16, "entropy", 0.1, 0.9),
        (16, 24, "topk_margin", 0.5, 0.95),
    ],
)
def test_real_code_matches_the_harness(tiny, max_new, steps, alg, temperature, top_p):
    official, result = run_both(
        tiny, max_new=max_new, steps=steps, alg=alg, temperature=temperature, top_p=top_p, seed=1
    )
    assert result.tokens.tolist() == official
    assert result.counters.nfe_total == steps
