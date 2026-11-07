"""Engine hf-generate on the real Qwen2.5-7B-Instruct and Llama-3-8B-Instruct weights (GPU smoke).

HUMAN RUNS THIS (Ciro, on the L4): uv run pytest -m gpu tests/gpu/test_ar_generate_gpu.py -v -s -rsx
Agents must never run it: it loads the pinned weights on the GPU (two models, ~16 GB each, one at
a time). Skipped without CUDA or without the pinned snapshots in the local HF cache.

What it checks, on 3 prompts x 64 new tokens per model, in bf16 (fp16 before Ampere):
- `generate_batch` at batch 1 equals `generate_greedy` token for token: the same HF `generate`,
  so any difference means the passive step recorder is not passive (assertion);
- the loop engine vs `generate_batch` batch 1, and batch 1 vs one left-padded batch of 3: the
  token mismatches and first differing index are PRINTED, not asserted. bf16 may break near-ties
  differently; how often is the gate's question (configs/experiments/ar-gate-*.yaml,
  scripts/ar_gate.py), not this test's.
"""

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import OneSlotWindow
from dllm_planners.models.ar import generate_greedy, load_ar
from dllm_planners.models.ar_generate import cut_length, generate_batch
from dllm_planners.models.registry import get_entry
from tests.gpu.test_parity_ar_gpu import BF16_MIN_COMPUTE_MAJOR, snapshot_present

pytestmark = pytest.mark.gpu

CASES = [
    ("qwen2.5-7b-instruct-ar", "fast-dllm-v2-7b"),
    ("llama-3-8b-instruct-ar", "llada-8b-instruct"),
]
PROMPTS = [
    "Hola, ¿cómo estás?",
    "Explicá en tres frases qué es una red neuronal.",
    "Write a haiku about the sea.",
]
MAX_NEW = 64


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


@pytest.mark.parametrize(("key", "pair"), CASES)
def test_ar_generate_gpu(key, pair):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    entry = get_entry(key)
    if not snapshot_present(entry):
        pytest.skip(f"{key} snapshot not in the local HF cache")
    major, _minor = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16
    adapter, tok = load_ar(entry, dtype, pair=pair)
    stop = adapter.spec.stop_ids
    prompts = []
    for text in PROMPTS:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
        prompts.append(tok(rendered, add_special_tokens=False, return_tensors="pt").input_ids[0])
    report = []
    single = []
    for ids in prompts:
        ids = ids.to(adapter.model.device)
        rows, _ = generate_batch(
            adapter.model, [ids], stop_ids=stop, pad_id=adapter.pad_id, max_new_tokens=MAX_NEW
        )
        ref = generate_greedy(adapter.model, ids, stop, adapter.pad_id, MAX_NEW)[len(ids) :]
        ref = ref[: cut_length(ref, stop)]
        assert list(rows[0].tokens) == ref, "the step recorder changed generate's output"
        single.append(list(rows[0].tokens))
        loop = decode(
            adapter,
            build_planner("top-k", k=1),
            OneSlotWindow(),
            StopPolicy(stop_ids=stop, mask_id=adapter.spec.mask_id, early_exit=True),
            ids,
            MAX_NEW,
        )
        got = list(loop.output_ids[len(ids) :])
        report.append(("loop vs gen-b1", first_diff(got, single[-1])))
    batched, _ = generate_batch(
        adapter.model,
        [p.to(adapter.model.device) for p in prompts],
        stop_ids=stop,
        pad_id=adapter.pad_id,
        max_new_tokens=MAX_NEW,
    )
    for row, ref in zip(batched, single, strict=True):
        report.append(("gen-b1 vs gen-b3", first_diff(list(row.tokens), ref)))
    print(f"\n{key} ({dtype}): first differing index per prompt (None = identical)")
    for name, index in report:
        print(f"  {name}: {index}")
