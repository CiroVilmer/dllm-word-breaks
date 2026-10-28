"""AR adapter vs HF `generate` on the real Qwen3-0.6B and Qwen2.5-1.5B-Instruct weights.

HUMAN RUNS THIS (Ciro): uv run pytest -m gpu tests/gpu/test_parity_ar_gpu.py -v -s -rsx
Agents must never run it: it loads the pinned weights on the GPU. Skipped without CUDA or without
the pinned snapshots in the local HF cache.

Compares the loop (ARAdapter + TopK(k=1) + OneSlotWindow) with `model.generate` under
`generate_greedy` (the harness config) for 3 prompts per model, with the paired dLLM's stop set.
In bf16 or fp16 the two cached paths may break near-ties differently, so a mismatch is reported
with the first differing index instead of being hidden."""

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import OneSlotWindow
from dllm_planners.models.ar import generate_greedy, load_ar
from dllm_planners.models.registry import get_entry

pytestmark = pytest.mark.gpu

BF16_MIN_COMPUTE_MAJOR = 8
CASES = [
    ("qwen3-0.6b-ar", "qwen3-0.6b-mdlm"),
    ("qwen2.5-1.5b-instruct-ar", "fast-dllm-v2-1.5b"),
]
PROMPTS = [
    "Hola, ¿cómo estás?",
    "Explicá en tres frases qué es una red neuronal.",
    "Write a haiku about the sea.",
]
MAX_NEW = 64


def snapshot_present(entry) -> bool:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(entry["hf_id"], revision=entry["revision"], local_files_only=True)
    except Exception:  # any failure means "not usable locally"
        return False
    return True


@pytest.mark.parametrize(("key", "pair"), CASES)
def test_parity_ar_gpu(key, pair):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    entry = get_entry(key)
    if not snapshot_present(entry):
        pytest.skip(f"{key} snapshot not in the local HF cache")
    major, _minor = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16
    adapter, tok = load_ar(entry, dtype, pair=pair)
    stop_ids = adapter.spec.stop_ids
    pad = tok.pad_token_id if tok.pad_token_id is not None else stop_ids[0]
    kwargs = {"enable_thinking": False} if key.startswith("qwen3") else {}
    mismatches = []
    for text in PROMPTS:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )
        ids = tok(rendered, add_special_tokens=False, return_tensors="pt").input_ids[0].cuda()
        stop = StopPolicy(stop_ids=stop_ids, mask_id=adapter.spec.mask_id, early_exit=True)
        result = decode(adapter, build_planner("top-k", k=1), OneSlotWindow(), stop, ids, MAX_NEW)
        ref = generate_greedy(adapter.model, ids, stop_ids, pad, MAX_NEW)
        got = list(result.output_ids)
        if got != ref:
            pairs = zip(got, ref, strict=False)
            first = next((i for i, (a, b) in enumerate(pairs) if a != b), min(len(got), len(ref)))
            mismatches.append((text, first, len(got), len(ref)))
        assert result.counters.nfe_total == len(got) - len(ids)
    assert not mismatches, f"loop differs from generate (prompt, first diff, lens): {mismatches}"


NO_THINK_ITEMS = 8
NO_THINK_MAX_NEW = 256


def test_qwen3_ar_no_think_block():
    """AC3, real weights: Qwen3-0.6B fed the production prompt (the paired mdlm's ids, rendered
    with `enable_thinking=False`, which ends in an empty `<think>` block) must not open a new
    `<think>` or `</think>` in its output. Uses dataset items through `prompt_encoder`, the route
    `bench.py run` takes (the parity test above uses its own template)."""
    from pathlib import Path

    from dllm_planners.data.io import read_dataset
    from dllm_planners.runs import RunConfig, prompt_encoder

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    key, pair = CASES[0]
    entry = get_entry(key)
    if not snapshot_present(entry):
        pytest.skip(f"{key} snapshot not in the local HF cache")
    major, _minor = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16
    adapter, tok = load_ar(entry, dtype, pair=pair)
    think_ids = {tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("</think>")}
    assert None not in think_ids and len(think_ids) == 2
    root = Path(__file__).resolve().parents[2]
    items, _sha = read_dataset(root / "datasets" / "es-handwritten-v1.jsonl")
    encode = prompt_encoder(RunConfig(model=key, pairs_with=pair, chat=True), tok, "cuda")
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id, early_exit=True)
    leaks = []
    for item in items[:NO_THINK_ITEMS]:
        ids = encode(item.text, item.chat)
        result = decode(
            adapter, build_planner("top-k", k=1), OneSlotWindow(), stop, ids, NO_THINK_MAX_NEW
        )
        generated = list(result.output_ids)[len(ids) :]
        if think_ids & set(generated):
            leaks.append(item.id)
    assert not leaks, f"Qwen3 emitted <think>/</think> for items: {leaks}"
