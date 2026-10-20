"""Parity of the harness with the official Fast-dLLM v2 generate() on real weights.

HUMAN RUNS THIS (Ciro): uv run pytest -m gpu tests/gpu/test_parity_gpu.py -v -s -rs
Skipped without CUDA or without the pinned snapshot in the local HF cache.
"""

from contextlib import contextmanager

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fast_dllm_v2 import load_fast_dllm_v2
from dllm_planners.models.registry import get_entry

pytestmark = pytest.mark.gpu

ENTRY = get_entry("fast-dllm-v2-1.5b")
BF16_MIN_COMPUTE_MAJOR = 8
SPANISH_SENTENCE = "La capital de Argentina es Buenos Aires y su río es el Río de la Plata. "


def chat_ids(tok, text):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    return tok(rendered, add_special_tokens=False, return_tensors="pt").input_ids[0]


def raw_ids(tok, n):
    ids = tok(SPANISH_SENTENCE * 10, add_special_tokens=False, return_tensors="pt").input_ids[0]
    assert len(ids) >= n
    return ids[:n]


# name -> (prompt builder, max_new_tokens)
CASES = {
    "chat-es-short": (lambda t: chat_ids(t, "Hola, ¿cómo estás?"), 64),
    "chat-es-medium": (
        lambda t: chat_ids(t, "Explicá en tres frases qué es una red neuronal."),
        96,
    ),
    "chat-en-long": (lambda t: chat_ids(t, "Write a very long story about a dragon."), 64),
    "raw-20": (lambda t: raw_ids(t, 20), 64),  # <= 32: no prefill
    "raw-32": (lambda t: raw_ids(t, 32), 64),  # == 32: no prefill, prompt unseen by block 1
    "raw-40": (lambda t: raw_ids(t, 40), 64),  # > 32, not a multiple: prefill, no forced token
    "raw-64": (lambda t: raw_ids(t, 64), 64),  # multiple of 32: prefill plus forced token
}


def snapshot_present() -> bool:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(ENTRY["hf_id"], revision=ENTRY["revision"], local_files_only=True)
    except Exception:  # any failure means "not usable locally"
        return False
    return True


@pytest.fixture(scope="module")
def loaded():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if not snapshot_present():
        pytest.skip("Fast-dLLM v2 snapshot not in the local HF cache")
    major, _minor = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16
    return load_fast_dllm_v2(ENTRY, dtype)


@contextmanager
def count_forward(model):
    """Count calls of model.forward by wrapping it on the instance; always restored."""
    original = model.forward
    counter = {"calls": 0}

    def wrapped(*args, **kwargs):
        counter["calls"] += 1
        return original(*args, **kwargs)

    model.forward = wrapped
    try:
        yield counter
    finally:
        del model.forward  # drop the instance attribute; the class method is used again


def test_prompt_length_cases_cover_the_prefill_branches(loaded):
    _, tok = loaded
    assert len(CASES["raw-20"][0](tok)) == 20
    assert len(CASES["raw-32"][0](tok)) == 32
    n40, n64 = len(CASES["raw-40"][0](tok)), len(CASES["raw-64"][0](tok))
    assert n40 > 32 and n40 % 32 != 0
    assert n64 > 32 and n64 % 32 == 0


@pytest.mark.parametrize("tau", [1.0, 0.5])
@pytest.mark.parametrize("name", list(CASES))
def test_harness_matches_official_generate(loaded, name, tau):
    adapter, tok = loaded
    model = adapter.model
    build, max_new = CASES[name]
    ids = build(tok).to("cuda")
    with count_forward(model) as official_count:
        official = model.generate(
            ids.unsqueeze(0), tokenizer=tok, max_new_tokens=max_new, threshold=tau
        )
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id)
    with count_forward(model) as harness_count:
        result = decode(
            adapter,
            build_planner("threshold", tau=tau),
            AbsoluteAlignedBlocks(),
            stop,
            ids,
            max_new,
        )
    print(
        f"\n{name} tau={tau}: n_prompt={len(ids)} generated={result.n_generated} "
        f"stopped_by={result.stopped_by} nfe={result.counters.nfe_by_role} "
        f"official_forward_calls={official_count['calls']}"
    )
    expected = official[0].tolist()
    if list(result.output_ids) != expected:
        first = next(
            (
                i
                for i, (a, b) in enumerate(zip(result.output_ids, expected, strict=False))
                if a != b
            ),
            min(len(expected), len(result.output_ids)),
        )
        pytest.fail(
            f"ids differ at index {first} (n_prompt={len(ids)}): "
            f"harness={list(result.output_ids)[max(first - 2, 0) : first + 3]} "
            f"official={expected[max(first - 2, 0) : first + 3]}"
        )
    assert result.counters.nfe_total == official_count["calls"] == harness_count["calls"]
