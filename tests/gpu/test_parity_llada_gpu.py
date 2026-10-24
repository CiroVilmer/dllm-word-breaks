"""Parity of the harness with the dLLM MDLMSampler on the real LLaDA-8B-Instruct weights.

HUMAN RUNS THIS (Ciro, on the L4 or the 4090; downloads ~16 GB once):
    uv run pytest -m gpu tests/gpu/test_parity_llada_gpu.py -v -s -rsx
Agents must never run it: it loads the pinned weights on the GPU.
Skipped without CUDA or without the pinned snapshot in the local HF cache.

The oracle is tests/support/official_mdlm.py (verbatim dLLM copy, Apache-2.0), which ports LLaDA's
own generate() and matches it when `steps` splits every block evenly, the only setting run.py
accepts for LLaDA; LLaDA's code has no license and is never copied here. LLaDA's
`confidence_eos_eot_inf` is the sampler's `begin_suppress_tokens=[EOS, EOT]` (on by default in the
adapter); one case runs without it. Each case compares the whole canvas and the harness NFE with
the number of model forward calls of the sampler. Reading a result (passed / FAILED "BUG" /
XFAIL "INCONCLUSIVE", `boundary_ties`, `mask_argmax`) is as in test_parity_qwen3_mdlm_gpu.py.
Also printed: which stop token ends each answer and the peak GPU memory.
"""

from contextlib import contextmanager

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import GenerationBlocks
from dllm_planners.models import llada
from dllm_planners.models.mdlm import MDLMAdapter
from dllm_planners.models.registry import get_entry
from tests.support.official_mdlm import MDLMSampler, MDLMSamplerConfig
from tests.support.ties import boundary_ties

pytestmark = pytest.mark.gpu

ENTRY = get_entry("llada-8b-instruct")
BF16_MIN_COMPUTE_MAJOR = 8
BOS_ID = 126080

CHAT_PROMPTS = {
    "chat-es-short": "Hola, ¿cómo estás?",
    "chat-es-medium": "Explicá en tres frases qué es una red neuronal.",
    "chat-en-short": "Write a haiku about the sea.",
    "chat-en-math": (
        "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 10 kilometers "
        "per hour. How many kilometers can she run in 10 hours?"
    ),
}
# (max_new_tokens, block_size, steps): chat.py recipe, half the steps, a longer answer
CONFIGS = [(128, 32, 128), (128, 32, 64), (256, 32, 256)]


class SamplerTokenizer:
    """The three ids MDLMSampler reads; LLaDA's tokenizer has no `mask_token_id`."""

    mask_token_id = llada.MASK_ID
    bos_token_id = BOS_ID
    eos_token_id = llada.EOS_ID


def prompt_ids(tok, name):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": CHAT_PROMPTS[name]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tok(rendered, add_special_tokens=False, return_tensors="pt").input_ids[0]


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
        pytest.skip("LLaDA-8B-Instruct snapshot not in the local HF cache")
    major, _minor = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16
    torch.cuda.reset_peak_memory_stats()
    adapter, tok = llada.load_llada(ENTRY, dtype)
    print(f"\ndtype={dtype} gpu={torch.cuda.get_device_name(0)}")
    yield adapter, tok
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    print(f"\nllada-8b-instruct dtype={dtype} peak_allocated={peak_gib:.2f} GiB")


@contextmanager
def count_forward(model):
    """Count calls of model.forward on the instance (always restored) and how often a masked
    position has the mask id as raw-logit argmax."""
    original = model.forward
    counter = {"calls": 0, "mask_forwards": 0, "mask_positions": 0}

    def wrapped(*args, **kwargs):
        counter["calls"] += 1
        out = original(*args, **kwargs)
        input_ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
        mask = llada.MASK_ID
        hits = int(((out.logits.argmax(dim=-1) == mask) & (input_ids == mask)).sum().item())
        counter["mask_forwards"] += hits > 0
        counter["mask_positions"] += hits
        return out

    model.forward = wrapped
    try:
        yield counter
    finally:
        del model.forward


def official_sample(model, ids, max_new, block, steps, begin_suppress):
    config = MDLMSamplerConfig(
        max_new_tokens=max_new,
        block_size=block,
        steps=steps,
        temperature=0.0,
        remasking="low_confidence",
        begin_suppress_tokens=list(begin_suppress) or None,
    )
    return MDLMSampler(model=model, tokenizer=SamplerTokenizer()).sample([ids], config)[0].tolist()


def first_difference(ours, theirs):
    return next(
        (i for i, (a, b) in enumerate(zip(ours, theirs, strict=False)) if a != b),
        min(len(ours), len(theirs)),
    )


def end_token(tokens, n_prompt):
    names = {llada.EOT_ID: "eot", llada.EOS_ID: "eos"}
    return next((names[t] for t in tokens[n_prompt:] if t in names), "none")


def check(adapter, tok, name, max_new, block, steps):
    model = adapter.model
    ids = prompt_ids(tok, name).to(model.device)
    begin = adapter.begin_suppress_ids
    with count_forward(model) as official_count:
        official = official_sample(model, ids, max_new, block, steps, begin)
    stop = StopPolicy(
        stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id, early_exit=False
    )
    planner = build_planner("top-k-schedule", steps=steps, n_masked=max_new, block_size=block)
    with count_forward(model) as harness_count:
        result = decode(adapter, planner, GenerationBlocks(block), stop, ids, max_new)
    ours = result.tokens.tolist()
    ties = boundary_ties(result)
    print(
        f"\n{name} new={max_new} block={block} steps={steps} suppress={bool(begin)}: "
        f"n_prompt={len(ids)} content={result.n_generated} ends_with={end_token(ours, len(ids))} "
        f"official_forwards={official_count['calls']} harness_nfe={result.counters.nfe_total} "
        f"boundary_ties={ties} "
        f"mask_argmax(official)={official_count['mask_forwards']}/{official_count['mask_positions']}"
        f" mask_argmax(harness)={harness_count['mask_forwards']}/{harness_count['mask_positions']}"
    )
    if ours != official:
        first = first_difference(ours, official)
        detail = (
            f"canvas differs at index {first} (n_prompt={len(ids)}, boundary_ties={ties}): "
            f"harness={ours[max(first - 2, 0) : first + 3]} "
            f"official={official[max(first - 2, 0) : first + 3]}"
        )
        again = official_sample(model, ids, max_new, block, steps, begin)
        if again != official:
            pytest.xfail(f"INCONCLUSIVE, the official sampler is not self-consistent: {detail}")
        pytest.fail(f"BUG, the official sampler is self-consistent: {detail}")
    assert result.counters.nfe_total == official_count["calls"] == harness_count["calls"] == steps
    return result


@pytest.mark.parametrize(
    "max_new,block,steps", CONFIGS, ids=[f"new{m}-block{b}-steps{s}" for m, b, s in CONFIGS]
)
@pytest.mark.parametrize("name", list(CHAT_PROMPTS))
def test_harness_matches_the_official_sampler(loaded, name, max_new, block, steps):
    adapter, tok = loaded
    check(adapter, tok, name, max_new, block, steps)


@pytest.mark.parametrize("name", ["chat-es-short", "chat-en-math"])
def test_without_eos_suppression(loaded, name):
    adapter, tok = loaded
    raw = MDLMAdapter(
        adapter.model,
        name=adapter.spec.name,
        mask_id=adapter.spec.mask_id,
        stop_ids=adapter.spec.stop_ids,
    )
    check(raw, tok, name, 128, 32, 128)
