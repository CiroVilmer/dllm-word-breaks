"""Parity of the harness with the dLLM library's MDLMSampler on the real Qwen3-0.6B MDLM weights.

HUMAN RUNS THIS (Ciro): uv run pytest -m gpu tests/gpu/test_parity_qwen3_mdlm_gpu.py -v -s -rsx
Agents must never run it: it loads the pinned weights on the GPU.
Skipped without CUDA or without the pinned snapshot in the local HF cache.

The oracle is tests/support/official_mdlm.py (verbatim copy of MDLMSampler.sample at dLLM commit
ca176752fbceec49c6b4777a2c18ae88e4eb10ed) driving the same model object as the harness, with
temperature 0, remasking="low_confidence" and either one block (block_size == max_new_tokens) or
semi-autoregressive blocks (the authors' chat.py recipe and the model card recipe). Each case
compares the whole canvas (prompt, content and the tail after the first <|im_end|>), the harness
NFE with the number of model forward calls of the sampler, and both with the nominal `steps`.

How to read a result:
  * passed: ids and NFE are identical for that case.
  * FAILED "BUG": the canvases differ and the official sampler gave the same canvas when run a
    second time, so the difference is ours (or a numerics difference between the two code paths).
  * XFAIL "INCONCLUSIVE": the canvases differ but the official sampler does not reproduce its own
    canvas on a second run, so the GPU kernels are not deterministic here (for example when
    several confidences are equal at the top-k boundary) and parity cannot be judged.
  The printed `boundary_ties` counts the steps where the k-th and (k+1)-th best confidences were
  equal; the harness resolves those with torch.topk on the canvas vector like the sampler does.
  The printed `mask_argmax` (official/harness, as forwards/positions) counts the forwards and the
  masked positions whose raw-logit argmax is the mask id: the record of whether the real model
  ever predicts the mask token. Run with -s and report these lines even when every case passes.
"""

from contextlib import contextmanager

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import GenerationBlocks, SingleWindow
from dllm_planners.models.qwen3_mdlm import (
    CHAT_TEMPLATE_KWARGS,
    Qwen3MDLMAdapter,
    load_qwen3_mdlm,
)
from dllm_planners.models.registry import get_entry
from tests.support.official_mdlm import MDLMSampler, MDLMSamplerConfig
from tests.support.ties import boundary_ties

pytestmark = pytest.mark.gpu

ENTRY = get_entry("qwen3-0.6b-mdlm")
BF16_MIN_COMPUTE_MAJOR = 8
RAW_SPANISH = "La capital de Argentina es Buenos Aires y su río es el Río de la Plata. "

CHAT_PROMPTS = {
    "chat-es-short": "Hola, ¿cómo estás?",
    "chat-es-medium": "Explicá en tres frases qué es una red neuronal.",
    "chat-es-word": "Escribí una oración con la palabra 'increíblemente'.",
    "chat-en-short": "Write a haiku about the sea.",
    "chat-en-math": (
        "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 10 kilometers "
        "per hour. How many kilometers can she run in 10 hours?"
    ),
}
PROMPTS = [*CHAT_PROMPTS, "raw-es"]
# (max_new_tokens, steps): one token per step, an even split, an uneven split, the library default
CONFIGS = [(64, 64), (64, 24), (96, 40), (128, 128)]
# (max_new_tokens, block_size, steps), a few chat prompts each to keep the GPU time modest:
# chat.py recipe, the same with half the steps, and the model card recipe
BLOCK_CONFIGS = [(128, 32, 128), (128, 32, 64), (256, 64, 256)]
BLOCK_PROMPTS = ["chat-es-short", "chat-es-medium", "chat-en-short", "chat-en-math"]


def prompt_ids(tok, name):
    if name == "raw-es":
        return tok(RAW_SPANISH, add_special_tokens=False, return_tensors="pt").input_ids[0]
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": CHAT_PROMPTS[name]}],
        tokenize=False,
        add_generation_prompt=True,
        **CHAT_TEMPLATE_KWARGS,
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
        pytest.skip("Qwen3-0.6B MDLM snapshot not in the local HF cache")
    major, _minor = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16
    adapter, tok = load_qwen3_mdlm(ENTRY, dtype)
    print(f"\ndtype={dtype} gpu={torch.cuda.get_device_name(0)}")
    return adapter, tok


@contextmanager
def count_forward(model):
    """Count calls of model.forward by wrapping it on the instance; always restored.

    Also records, on the raw logits, how often a masked position has the mask id as argmax."""
    original = model.forward
    mask_id = ENTRY["mask_token_id"]
    counter = {"calls": 0, "mask_forwards": 0, "mask_positions": 0}

    def wrapped(*args, **kwargs):
        counter["calls"] += 1
        out = original(*args, **kwargs)
        input_ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
        hits = int(((out.logits.argmax(dim=-1) == mask_id) & (input_ids == mask_id)).sum().item())
        counter["mask_forwards"] += hits > 0
        counter["mask_positions"] += hits
        return out

    model.forward = wrapped
    try:
        yield counter
    finally:
        del model.forward  # drop the instance attribute; the class method is used again


def official_sample(model, tok, ids, max_new, steps, block=None, **extra):
    sampler = MDLMSampler(model=model, tokenizer=tok)
    config = MDLMSamplerConfig(
        max_new_tokens=max_new,
        block_size=max_new if block is None else block,  # default: one block
        steps=steps,
        temperature=0.0,
        remasking="low_confidence",
        **extra,
    )
    return sampler.sample([ids], config)[0].tolist()


def first_difference(ours, theirs):
    return next(
        (i for i, (a, b) in enumerate(zip(ours, theirs, strict=False)) if a != b),
        min(len(ours), len(theirs)),
    )


def run_case(adapter, tok, name, max_new, steps, *, suppress, block=None):
    model = adapter.model
    ids = prompt_ids(tok, name).to(model.device)
    extra = {"suppress_tokens": [adapter.spec.mask_id]} if suppress else {}
    with count_forward(model) as official_count:
        official = official_sample(model, tok, ids, max_new, steps, block, **extra)
    stop = StopPolicy(
        stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id, early_exit=False
    )
    one_block = block is None or block >= max_new
    planner = build_planner(
        "top-k-schedule", steps=steps, n_masked=max_new, block_size=None if one_block else block
    )
    windows = SingleWindow() if one_block else GenerationBlocks(block)
    with count_forward(model) as harness_count:
        try:
            result = decode(adapter, planner, windows, stop, ids, max_new)
        except ValueError as error:
            if "mask id" not in str(error):
                raise
            print(f"\n{name} max_new={max_new} steps={steps}: MASK PREDICTED {harness_count}")
            pytest.fail(f"the model predicted the mask token, the harness refused it: {error}")
    if result.tokens.tolist() == official:
        again = official
    else:  # a second official run tells a bug from non-deterministic kernels
        again = official_sample(model, tok, ids, max_new, steps, block, **extra)
    return ids, official, again, official_count, result, harness_count, planner


def expected_forwards(planner):
    """Forwards of the sampler: one per nonzero entry of every block's schedule."""
    count = planner.count
    return sum(len(count.block_schedule(b)) for b in range(count.n_blocks))


def check_case(name, max_new, steps, case, block=None):
    ids, official, official_again, official_count, result, harness_count, planner = case
    official_calls, harness_calls = official_count["calls"], harness_count["calls"]
    ties = boundary_ties(result)
    print(
        f"\n{name} max_new={max_new} block={block or max_new} steps={steps}: n_prompt={len(ids)} "
        f"content={result.n_generated} stopped_by={result.stopped_by} "
        f"official_forwards={official_calls} harness_nfe={result.counters.nfe_total} "
        f"nominal_steps={steps} boundary_ties={ties} "
        f"mask_argmax(official)={official_count['mask_forwards']}/{official_count['mask_positions']}"
        f" mask_argmax(harness)={harness_count['mask_forwards']}/{harness_count['mask_positions']}"
    )
    assert all(torch.isfinite(torch.tensor(step.conf)).all() for step in result.steps), (
        "non-finite confidences: check the dtype (fp16 on a GPU without bf16?)"
    )
    ours = result.tokens.tolist()
    if ours != official:
        first = first_difference(ours, official)
        detail = (
            f"canvas differs at index {first} (n_prompt={len(ids)}, boundary_ties={ties}): "
            f"harness={ours[max(first - 2, 0) : first + 3]} "
            f"official={official[max(first - 2, 0) : first + 3]}"
        )
        if official_again != official:
            pytest.xfail(f"INCONCLUSIVE, the official sampler is not self-consistent: {detail}")
        pytest.fail(f"BUG, the official sampler is self-consistent: {detail}")
    assert (
        result.counters.nfe_total == official_calls == harness_calls == expected_forwards(planner)
    )
    assert official_calls <= steps  # steps is nominal: empty steps are skipped
    if steps == max_new:
        assert official_calls == steps  # one token per step


@pytest.mark.parametrize("max_new,steps", CONFIGS, ids=[f"new{m}-steps{s}" for m, s in CONFIGS])
@pytest.mark.parametrize("name", PROMPTS)
def test_harness_matches_the_official_sampler(loaded, name, max_new, steps):
    adapter, tok = loaded
    check_case(name, max_new, steps, run_case(adapter, tok, name, max_new, steps, suppress=False))


@pytest.mark.parametrize(
    "max_new,block,steps",
    BLOCK_CONFIGS,
    ids=[f"new{m}-block{b}-steps{s}" for m, b, s in BLOCK_CONFIGS],
)
@pytest.mark.parametrize("name", BLOCK_PROMPTS)
def test_blocks_match_the_official_sampler(loaded, name, max_new, block, steps):
    adapter, tok = loaded
    case = run_case(adapter, tok, name, max_new, steps, suppress=False, block=block)
    check_case(name, max_new, steps, case, block)


@pytest.mark.parametrize("name", ["chat-es-short", "chat-en-short"])
def test_harness_matches_the_official_sampler_with_the_mask_token_suppressed(loaded, name):
    adapter, tok = loaded
    guarded = Qwen3MDLMAdapter(adapter.model, mask_id=adapter.spec.mask_id, exclude_mask_logit=True)
    case = run_case(guarded, tok, name, 64, 24, suppress=True)
    check_case(name, 64, 24, case)
    assert adapter.spec.mask_id not in case[4].tokens.tolist()
