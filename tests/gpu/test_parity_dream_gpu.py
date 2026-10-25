"""Parity of the harness with Dream's official diffusion_generate on the real Dream-v0-Instruct-7B
weights.

HUMAN RUNS THIS (Ciro, on the L4 or the 4090; downloads ~15 GB once):
    uv run pytest -m gpu tests/gpu/test_parity_dream_gpu.py -v -s -rsx
Agents must never run it: it loads the pinned weights on the GPU.
Skipped without CUDA or without the pinned snapshot in the local HF cache.

The oracle is the model's own `diffusion_generate`, called like the README (keyword arguments, no
generation_config), which makes it truncate to top_k=50 (see models/dream.py); the adapter uses the
same top_k. Sampled cases seed the global generator with `torch.manual_seed(seed)` before each of
the two runs. Each case compares the whole canvas and checks that both ran exactly `steps`
forwards (empty steps included).

How to read a result:
  * passed: ids and NFE are identical for that case.
  * FAILED "BUG": the canvases differ and the official sampler gave the same canvas when run a
    second time with the same seed, so the difference is ours.
  * XFAIL "INCONCLUSIVE": the official sampler does not reproduce its own canvas with the same
    seed (non-deterministic GPU kernels), so parity cannot be judged.
Also printed per case: the end token (<|endoftext|> or <|im_end|>), empty steps, ties at the k-th
score, and once the peak GPU memory.
"""

from contextlib import contextmanager

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models import dream
from dllm_planners.models.registry import get_entry

pytestmark = pytest.mark.gpu

ENTRY = get_entry("dream-7b-instruct")

CHAT_PROMPTS = {
    "chat-es-short": "Hola, ¿cómo estás?",
    "chat-es-medium": "Explicá en tres frases qué es una red neuronal.",
    "chat-en-math": (
        "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 10 kilometers "
        "per hour. How many kilometers can she run in 10 hours?"
    ),
}
RECIPE = {"alg": "entropy", "temperature": 0.1, "top_p": 0.9}  # eval_instruct/eval.sh
# (max_new_tokens, steps): steps == tokens (the eval setting), more steps than tokens (empty steps)
SAMPLED = [(128, 128, 0), (256, 256, 0), (128, 256, 0), (128, 128, 1)]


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
        pytest.skip("Dream-v0-Instruct-7B snapshot not in the local HF cache")
    major, _minor = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    torch.cuda.reset_peak_memory_stats()
    adapter, tok = dream.load_dream(ENTRY, dtype)
    print(f"\ndtype={dtype} gpu={torch.cuda.get_device_name(0)}")
    yield adapter.model, tok
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    print(f"\ndream-7b-instruct dtype={dtype} peak_allocated={peak_gib:.2f} GiB")


@contextmanager
def count_forward(model):
    original = model.forward
    counter = {"calls": 0}

    def wrapped(*args, **kwargs):
        counter["calls"] += 1
        return original(*args, **kwargs)

    model.forward = wrapped
    try:
        yield counter
    finally:
        del model.forward


def official(model, ids, max_new, steps, sampling, seed):
    torch.manual_seed(seed)
    out = model.diffusion_generate(
        ids.unsqueeze(0),
        attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=ids.device),
        max_new_tokens=max_new,
        steps=steps,
        alg_temp=0.0,
        return_dict_in_generate=True,
        **sampling,
    )
    return out.sequences[0].tolist()


def score_ties(result):
    """Steps whose k-th and (k+1)-th best scores are equal (only recorded probabilities are in the
    trace, so this counts ties of `conf`; an approximation for entropy/margin scores)."""
    ties = 0
    for step in result.steps:
        k = len(step.chosen)
        if 0 < k < len(step.conf):
            ranked = sorted(step.conf, reverse=True)
            ties += ranked[k - 1] == ranked[k]
    return ties


def end_token(tokens, n_prompt):
    names = {dream.EOS_ID: "endoftext", dream.IM_END_ID: "im_end"}
    return next((names[t] for t in tokens[n_prompt:] if t in names), "none")


def check(model, tok, name, max_new, steps, sampling, seed):
    ids = prompt_ids(tok, name).to(model.device)
    with count_forward(model) as official_count:
        theirs = official(model, ids, max_new, steps, sampling, seed)
    adapter = dream.DreamAdapter(model, top_k=dream.OFFICIAL_DEFAULT_TOP_K, **sampling)
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=dream.MASK_ID, early_exit=False)
    planner = build_planner("top-k-schedule-dream", steps=steps, n_masked=max_new)
    torch.manual_seed(seed)
    with count_forward(model) as harness_count:
        result = decode(adapter, planner, SingleWindow(), stop, ids, max_new)
    ours = result.tokens.tolist()
    empty = sum(1 for step in result.steps if not step.chosen)
    print(
        f"\n{name} new={max_new} steps={steps} {sampling} seed={seed}: n_prompt={len(ids)} "
        f"content={result.n_generated} ends_with={end_token(ours, len(ids))} empty_steps={empty} "
        f"official_forwards={official_count['calls']} harness_nfe={result.counters.nfe_total} "
        f"score_ties={score_ties(result)}"
    )
    if ours != theirs:
        first = next(i for i, (a, b) in enumerate(zip(ours, theirs, strict=True)) if a != b)
        detail = f"canvas differs at index {first} (n_prompt={len(ids)})"
        again = official(model, ids, max_new, steps, sampling, seed)
        if again != theirs:
            pytest.xfail(f"INCONCLUSIVE, the official sampler is not self-consistent: {detail}")
        pytest.fail(f"BUG, the official sampler is self-consistent: {detail}")
    assert result.counters.nfe_total == official_count["calls"] == harness_count["calls"] == steps


@pytest.mark.parametrize(
    "max_new,steps,seed", SAMPLED, ids=[f"new{m}-steps{s}-seed{d}" for m, s, d in SAMPLED]
)
@pytest.mark.parametrize("name", list(CHAT_PROMPTS))
def test_the_authors_recipe_matches(loaded, name, max_new, steps, seed):
    model, tok = loaded
    check(model, tok, name, max_new, steps, RECIPE, seed)


@pytest.mark.parametrize("name", ["chat-es-short", "chat-en-math"])
def test_greedy_maskgit_matches(loaded, name):
    model, tok = loaded
    check(model, tok, name, 128, 128, {"alg": "maskgit_plus", "temperature": 0.0}, 0)
