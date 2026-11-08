"""Checks on real weights, Fast-dLLM v2 7B:
- check a: `decode_batch` (vectorized threshold, `drop`) equals the official `batch_sample` token
  for token inside gf's canvas. Since DIFF 7 (block budget reaches every row's cap) a loop row can
  be longer than gf's, so each row is compared on gf's length and the rest must end at a stop id
  or exactly at the cap, as `tests/oracle/test_batch_loop_vs_official.py` does on the stub.
- keep-mode equivalence: `selection="planner"` with `threshold` at tau 0.9 gives the same tokens
  as the vectorized `selection="threshold"` on the same prompts (`finished_rows="keep"`, block
  cache on). The batch adapter's docs call this equivalence unmeasured on GPU; this test is the
  measurement on the first L4 run.

HUMAN RUNS THIS (Ciro): uv run pytest -m gpu tests/gpu/test_batch_v2_gpu.py -v -s -rs
Skipped without CUDA or without the pinned snapshot in the local HF cache. Not run by the agent
that wrote it; whether it passes is unknown until a human runs it.
"""

import json
from pathlib import Path

import pytest
import torch

from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.models.fast_dllm_v2_batch import load_fast_dllm_v2_batch
from dllm_planners.models.registry import get_entry
from tests.support.official_v2_batch import official_batch_sample

pytestmark = pytest.mark.gpu

MODEL_KEY = "fast-dllm-v2-7b"
ENTRY = get_entry(MODEL_KEY)
DATASET = Path(__file__).resolve().parents[2] / "datasets" / "mgsm-cot-0shot-v1-pilot.jsonl"
TAU = 0.9
MAX_NEW = 128
N_PROMPTS = 4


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
        pytest.skip("Fast-dLLM v2 7B snapshot not in the local HF cache")
    torch.cuda.reset_peak_memory_stats()
    loaded = load_fast_dllm_v2_batch(ENTRY, torch.bfloat16, block_cache=True)
    yield loaded
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    print(f"\n{MODEL_KEY} bf16 peak_allocated={peak_gib:.2f} GiB")


def mgsm_prompts(tok):
    """Four MGSM chat prompts of distinct token lengths (the pilot file, first rows)."""
    prompts, seen = [], set()
    for line in DATASET.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": item["text"]}], tokenize=False, add_generation_prompt=True
        )
        ids = tok(rendered, add_special_tokens=False, return_tensors="pt").input_ids[0]
        if len(ids) not in seen:
            seen.add(len(ids))
            prompts.append(ids)
        if len(prompts) == N_PROMPTS:
            break
    assert len(prompts) == N_PROMPTS
    return prompts


def cut(row, n, max_new_tokens, mask_id, stop_id):
    gen = row[n:][:max_new_tokens]
    if mask_id in gen:
        gen = gen[: gen.index(mask_id)]
    if stop_id in gen:
        gen = gen[: gen.index(stop_id) + 1]
    return row[:n] + gen


def test_batch_threshold_matches_official_gpu(loaded):
    adapter, tok = loaded
    assert tok.pad_token_id == adapter.pad_id  # gf gets the tokenizer's pad id; so must the loop
    prompts = [p.to("cuda") for p in mgsm_prompts(tok)]
    lens = [len(p) for p in prompts]
    ids = torch.full((len(lens), max(lens)), adapter.mask_id, dtype=torch.long, device="cuda")
    for r, p in enumerate(prompts):
        ids[r, : lens[r]] = p
    official = official_batch_sample(
        adapter.model,
        ids,
        torch.tensor(lens, device="cuda"),
        min(lens),
        mask_id=adapter.mask_id,
        stop_token=adapter.stop_id,
        pad_token_id=tok.pad_token_id,
        max_new_tokens=MAX_NEW,
        threshold=TAU,
        use_block_cache=True,
    )
    res = decode_batch(
        adapter, prompts, MAX_NEW, selection="threshold", tau=TAU, finished_rows="drop"
    )
    print(f"\nlens={lens} batch_fwd={res.batch_fwd} wall_s={res.wall_s:.2f}")
    for r, n in enumerate(lens):
        expected = cut(official[r].tolist(), n, MAX_NEW, adapter.mask_id, adapter.stop_id)
        got = list(res.rows[r].output_ids)
        print(f"row {r}: n={n} stopped_by={res.rows[r].stopped_by} stats={res.stats[r]}")
        # inside gf's canvas the tokens are the official ones
        assert got[: len(expected)] == expected, f"row {r} differs from the official batch_sample"
        # past it (DIFF 7) the row stops at a stop id or reaches exactly its own cap
        assert len(got) - n <= MAX_NEW, f"row {r} is longer than its cap"
        if adapter.stop_id in expected[n:]:
            assert got == expected, f"row {r}: gf stopped, the loop must end at the same token"
        else:
            assert got[-1] == adapter.stop_id or len(got) - n == MAX_NEW, f"row {r} ends early"


def test_planner_threshold_equals_vectorized_threshold_keep_gpu(loaded):
    """The planner path (threshold at tau 0.9, one `planner.select` per active row) and the
    vectorized threshold path must agree on real weights in the default `keep` mode."""
    adapter, tok = loaded
    prompts = [p.to("cuda") for p in mgsm_prompts(tok)]
    common = {"finished_rows": "keep", "record_steps": False}
    vectorized = decode_batch(adapter, prompts, MAX_NEW, selection="threshold", tau=TAU, **common)
    planned = decode_batch(
        adapter,
        prompts,
        MAX_NEW,
        selection="planner",
        planner=build_planner("threshold", tau=TAU),
        **common,
    )
    for r in range(len(prompts)):
        got, want = planned.rows[r].output_ids, vectorized.rows[r].output_ids
        print(f"row {r}: planner len {len(got)}, vectorized len {len(want)}, equal {got == want}")
        assert got == want, f"row {r}: planner path differs from the vectorized path"
