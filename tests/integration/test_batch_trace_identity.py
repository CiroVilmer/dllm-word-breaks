"""Task 5, strong identity: at B = 1 without the sub-block cache, the trace of a batched row (its
`steps` and `build_result` dict) equals the trace of batch-1 `decode()` on the same stub logits.

Both loops are driven by `StubV2BatchModel`, as in check b of Task 4
(`tests/integration/test_batch_loop_planner.py`). Ignored, and why:
- per-step `cost.t_forward_ms`, `cost.t_select_ms`: wall-clock timings of two different runs.
- `totals.wall_s`, `totals.t_forward_s`: wall clock; a batched sample uses the batch wall time
  over the batch size (the `replay_one` convention), `decode()` its own forward times.
- `totals.batch`: the new optional block, absent from a batch-1 sample by design.
Adjusted, not ignored: `decode()` does not cap at `max_new_tokens` (for n % 32 == 0 the last
commit's forced token makes mnt + 1 generated tokens, DIFF 4 of `batch_loop.py`), so its
`output_ids` are cut to `n + mnt` before `build_result`; its steps are compared whole.
Prefix only: when `decode()` ends short of the cap (no stop and n % 32 != 0: it keeps the
official budget of max_new_tokens // 32 blocks), the batched loop appends the block that reaches
the cap (DIFF 7). Then the batched steps start with `decode()`'s steps, the generated ids start
with its ids, and the row has exactly max_new_tokens tokens; the sample dicts are not compared."""

import dataclasses

import pytest
import torch

from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.models.fast_dllm_v2 import FastDLLMv2Adapter
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from dllm_planners.trace.sample import build_result
from tests.support.fake_v2_table import TABLE
from tests.support.stub_v2_batch import StubV2BatchModel

MASK, STOP, PAD = 63, 62, 61
MNT = 96
SEED = 1
TOKENIZER = FakeTokenizer(vocab_size=64)
TIMING = ("t_forward_ms", "t_select_ms")

PLANNERS = {
    "threshold": build_planner("threshold", tau=0.9),
    "top-k-1": build_planner("top-k", k=1),
    "top-k-2": build_planner("top-k", k=2),
}


def prompt(n, seed=0):
    return torch.randint(0, 50, (n,), generator=torch.Generator().manual_seed(seed + n))


def steps_dicts(steps):
    out = []
    for s in steps:
        d = dataclasses.asdict(s)
        d["cost"] = {k: v for k, v in d["cost"].items() if k not in TIMING}
        out.append(d)
    return out


def sample_dict(result, **batch):
    sample = build_result(
        result,
        tokenizer=TOKENIZER,
        sample_id="s0",
        prompt_text="prompt",
        special_ids=frozenset({STOP}),
        **batch,
    )
    sample["totals"] = {
        k: v for k, v in sample["totals"].items() if k not in ("wall_s", "t_forward_s", "batch")
    }
    return sample


@pytest.mark.parametrize("planner", list(PLANNERS))
@pytest.mark.parametrize("stop_rate", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("n", [5, 32, 40, 64, 70])
@pytest.mark.parametrize("finished_rows", ["keep", "drop"])
def test_b1_trace_equals_decode_trace(planner, stop_rate, n, finished_rows):
    p = prompt(n)
    one = decode(
        FastDLLMv2Adapter(
            StubV2BatchModel(seed=SEED, stop_rate=stop_rate), mask_id=MASK, stop_id=STOP
        ),
        PLANNERS[planner],
        AbsoluteAlignedBlocks(),
        StopPolicy(stop_ids=(STOP,), mask_id=MASK),
        p.clone(),
        MNT,
    )
    one = dataclasses.replace(one, output_ids=one.output_ids[: n + MNT])
    res = decode_batch(
        FastDLLMv2BatchAdapter(
            StubV2BatchModel(seed=SEED, stop_rate=stop_rate),
            mask_id=MASK,
            stop_id=STOP,
            pad_id=PAD,
            block_cache=False,
        ),
        [p.clone()],
        MNT,
        selection="planner",
        planner=PLANNERS[planner],
        finished_rows=finished_rows,
    )
    row = res.rows[0]
    if one.stopped_by == "length" and one.n_generated < MNT:  # decode() ended short of the cap
        assert row.stopped_by == "length" and row.n_generated == MNT
        assert len(row.steps) > len(one.steps)
        assert steps_dicts(row.steps[: len(one.steps)]) == steps_dicts(one.steps)
        assert row.output_ids[: len(one.output_ids)] == one.output_ids
        return
    assert steps_dicts(row.steps) == steps_dicts(one.steps)
    meta = {"batch_size": 1, "batch_index": 0, "slot": 0, "finished_rows": finished_rows}
    assert sample_dict(row, batch=res.stats[0], batch_meta=meta) == sample_dict(one)
    if stop_rate == 1.0:
        assert one.stopped_by == "stop_token"


ARMS = ("one-per-word", "random-paced")


@pytest.mark.parametrize("grouping", ARMS)
@pytest.mark.parametrize("seed", [3, 11])
@pytest.mark.parametrize("n", [5, 40, 70])
def test_b1_trace_equals_decode_trace_for_word_arms(grouping, seed, n):
    """`one-per-word` reads `StepView.word` and `random-paced` draws from the sample seed: at B = 1
    both loops, given the same piece table and seed, produce the same steps (so the draws and the
    word ids of the two loops are pinned, not only the word-free planners above)."""
    p = prompt(n)
    one = decode(
        FastDLLMv2Adapter(
            StubV2BatchModel(seed=SEED, stop_rate=0.05),
            mask_id=MASK,
            stop_id=STOP,
            piece_table=TABLE,
        ),
        build_planner("top-k", grouping, k=4),
        AbsoluteAlignedBlocks(),
        StopPolicy(stop_ids=(STOP,), mask_id=MASK),
        p.clone(),
        MNT,
        seed=seed,
    )
    res = decode_batch(
        FastDLLMv2BatchAdapter(
            StubV2BatchModel(seed=SEED, stop_rate=0.05),
            mask_id=MASK,
            stop_id=STOP,
            pad_id=PAD,
            block_cache=False,
            piece_table=TABLE,
        ),
        [p.clone()],
        MNT,
        selection="planner",
        planner=build_planner("top-k", grouping, k=4),
        seeds=[seed],
    )
    row = res.rows[0]
    n_one = len(one.steps)
    assert len(row.steps) >= n_one  # the batched loop may append a block (DIFF 7)
    assert steps_dicts(row.steps[:n_one]) == steps_dicts(one.steps)
    assert row.output_ids[: len(one.output_ids)] == one.output_ids[: n + MNT]


def _arm_run(grouping, seed, n):
    return decode(
        FastDLLMv2Adapter(
            StubV2BatchModel(seed=SEED, stop_rate=0.05),
            mask_id=MASK,
            stop_id=STOP,
            piece_table=TABLE,
        ),
        build_planner("top-k", grouping, k=4),
        AbsoluteAlignedBlocks(),
        StopPolicy(stop_ids=(STOP,), mask_id=MASK),
        prompt(n),
        MNT,
        seed=seed,
    )


def test_word_arm_identity_is_not_vacuous():
    """The pinned runs above exercise the arms: one-per-word falls short of k somewhere (the word
    ids bind) and random-paced draws differ between seeds (the seed reaches the planner)."""
    short = sum(
        s.shortfall or 0
        for n in (5, 40, 70)
        for s in _arm_run("one-per-word", 3, n).steps
        if s.role == "decode"
    )
    assert short > 0
    # a draw matters only on steps where one-per-word reveals fewer than k: look across seeds
    chosen = {
        seed: [
            [d["chosen"] for d in steps_dicts(_arm_run("random-paced", seed, n).steps)]
            for n in (5, 40, 70)
        ]
        for seed in range(8)
    }
    assert len({repr(v) for v in chosen.values()}) > 1


def test_items_shortfall_columns_from_a_batched_top_k_trace(tmp_path):
    """The batched loop's planner path records requested / shortfall on its decode rows (through
    `loop._decode_record`), so an items row of a batched top-k cell has non-null arm columns:
    steps written by the normal sample writer, read back, with prefill / decode / commit rows."""
    from dllm_planners.analysis.items import shortfall_columns
    from dllm_planners.trace.io import read_steps, write_sample

    res = decode_batch(
        FastDLLMv2BatchAdapter(
            StubV2BatchModel(seed=SEED, stop_rate=0.3),
            mask_id=MASK,
            stop_id=STOP,
            pad_id=PAD,
            block_cache=False,
        ),
        [prompt(5), prompt(40)],
        MNT,
        selection="planner",
        planner=PLANNERS["top-k-2"],
        record_steps=True,
    )
    for slot, (row, stats) in enumerate(zip(res.rows, res.stats, strict=True)):
        meta = {"batch_size": 2, "batch_index": 0, "slot": slot, "finished_rows": "keep"}
        sample = build_result(
            row,
            tokenizer=TOKENIZER,
            sample_id=f"s{slot}",
            prompt_text="prompt",
            special_ids=frozenset({STOP}),
            batch=stats,
            batch_meta=meta,
        )
        steps = read_steps(write_sample(tmp_path, f"s{slot}", row.steps, sample))
        roles = {s["role"] for s in steps}
        assert "decode" in roles and roles <= {"prefill", "decode", "commit"}
        decode_rows = [s for s in steps if s["role"] == "decode"]
        cols = shortfall_columns(steps)
        assert cols["requested_total"] == sum(min(2, len(s["cand"])) for s in decode_rows)
        # top-k with co-reveal: nothing is removed by a grouping constraint
        assert cols["shortfall_steps"] == cols["shortfall_positions"] == 0
