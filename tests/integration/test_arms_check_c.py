"""Check c on whole decodes (ADR-0014): at k = 1 an E3b arm reveals exactly what co-reveal
reveals, on batch-1 `decode()` and on the batched loop (B = 3).

`no-adjacent-pair` needs no word ids and also runs on the fake adapter. The word arms
(`one-per-word`, `random-paced`, `shifted-boundary`) run on the Fast-dLLM v2 stub with a piece
table from the fake byte-level tokenizer of `test_step_view_word.py`, so both StepView builders
fill `StepView.word` from the stub's predictions; `test_word_arms_bind_at_k4` shows the word ids
reach the arms (a k = 4 arm does fall short somewhere on the same decodes), so the k = 1 equality
is not vacuous. Their unit-level check c is
`tests/unit/test_grouping_arms.py::test_check_c_k1_equals_coreveal_unit`. These are CPU-stub
results, not evidence about real generations."""

import pytest
import torch

from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks, SingleWindow
from dllm_planners.models.fake import FakeAdapter
from dllm_planners.models.fast_dllm_v2 import FastDLLMv2Adapter
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from tests.integration.test_step_view_word import TABLE
from tests.support.helpers import make_prompt
from tests.support.stub_v2_batch import StubV2BatchModel

MASK, STOP, PAD = 63, 62, 61
MNT = 64


def chosen(result):
    return [s.chosen for s in result.steps if s.role == "decode"]


def test_check_c_k1_no_adjacent_pair_decode_fake():
    co, arm = build_planner("top-k", k=1), build_planner("top-k", "no-adjacent-pair", k=1)
    for seed in range(3):
        runs = []
        for planner in (co, arm):
            fake = FakeAdapter(seed=seed)
            stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
            runs.append(decode(fake, planner, SingleWindow(), stop, make_prompt(5), 24, seed=seed))
        assert runs[0].output_ids == runs[1].output_ids
        assert chosen(runs[0]) == chosen(runs[1])
        assert all(s.shortfall == 0 for s in runs[1].steps if s.role == "decode")


def test_check_c_k1_no_adjacent_pair_decode_v2_stub():
    prompt = make_prompts([40])[0]
    runs = []
    for planner in (build_planner("top-k", k=1), build_planner("top-k", "no-adjacent-pair", k=1)):
        model = StubV2BatchModel(seed=1, stop_rate=0.02)
        adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP)
        stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
        runs.append(decode(adapter, planner, AbsoluteAlignedBlocks(), stop, prompt.clone(), MNT))
    assert runs[0].output_ids == runs[1].output_ids
    assert chosen(runs[0]) == chosen(runs[1])


def make_prompts(lens, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 50, (n,), generator=gen) for n in lens]


def test_check_c_k1_no_adjacent_pair_decode_batch():
    prompts = make_prompts([5, 40, 70])
    runs = []
    for planner in (build_planner("top-k", k=1), build_planner("top-k", "no-adjacent-pair", k=1)):
        model = StubV2BatchModel(seed=1, stop_rate=0.02)
        adapter = FastDLLMv2BatchAdapter(
            model, mask_id=MASK, stop_id=STOP, pad_id=PAD, block_cache=False
        )
        runs.append(
            decode_batch(
                adapter,
                [p.clone() for p in prompts],
                MNT,
                selection="planner",
                planner=planner,
                seeds=[11, 22, 33],
            )
        )
    co, arm = runs
    assert co.batch_fwd == arm.batch_fwd
    for r in range(len(prompts)):
        assert co.rows[r].output_ids == arm.rows[r].output_ids, r
        assert chosen(co.rows[r]) == chosen(arm.rows[r]), r
        assert all(s.shortfall == 0 for s in arm.rows[r].steps if s.role == "decode")


ARMS = ("one-per-word", "random-paced", "shifted-boundary", "no-adjacent-pair")
SEEDS = [11, 22, 33]


def _single(planner, prompt, seed):
    model = StubV2BatchModel(seed=1, stop_rate=0.02)
    adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP, piece_table=TABLE)
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    return decode(adapter, planner, AbsoluteAlignedBlocks(), stop, prompt.clone(), MNT, seed=seed)


def _batch(planner, prompts, block_cache=False):
    model = StubV2BatchModel(seed=1, stop_rate=0.02)
    adapter = FastDLLMv2BatchAdapter(
        model, mask_id=MASK, stop_id=STOP, pad_id=PAD, block_cache=block_cache, piece_table=TABLE
    )
    return decode_batch(
        adapter,
        [p.clone() for p in prompts],
        MNT,
        selection="planner",
        planner=planner,
        seeds=SEEDS,
    )


@pytest.mark.parametrize("grouping", ARMS)
def test_check_c_k1_word_arms_decode_v2_stub(grouping):
    """Batch 1: a full `decode()` of every arm at k = 1 equals co-reveal at k = 1."""
    for n, seed in zip((5, 40, 70), SEEDS, strict=True):
        prompt = make_prompts([n])[0]
        co = _single(build_planner("top-k", k=1), prompt, seed)
        arm = _single(build_planner("top-k", grouping, k=1), prompt, seed)
        assert co.output_ids == arm.output_ids, (grouping, n)
        assert chosen(co) == chosen(arm), (grouping, n)
        assert all(s.shortfall == 0 for s in arm.steps if s.role == "decode")


@pytest.mark.parametrize("block_cache", [False, True])
@pytest.mark.parametrize("grouping", ARMS)
def test_check_c_k1_word_arms_decode_batch(grouping, block_cache):
    """B = 3, planner path, piece table set, per-row seeds: every arm at k = 1 equals co-reveal."""
    prompts = make_prompts([5, 40, 70])
    co = _batch(build_planner("top-k", k=1), prompts, block_cache)
    arm = _batch(build_planner("top-k", grouping, k=1), prompts, block_cache)
    assert co.batch_fwd == arm.batch_fwd
    for r in range(len(prompts)):
        assert co.rows[r].output_ids == arm.rows[r].output_ids, (grouping, r)
        assert chosen(co.rows[r]) == chosen(arm.rows[r]), (grouping, r)
        assert all(s.shortfall == 0 for s in arm.rows[r].steps if s.role == "decode")


@pytest.mark.parametrize("grouping", ["one-per-word", "random-paced", "shifted-boundary"])
def test_word_arms_bind_at_k4(grouping):
    """Not vacuous: on the same stub and piece table, a k = 4 word arm reveals fewer than it
    requested on some step, on both decoders (the word ids reach the arm)."""
    prompts = make_prompts([5, 40, 70])
    singles = [
        _single(build_planner("top-k", grouping, k=4), p, seed)
        for p, seed in zip(prompts, SEEDS, strict=True)
    ]
    assert any(s.shortfall for r in singles for s in r.steps if s.role == "decode")
    batch = _batch(build_planner("top-k", grouping, k=4), prompts)
    assert any(s.shortfall for row in batch.rows for s in row.steps if s.role == "decode")
