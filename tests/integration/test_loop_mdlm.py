"""The full-diffusion path the Qwen3 MDLM adapter uses, on the fake adapter (no model)."""

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.planners.schedules import linear_transfer_schedule
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import GenerationBlocks, SingleWindow
from dllm_planners.models.fake import FakeAdapter, FakeTokenizer
from dllm_planners.runner import run_and_write
from dllm_planners.trace.io import read_result, read_steps
from dllm_planners.trace.manifest import SCHEMA_VERSION
from tests.support.helpers import make_prompt, reconstruct_canvas

N_PROMPT = 5
MAX_NEW = 20
STOP = 30
EOS_POS = 9  # inside the generated part, before the end of the canvas


def make_run(steps, *, early_exit=False):
    fake = FakeAdapter(stop_ids=(STOP,), overrides={EOS_POS: STOP})
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id, early_exit=early_exit)
    planner = build_planner("top-k-schedule", steps=steps, n_masked=MAX_NEW)
    return fake, stop, planner


@pytest.mark.parametrize("steps", [20, 7, 5, 1, 50])
def test_scheduled_run_does_one_forward_per_schedule_entry(steps):
    fake, stop, planner = make_run(steps)
    result = decode(fake, planner, SingleWindow(), stop, make_prompt(N_PROMPT), MAX_NEW)
    schedule = linear_transfer_schedule(MAX_NEW, steps)
    assert result.counters.nfe_total == fake.n_forwards == len(schedule)
    assert result.counters.nfe_by_role == {"decode": len(schedule)}
    assert [len(step.chosen) for step in result.steps] == list(schedule)
    assert (result.tokens[N_PROMPT:] != fake.spec.mask_id).all()
    reconstruct_canvas(result, fake.spec.mask_id)  # every slot revealed exactly once


def test_a_stop_token_does_not_end_the_run_without_early_exit():
    fake, stop, planner = make_run(20)
    result = decode(fake, planner, SingleWindow(), stop, make_prompt(N_PROMPT), MAX_NEW)
    assert result.counters.nfe_total == MAX_NEW  # the whole canvas is filled
    assert result.stopped_by == "stop_token"
    assert result.output_ids[-1] == STOP
    assert len(result.output_ids) == EOS_POS + 1  # cut after the first stop token
    assert len(result.tokens) == N_PROMPT + MAX_NEW  # the canvas keeps the tail


def test_with_early_exit_the_same_run_would_have_stopped_sooner():
    fake, stop, planner = make_run(20, early_exit=True)
    result = decode(fake, planner, SingleWindow(), stop, make_prompt(N_PROMPT), MAX_NEW)
    assert result.counters.nfe_total < MAX_NEW


def test_trace_v0_holds_only_decode_rows_for_a_full_diffusion_run(tmp_path):
    fake, stop, planner = make_run(6)
    run_dir, result = run_and_write(
        adapter=fake,
        tokenizer=FakeTokenizer(),
        planner=planner,
        windows=SingleWindow(),
        stop=stop,
        prompt_ids=make_prompt(N_PROMPT),
        prompt_text="prompt",
        max_new_tokens=MAX_NEW,
        manifest={"schema_version": SCHEMA_VERSION, "run_id": "20261020-000000-mdlm"},
        runs_root=tmp_path,
    )
    sample_dir = run_dir / "samples" / "s0"
    rows = read_steps(sample_dir)
    assert {row["role"] for row in rows} == {"decode"}
    assert all(row["cost"]["q_tokens"] == N_PROMPT + MAX_NEW for row in rows)
    sample = read_result(sample_dir)
    assert sample["totals"]["nfe_by_role"] == {"decode": result.counters.nfe_total}
    assert sample["stopped_by"] == "stop_token"
    assert torch.equal(result.tokens[:N_PROMPT], make_prompt(N_PROMPT))


def test_blocks_decode_left_to_right_and_write_a_v0_trace(tmp_path):
    fake, stop, _ = make_run(6)
    planner = build_planner("top-k-schedule", steps=6, n_masked=MAX_NEW, block_size=8)
    run_dir, result = run_and_write(
        adapter=fake,
        tokenizer=FakeTokenizer(),
        planner=planner,
        windows=GenerationBlocks(8),
        stop=stop,
        prompt_ids=make_prompt(N_PROMPT),
        prompt_text="prompt",
        max_new_tokens=MAX_NEW,
        manifest={"schema_version": SCHEMA_VERSION, "run_id": "20261020-000000-blocks"},
        runs_root=tmp_path,
    )
    rows = read_steps(run_dir / "samples" / "s0")
    # widths 8, 8, 4 and ceil(6 / 3) = 2 steps per block
    expected = [*linear_transfer_schedule(8, 2), *linear_transfer_schedule(8, 2)]
    expected += linear_transfer_schedule(4, 2)
    assert [len(row["chosen"]) for row in rows] == expected
    assert result.counters.nfe_total == fake.n_forwards == len(expected)
    assert [row["block"] for row in rows] == [5] * 2 + [13] * 2 + [21] * 2
    assert [row["win"] for row in rows[::2]] == [[5, 13], [13, 21], [21, 25]]
    assert all(row["cost"]["q_tokens"] == N_PROMPT + MAX_NEW for row in rows)
    for row in rows:  # each block is finished before the next one starts
        assert all(row["win"][0] <= pos < row["win"][1] for pos in row["chosen"])
    assert (result.tokens[N_PROMPT:] != fake.spec.mask_id).all()
    reconstruct_canvas(result, fake.spec.mask_id)
    assert result.stopped_by == "stop_token" and len(result.output_ids) == EOS_POS + 1
