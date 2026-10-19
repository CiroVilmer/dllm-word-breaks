import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fake import FakeAdapter
from tests.helpers import expected_canvas_len, make_prompt, reconstruct_canvas

STOP = 30
TOPK1 = build_planner("top-k", k=1)


def run_blocks(planner, n_prompt, max_new, *, stop_ids=(), overrides=None, seed=0):
    fake = FakeAdapter(seed=seed, blocks=True, stop_ids=stop_ids, overrides=overrides)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
    result = decode(fake, planner, AbsoluteAlignedBlocks(), stop, make_prompt(n_prompt), max_new)
    return fake, result


@pytest.mark.parametrize(
    ("n_prompt", "max_new", "roles", "out_len"),
    [
        (40, 64, {"prefill": 1, "decode": 55, "commit": 2}, 97),
        (64, 32, {"prefill": 1, "decode": 31, "commit": 1}, 97),
        (10, 32, {"decode": 22, "commit": 1}, 33),
        (32, 32, {"decode": 32, "commit": 1}, 65),
        (33, 32, {"prefill": 1, "decode": 31, "commit": 1}, 65),
    ],
)
def test_topk1_nfe_by_role_matches_the_hand_derivation(n_prompt, max_new, roles, out_len):
    fake, result = run_blocks(TOPK1, n_prompt, max_new)
    assert result.counters.nfe_by_role == roles
    assert result.counters.nfe_total == fake.n_forwards
    assert len(result.output_ids) == out_len == expected_canvas_len(n_prompt, max_new)
    assert result.stopped_by == "length"


def test_prefill_and_commit_forced_tokens_carry_their_reasons():
    fake, result = run_blocks(TOPK1, 64, 32)
    first, last = result.steps[0], result.steps[-1]
    assert (first.role, first.chosen, first.why) == ("prefill", (64,), ("forced:prefill_argmax",))
    assert first.win == (0, 64) and first.fwd == 0 and first.cand == ()
    assert (last.role, last.chosen, last.why) == ("commit", (96,), ("forced:commit_argmax",))
    assert last.win == (64, 96)
    assert result.steps[0].group == 0 and result.steps[1].group == 1


def test_sub_windows_without_masks_do_no_forward():
    _, result = run_blocks(TOPK1, 10, 32)
    decode_wins = [s.win for s in result.steps if s.role == "decode"]
    assert (0, 8) not in decode_wins  # entirely prompt
    assert decode_wins[0] == (8, 16)  # prompt tail 8..9 then masks 10..15


@pytest.mark.parametrize("n_prompt", [5, 10, 31, 32, 33, 40, 63, 64, 65, 70])
@pytest.mark.parametrize("max_new", [32, 64, 96])
def test_canvas_arithmetic_and_reveal_once(n_prompt, max_new):
    fake, result = run_blocks(build_planner("threshold", tau=0.5), n_prompt, max_new)
    assert len(result.tokens) == expected_canvas_len(n_prompt, max_new)
    canvas = reconstruct_canvas(result, fake.spec.mask_id)
    assert torch.equal(canvas, result.tokens)
    assert (result.tokens[n_prompt:] != fake.spec.mask_id).all()
    assert result.counters.nfe_total == fake.n_forwards


def test_stop_inside_a_block_waits_for_earlier_masks_and_skips_the_commit():
    fake, result = run_blocks(TOPK1, 40, 64, stop_ids=(STOP,), overrides={50: STOP})
    assert result.output_ids[-1] == STOP
    assert len(result.output_ids) == 51  # positions 0..50, cut after the first stop
    assert result.stopped_by == "stop_token"
    assert "commit" not in result.counters.nfe_by_role
    assert result.counters.nfe_total == fake.n_forwards
    upto_stop = sorted(p for s in result.steps for p in s.chosen if p <= 50)
    assert upto_stop == list(range(40, 51))  # everything before the stop was revealed


def test_stop_as_the_forced_commit_token_ends_before_the_next_block():
    fake, result = run_blocks(TOPK1, 40, 96, stop_ids=(STOP,), overrides={64: STOP})
    assert result.counters.nfe_by_role == {"prefill": 1, "decode": 24, "commit": 1}
    assert len(result.output_ids) == 65 and result.output_ids[-1] == STOP
    assert result.stopped_by == "stop_token"
    assert result.counters.nfe_total == fake.n_forwards


def test_stop_as_the_forced_prefill_token_runs_no_block():
    fake, result = run_blocks(TOPK1, 64, 64, stop_ids=(STOP,), overrides={64: STOP})
    assert result.counters.nfe_by_role == {"prefill": 1}
    assert len(result.output_ids) == 65 and result.output_ids[-1] == STOP
    assert result.counters.nfe_total == fake.n_forwards


def test_k1_identity_holds_with_blocks_and_forced_reveals():
    _, a = run_blocks(TOPK1, 40, 64)
    _, b = run_blocks(build_planner("threshold", tau=2.0), 40, 64)
    assert torch.equal(a.tokens, b.tokens)
    assert [s.chosen for s in a.steps] == [s.chosen for s in b.steps]
