import pytest
import torch

from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import Counters, DecodeState, Window
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks, GenerationBlocks, SingleWindow

MASK = 99
STOP = 7


def make_state(n):
    return DecodeState(tokens=torch.arange(1, n + 1), prompt_len=n, cache=None, counters=Counters())


def test_blocks_prompt_inside_first_block():
    state, wins = AbsoluteAlignedBlocks().open_block(make_state(40), 0, MASK, 64)
    assert len(state.tokens) == 64
    assert (state.tokens[40:] == MASK).all() and (state.tokens[:40] != MASK).all()
    assert [(w.start, w.end) for w in wins] == [(32, 40), (40, 48), (48, 56), (56, 64)]
    assert all((w.block_start, w.block_end, w.region_start) == (32, 64, 40) for w in wins)


def test_blocks_short_prompt_starts_at_zero():
    state, wins = AbsoluteAlignedBlocks().open_block(make_state(10), 0, MASK, 64)
    assert len(state.tokens) == 32
    assert wins[0] == Window(0, 8, 0, 32, 10)


def test_blocks_exact_multiple_gets_a_full_new_block():
    # L == 32: no prefill in the official code, 32 masks, block [32, 64) (modeling.py L706-713)
    state, wins = AbsoluteAlignedBlocks().open_block(make_state(32), 0, MASK, 64)
    assert len(state.tokens) == 64
    assert wins[0] == Window(32, 40, 32, 64, 32)


def test_blocks_after_a_forced_token_leave_31_masks():
    state, wins = AbsoluteAlignedBlocks().open_block(make_state(65), 1, MASK, 96)
    assert len(state.tokens) == 96
    assert int((state.tokens == MASK).sum()) == 31
    assert wins[0] == Window(64, 72, 64, 96, 65)


def test_blocks_count_and_validation():
    policy = AbsoluteAlignedBlocks()
    assert policy.n_blocks(100) == 3
    assert policy.n_blocks(32) == 1
    with pytest.raises(ValueError, match="max_new_tokens"):
        policy.n_blocks(31)
    with pytest.raises(ValueError, match="divide"):
        AbsoluteAlignedBlocks(block=32, sub=5)


def test_single_window_preallocates_everything():
    policy = SingleWindow()
    assert policy.n_blocks(16) == 1
    state, wins = policy.open_block(make_state(5), 0, MASK, 16)
    assert len(state.tokens) == 21 and (state.tokens[5:] == MASK).all()
    assert wins == (Window(5, 21, 5, 21, 5),)
    with pytest.raises(ValueError):
        policy.n_blocks(0)


def test_stop_any_stop_looks_from_the_given_start():
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    tokens = torch.tensor([1, STOP, 2, MASK])
    assert stop.any_stop(tokens, 0)
    assert not stop.any_stop(tokens, 2)


def test_stop_settled_needs_no_mask_before_the_first_stop():
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    assert not stop.settled(torch.tensor([5, MASK, STOP, MASK]), 0)
    assert stop.settled(torch.tensor([5, 6, STOP, MASK]), 0)
    assert not stop.settled(torch.tensor([5, 6, 8, MASK]), 0)


def test_stop_settled_ignores_tokens_before_region_start():
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    # a stop token before region_start is the forced first token: only the for-head sees it
    tokens = torch.tensor([STOP, 5, MASK])
    assert stop.any_stop(tokens, 0)
    assert not stop.settled(tokens, 1)


def test_stop_truncate_keeps_the_first_stop_inclusive():
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    tokens = torch.tensor([1, 2, 3, 4, STOP, 5, STOP])
    assert stop.truncate(tokens, 2).tolist() == [1, 2, 3, 4, STOP]
    assert stop.truncate(torch.tensor([1, 2, 3]), 2).tolist() == [1, 2, 3]


def test_empty_stop_ids_never_stop():
    stop = StopPolicy(stop_ids=(), mask_id=MASK)
    tokens = torch.tensor([1, 2, STOP])
    assert not stop.any_stop(tokens, 0)
    assert not stop.settled(tokens, 0)
    assert stop.truncate(tokens, 1).tolist() == [1, 2, STOP]


def test_generation_blocks_open_the_whole_canvas_once_and_slide_the_window():
    policy = GenerationBlocks(8)
    assert policy.n_blocks(20) == 3 and policy.n_blocks(16) == 2 and policy.n_blocks(1) == 1
    state, first = policy.open_block(make_state(5), 0, MASK, 20)
    assert len(state.tokens) == 25 and (state.tokens[5:] == MASK).all()
    assert first == (Window(5, 13, 5, 25, 5),)  # block_end is the canvas end: what the model is fed
    state2, second = policy.open_block(state, 1, MASK, 20)
    assert state2 is state  # nothing is allocated again
    assert second == (Window(13, 21, 13, 25, 5),)
    _, last = policy.open_block(state, 2, MASK, 20)
    assert last == (Window(21, 25, 21, 25, 5),)  # partial last block


def test_generation_blocks_larger_than_the_canvas_are_one_block():
    state, wins = GenerationBlocks(64).open_block(make_state(5), 0, MASK, 16)
    assert GenerationBlocks(64).n_blocks(16) == 1
    assert wins == (Window(5, 21, 5, 21, 5),)  # same window as SingleWindow


def test_generation_blocks_validate_their_input():
    with pytest.raises(ValueError, match="block_size"):
        GenerationBlocks(0)
    with pytest.raises(ValueError, match="max_new_tokens"):
        GenerationBlocks(8).n_blocks(0)
    with pytest.raises(ValueError, match="canvas has"):
        GenerationBlocks(8).open_block(make_state(5), 1, MASK, 20)  # block 1 before block 0
