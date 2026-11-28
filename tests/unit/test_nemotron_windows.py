import pytest
import torch

from dllm_planners.decoding.types import Counters, DecodeState, Window
from dllm_planners.decoding.windows import PromptAlignedBlocks

MASK = 100


def make_state(n):
    return DecodeState(tokens=torch.arange(1, n + 1), prompt_len=n, cache=None, counters=Counters())


def test_blocks_start_at_prompt_end():
    w = PromptAlignedBlocks(32)
    assert w.n_blocks(64) == 2
    state = make_state(45)
    state, wins0 = w.open_block(state, 0, MASK, 64)
    state, wins1 = w.open_block(state, 1, MASK, 64)
    spans = [(x.start, x.end) for x in (*wins0, *wins1)]
    assert spans == [(45, 77), (77, 109)]
    assert len(state.tokens) == 109


def test_one_window_per_block_with_block_fields():
    state, wins = PromptAlignedBlocks().open_block(make_state(45), 0, MASK, 64)
    assert wins == (Window(45, 77, 45, 77, 45),)
    assert (state.tokens[45:] == MASK).all() and (state.tokens[:45] != MASK).all()


def test_second_block_region_start_is_block_start():
    w = PromptAlignedBlocks()
    state, _ = w.open_block(make_state(45), 0, MASK, 64)
    state, wins = w.open_block(state, 1, MASK, 64)
    assert wins == (Window(77, 109, 77, 109, 77),)


def test_prompt_length_multiple_of_block_is_not_special():
    _, wins = PromptAlignedBlocks().open_block(make_state(32), 0, MASK, 32)
    assert wins == (Window(32, 64, 32, 64, 32),)


def test_rejects_too_few_new_tokens():
    with pytest.raises(ValueError):
        PromptAlignedBlocks(32).n_blocks(31)


def test_block_keeps_prompt_alignment_after_a_forced_seed():
    # the adapter's prefill (block 0) and commit (later blocks) append the block's first
    # position before the block opens; the block must still start at n + 32j, not one later
    w = PromptAlignedBlocks(32)
    state = make_state(45).reveal([45], [7], MASK)
    state, wins = w.open_block(state, 0, MASK, 64)
    assert wins == (Window(45, 77, 45, 77, 45),)
    assert state.tokens[45] == 7 and (state.tokens[46:] == MASK).all()
    assert len(state.tokens) == 77
    state = state.reveal(list(range(46, 77)), [5] * 31, MASK).reveal([77], [9], MASK)
    state, wins = w.open_block(state, 1, MASK, 64)
    assert wins == (Window(77, 109, 77, 109, 77),)
    assert len(state.tokens) == 109 and state.tokens[77] == 9


def test_refuses_a_canvas_out_of_step_with_the_block():
    w = PromptAlignedBlocks(32)
    state = make_state(45).extend(2, MASK)  # two slots past the block start
    with pytest.raises(ValueError):
        w.open_block(state, 0, MASK, 64)
