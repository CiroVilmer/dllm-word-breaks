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
