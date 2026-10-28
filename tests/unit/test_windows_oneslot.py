import torch

from dllm_planners.decoding.types import Counters, DecodeState, Window
from dllm_planners.decoding.windows import OneSlotWindow

MASK = 99


def make_state(n):
    return DecodeState(tokens=torch.arange(1, n + 1), prompt_len=n, cache=None, counters=Counters())


def test_oneslot_n_blocks():
    policy = OneSlotWindow()
    assert policy.n_blocks(16) == 15
    assert policy.n_blocks(1) == 0
    assert policy.n_blocks(0) == 0


def test_oneslot_window_extends_one_slot():
    state = make_state(6)
    opened, wins = OneSlotWindow().open_block(state, 0, MASK, 16)
    assert len(opened.tokens) == 7 and opened.tokens[6] == MASK
    assert wins == (Window(6, 7, 6, 7, 6),)
    opened2, wins2 = OneSlotWindow().open_block(opened.reveal([6], [5], MASK), 1, MASK, 16)
    assert len(opened2.tokens) == 8
    assert wins2 == (Window(7, 8, 7, 8, 7),)
