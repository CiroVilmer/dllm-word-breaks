import pytest
import torch

from dllm_planners.decoding.types import (
    ROLE_COMMIT,
    ROLE_DECODE,
    Counters,
    DecodeState,
    ForwardCost,
)

MASK = 99


def make_state(tokens):
    return DecodeState(
        tokens=torch.tensor(tokens, dtype=torch.long),
        prompt_len=2,
        cache=None,
        counters=Counters(),
    )


def test_reveal_returns_new_state_and_keeps_original():
    state = make_state([1, 2, MASK, MASK])
    new = state.reveal([3], [7], MASK)
    assert new.tokens.tolist() == [1, 2, MASK, 7]
    assert state.tokens.tolist() == [1, 2, MASK, MASK]


def test_reveal_appends_at_the_next_free_slot():
    state = make_state([1, 2, 3])
    new = state.reveal([3], [8], MASK)
    assert new.tokens.tolist() == [1, 2, 3, 8]


def test_reveal_rejects_a_position_that_is_already_revealed():
    state = make_state([1, 2, 3, MASK])
    with pytest.raises(ValueError, match="neither masked"):
        state.reveal([0], [5], MASK)


def test_reveal_rejects_the_mask_id_as_a_token():
    state = make_state([1, 2, MASK])
    with pytest.raises(ValueError, match="mask id"):
        state.reveal([2], [MASK], MASK)


def test_extend_adds_masks_without_touching_the_original():
    state = make_state([1, 2])
    new = state.extend(3, MASK)
    assert new.tokens.tolist() == [1, 2, MASK, MASK, MASK]
    assert state.tokens.tolist() == [1, 2]


def test_masked_in_lists_absolute_positions():
    state = make_state([1, MASK, 3, MASK, MASK])
    assert state.masked_in(1, 4, MASK) == [1, 3]
    assert state.masked_in(4, 5, MASK) == [4]
    assert state.n_masked(MASK) == 3


def test_counters_record_returns_new_object():
    base = Counters()
    cost = ForwardCost(q_tokens=8, n_ctx=40, n_logit_pos=8)
    after = base.record(ROLE_DECODE, cost, 0.5).record(ROLE_COMMIT, cost, 0.25)
    assert base.nfe_total == 0
    assert after.nfe_total == 2
    assert after.nfe_decode == 1
    assert after.nfe_by_role == {ROLE_DECODE: 1, ROLE_COMMIT: 1}
    assert after.tokens_processed == 16
    assert after.t_forward_s == pytest.approx(0.75)


def test_reveal_rejects_appending_beyond_the_next_slot():
    state = make_state([1, 2, 3])
    with pytest.raises(ValueError, match="neither masked"):
        state.reveal([4], [8], MASK)


def test_reveal_rejects_a_negative_position():
    state = make_state([1, 2, MASK])
    with pytest.raises(ValueError, match="neither masked"):
        state.reveal([-1], [8], MASK)


def test_reveal_rejects_a_duplicate_position_in_one_call():
    state = make_state([1, 2, MASK])
    with pytest.raises(ValueError, match="neither masked"):
        state.reveal([2, 2], [5, 6], MASK)
    assert state.tokens.tolist() == [1, 2, MASK]


def test_reveal_multiple_positions_leaves_the_original_untouched():
    state = make_state([1, MASK, 3, MASK])
    new = state.reveal([1, 3], [7, 8], MASK)
    assert new.tokens.tolist() == [1, 7, 3, 8]
    assert state.tokens.tolist() == [1, MASK, 3, MASK]
